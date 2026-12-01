"""Synthesis orchestrator.

:class:`TTSService` is a thin orchestrator over the engine adapter layer:

* it resolves a request to an engine through :class:`EngineRouter`,
* it reports what direction the engine applied or ignored,
* it dispatches inference to a bounded thread pool under a per-engine
  concurrency limit, so a long render never blocks the event loop,
* it serves repeated identical requests from the two-tier synthesis cache,
* and it keeps the long-standing ``synthesize`` / ``synthesize_streaming``
  signatures working byte-for-byte for callers that send nothing new.

Kokoro-specific knowledge (model loading, voice resolution, phonemisation,
language mapping, speed clamping) lives in :mod:`app.engines.kokoro`.

Two entry points exist on purpose:

* :meth:`synthesize_async` / :meth:`synthesize_streaming_async` are the HTTP and
  WebSocket request path.  They await, so the event loop stays free.
* :meth:`synthesize` / :meth:`synthesize_streaming` are synchronous and kept for
  backwards compatibility (library callers and the Phase 1 tests).  They render
  inline and do not touch the cache.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from app.config import settings
from app.core.contracts import (
    AudioResult,
    Direction,
    DirectionPlan,
    EngineRequest,
    Prosody,
)
from app.core.direction import resolve_direction
from app.engines.base import (
    EngineUnavailableError,
    UnknownEngineError,
    UnknownVoiceError,
    lower_direction,
)
from app.engines.kokoro import KokoroEngine
from app.engines.manager import EngineManager
from app.engines.router import EngineRouter
from app.services import voice_registry
from app.services.g2p_capability import g2p_capability
from app.services.inference import InferenceExecutor
from app.services.phonetic_converter import phonetic_converter
from app.services.synthesis_cache import CacheEntry, SynthesisCache, build_cache_key
from app.services.voice_design import default_direction
from app.services.voice_cloning import (
    CloneBackendUnavailable,
    CloneInactiveError,
    CloneSynthesisContext,
    CloningUnavailableError,
    get_clone_service,
)
from app.services.voice_registry import (
    KOKORO_ENGINE,
    KOKORO_SAMPLE_RATE,
    KOKORO_SPEED_MAX,
    KOKORO_SPEED_MIN,
    VoiceDescriptor,
    engine_locale,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: Native output sample rate of the loaded Kokoro model, in Hz.
SAMPLE_RATE = KOKORO_SAMPLE_RATE

#: Engine identifier reported by the voice catalogue and the capabilities endpoint.
ENGINE_ID = KOKORO_ENGINE

#: Speed multiplier range accepted by kokoro-onnx (it raises outside this range).
SPEED_MIN = KOKORO_SPEED_MIN
SPEED_MAX = KOKORO_SPEED_MAX

#: Output format of the audio this service returns.  Part of the cache key.
OUTPUT_FORMAT = "wav"


class VoiceLanguageUnavailableError(UnknownVoiceError):
    """A pinned voice could only be substituted by a voice in another language.

    Substituting a voice changes the timbre and is reported; substituting the
    language changes what the listener hears, so it is refused (422) instead.
    """


def _base_language(locale: str | None) -> str:
    """``en-GB`` -> ``en``; ``pt_BR`` -> ``pt``; ``None`` -> ``""``."""
    return str(locale or "").strip().lower().replace("_", "-").split("-")[0]


def _voice_language(voice_id: str | None) -> str:
    record = voice_registry.get_record(voice_id) if voice_id else None
    return _base_language(record.language) if record is not None else ""


def _legacy_direction(speed: float | None) -> Direction:
    """Build a direction from the legacy ``speed`` alias.

    ``speed`` reaches this function from the WebSocket endpoint, which bypasses
    the schema, so the value is passed through *without* re-validation and the
    adapter clamps it defensively — exactly as before this change.
    """
    if speed is None:
        return Direction()
    return Direction(prosody=Prosody.model_construct(rate=float(speed)))


@dataclass(frozen=True)
class SynthesisOutcome:
    """A rendered request plus where it came from.

    ``cache`` is ``"hit"`` or ``"miss"`` and is what the ``X-Cache`` response
    header reports.  ``cache_tier`` is ``"lru"``, ``"disk"`` or ``"none"`` and
    explains *where* a hit came from.
    """

    audio: bytes
    duration: float
    plan: DirectionPlan
    cache: str = "miss"
    cache_tier: str = "none"
    cache_key: str | None = None
    engine: str = ""
    #: Signed provenance manifest, emitted for cloned (reference) voices only.
    manifest: dict | None = None

    @property
    def cache_hit(self) -> bool:
        return self.cache == "hit"


class TTSService:
    """Engine-agnostic synthesis orchestrator with a Kokoro adapter registered."""

    def __init__(
        self,
        *,
        cache: SynthesisCache | None = None,
        executor: InferenceExecutor | None = None,
        manager: EngineManager | None = None,
        expressive: bool | None = None,
        multilingual: bool | None = None,
    ) -> None:
        self._kokoro_engine = KokoroEngine()
        self._chatterbox_engine = None
        self._chatterbox_multilingual_engine = None
        if manager is not None:
            self._manager = manager
        else:
            engines = [self._kokoro_engine]
            enabled = settings.chatterbox_enabled if expressive is None else expressive
            multilingual_enabled = (
                settings.chatterbox_multilingual_enabled if multilingual is None else multilingual
            )
            if enabled or multilingual_enabled:
                # Import the adapter only when a flag is on: with both off the
                # module is never imported, so startup works on a deployment
                # where torch is not installed at all.
                from app.engines.chatterbox import MULTILINGUAL_VARIANT, ChatterboxEngine

                # The English engine registers first, so a style request with no
                # voice pinned keeps routing to it, exactly as before.
                if enabled:
                    self._chatterbox_engine = ChatterboxEngine()
                    engines.append(self._chatterbox_engine)
                if multilingual_enabled:
                    self._chatterbox_multilingual_engine = ChatterboxEngine(
                        variant=MULTILINGUAL_VARIANT
                    )
                    engines.append(self._chatterbox_multilingual_engine)
            self._manager = EngineManager(engines)
        self._router = EngineRouter(
            self._manager, order=self._manager.ids or [KOKORO_ENGINE]
        )
        self._cache = cache or SynthesisCache()
        self._executor = executor or InferenceExecutor()
        # Cloning is delegated to the engine adapter because it owns the loaded
        # model *and* the watermark neutralisation; this service never imports
        # torch.  The clone service calls the resolver at request time, so an
        # unloaded engine means "cloning unavailable", not an import failure.
        from app.services import voice_cloning as _voice_cloning

        _voice_cloning.set_clone_backend_resolver(self._clone_backend)
        #: Cache keys of clone renders, per clone, so a takedown or deletion can
        #: evict them.  Clone renders never reach the disk tier, so a process
        #: restart (which empties the in-memory tier) cannot orphan any.
        self._clone_render_keys: dict[str, set[str]] = {}
        #: Withdrawal generation per clone, bumped (under the same lock) by every
        #: takedown or deletion.  A request snapshots it *before* authorisation
        #: and must still see the same value once its render is cached and before
        #: it returns: a withdrawal that lands while the request is between its
        #: last activity check and its return is therefore always observed,
        #: including one that runs while ``cache.put`` is awaiting and so cannot
        #: see a key that is not yet stored.
        self._clone_generations: dict[str, int] = {}
        self._clone_render_lock = threading.Lock()
        _voice_cloning.set_clone_render_evictor(self._evict_clone_renders)

    # ------------------------------------------------------------------
    # Backwards-compatible internals
    # ------------------------------------------------------------------
    # The Phase 0 test-suite (and, historically, the service itself) reaches for
    # ``_kokoro`` and ``_ready``.  They now proxy the Kokoro adapter instead of
    # duplicating its state.

    @property
    def _kokoro(self):
        return self._kokoro_engine.model

    @_kokoro.setter
    def _kokoro(self, value) -> None:
        self._kokoro_engine.model = value

    @property
    def _ready(self) -> bool:
        return self._kokoro_engine.is_ready

    @_ready.setter
    def _ready(self, value: bool) -> None:
        self._kokoro_engine.set_ready(value)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Load the primary engine(s). Call once at startup.

        Engines beyond ``max_loaded_engines`` are deferred to first use; see
        :class:`app.engines.manager.EngineManager`.
        """
        await self._manager.initialize()

    async def shutdown(self) -> None:
        """Release the inference pool and stop the idle reaper."""
        await self._manager.stop_reaper()
        self._executor.shutdown(wait=False)

    @property
    def is_ready(self) -> bool:
        """Whether an engine is loaded and can render *now*.

        This is the truthful ``tts`` field of ``/health``.  Use :attr:`can_serve`
        to decide whether a request may be admitted: an engine that is registered
        but not yet loaded can still serve it through a lazy load.
        """
        return self._manager.any_ready()

    @property
    def can_serve(self) -> bool:
        """Whether this deployment has an engine that can (be loaded to) render."""
        return bool(self._manager.ids)

    @property
    def engine_manager(self) -> EngineManager:
        """The engine manager, for readiness and capability reporting."""
        return self._manager

    @property
    def engine_router(self) -> EngineRouter:
        """The router, exposed so callers can inspect the fallback order."""
        return self._router

    @property
    def cache(self) -> SynthesisCache:
        """The synthesis cache, exposed for health reporting and operator resets."""
        return self._cache

    @property
    def executor(self) -> InferenceExecutor:
        """The bounded inference pool."""
        return self._executor

    # ------------------------------------------------------------------
    # Voices
    # ------------------------------------------------------------------

    @property
    def engine_voice_ids(self) -> list[str] | None:
        """Voice ids exposed by the loaded engine, or ``None`` when none is loaded."""
        return self._kokoro_engine.engine_voice_ids

    @property
    def voice_ids(self) -> list[str]:
        """All voice ids this deployment exposes."""
        return self._kokoro_engine.available_voice_ids()

    def get_voices(self) -> list[dict]:
        """Return the enriched voice catalogue for this deployment."""
        catalogue: list[VoiceDescriptor] = []
        for engine in self._manager.engines:
            catalogue.extend(engine.voices())
        return list(catalogue)

    def get_voice(self, voice_id: str) -> VoiceDescriptor | None:
        """Return the descriptor for one voice, or ``None`` when it is unknown.

        Clones resolve through the clone store even when inactive, so the HTTP
        layer can answer 410 for a known-but-disabled clone instead of a bare
        404 that hides the governance state.
        """
        for engine in self._manager.engines:
            for descriptor in engine.voices():
                if descriptor["id"] == voice_id:
                    return descriptor
        clone = get_clone_service().describe(voice_id)
        if clone is not None:
            return clone
        return None

    # ------------------------------------------------------------------
    # Cloning (SPEECH-006 / ADR-0003)
    # ------------------------------------------------------------------

    def _clone_backend(self):
        """The first registered engine that can clone, or ``None``."""
        for engine in self._clone_capable_engines():
            getter = getattr(engine, "clone_backend", None)
            if not callable(getter):
                continue
            backend = getter()
            if backend is not None:
                return backend
        return None

    def _clone_engine(self):
        """The first registered engine that exposes a clone backend, or ``None``."""
        for engine in self._clone_capable_engines():
            if callable(getattr(engine, "clone_backend", None)):
                return engine
        return None

    def _clone_capable_engines(self) -> list:
        """Engines a clone may be created on, in registration order.

        The multilingual engine is excluded.  A clone record is stored under the
        ``chatterbox`` engine id and rendered by the English model, so a speaker
        embedding extracted by the multilingual model would be replayed through
        a model it was not derived from.  Cloning in other languages is a
        separate piece of work, with its own consent and quality questions.
        """
        return [
            engine
            for engine in self._manager.engines
            if not getattr(engine, "is_multilingual", False)
        ]

    async def run_clone_task(self, func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
        """Run a clone operation (extraction) off the event loop, engine loaded.

        Two things the HTTP handler must not do itself:

        * **Block the event loop.**  Extraction is seconds of CPU work and waits
          on the engine's ``model_guard``, which a render holds for its whole
          duration (minutes at RTF 0.13).  Called inline, every other request,
          health probes included, stalls behind it.
        * **Assume the engine is resident.**  Chatterbox is lazy-loaded and
          idle-reaped, so ``clone_backend()`` is ``None`` until something loads
          it.  The engine is loaded here exactly as a synthesis would load it,
          inside its concurrency slot so the reaper cannot unload it mid-task.
        """
        engine = self._clone_engine()
        if engine is None:
            return await self._executor.run(func, *args, **kwargs)
        limiter = self._manager.limiter(engine.id)
        async with limiter.slot():
            try:
                await self._manager.ensure_loaded(engine.id)
            except EngineUnavailableError as exc:
                raise CloneBackendUnavailable(
                    f"The cloning engine '{engine.id}' could not be loaded: {exc}"
                ) from exc
            return await self._executor.run(func, *args, **kwargs)

    @staticmethod
    def _clone_context(voice: str | None) -> CloneSynthesisContext | None:
        """Authorise a cloned voice **at request time**.

        Raises :class:`CloneInactiveError` for a disabled, taken-down or expired
        clone and :class:`CloningUnavailableError` when the embedding cannot be
        read.  A plain voice returns ``None`` and the request is untouched.
        """
        if not voice:
            return None
        return get_clone_service().authorize_synthesis(voice)

    @staticmethod
    def _require_clone_still_active(context: CloneSynthesisContext | None) -> None:
        """Fail an in-flight clone synthesis closed after a takedown.

        Checked again immediately before audio is returned or cached, so a
        takedown that lands during inference cannot leak a render.
        """
        if context is None:
            return
        if not get_clone_service().is_active(context.voice_id):
            raise CloneInactiveError(
                f"Voice '{context.voice_id}' was disabled while this request was in "
                "flight; the render was discarded."
            )

    async def _finish_clone_render(
        self, context: CloneSynthesisContext | None, audio: bytes, text: str
    ) -> dict | None:
        """Re-check a clone after rendering and emit its manifest, off the loop.

        The activity re-check verifies the signed consent record and the manifest
        write appends to the durable registry with an fsync; neither belongs on
        the event loop.
        """
        if context is None:
            return None

        def finish() -> dict | None:
            self._require_clone_still_active(context)
            return self._record_clone_manifest(context, audio, text)

        return await asyncio.to_thread(finish)

    def _clone_generation(self, voice_id: str) -> int:
        """The withdrawal generation of ``voice_id`` (0 if never withdrawn)."""
        with self._clone_render_lock:
            return self._clone_generations.get(voice_id, 0)

    @staticmethod
    def _withdrawn_in_flight(voice_id: str) -> CloneInactiveError:
        return CloneInactiveError(
            f"Voice '{voice_id}' was withdrawn while this request was in flight; "
            "the render was discarded."
        )

    def _remember_clone_render(self, voice_id: str, key: str, generation: int) -> None:
        """Track a clone render's key *before* it is stored in the cache.

        Registering first means an eviction racing the store already knows the
        key; refusing when the generation moved means a render authorised before
        a withdrawal is never stored after it.
        """
        with self._clone_render_lock:
            if self._clone_generations.get(voice_id, 0) != generation:
                raise self._withdrawn_in_flight(voice_id)
            self._clone_render_keys.setdefault(voice_id, set()).add(key)

    def _confirm_clone_render(
        self, voice_id: str, generation: int, key: str | None = None
    ) -> None:
        """Final authorisation of a clone render, immediately before it returns.

        If the clone was taken down or deleted since ``generation`` was taken,
        the render is discarded from the cache (an eviction that ran while
        ``cache.put`` was awaiting removed nothing, because the entry was not
        stored yet) and the request fails exactly as a withdrawn clone does.
        """
        with self._clone_render_lock:
            withdrawn = self._clone_generations.get(voice_id, 0) != generation
            if withdrawn and key is not None:
                keys = self._clone_render_keys.get(voice_id)
                if keys is not None:
                    keys.discard(key)
                    if not keys:
                        del self._clone_render_keys[voice_id]
        if withdrawn:
            if key is not None:
                self._cache.discard(key)
            raise self._withdrawn_in_flight(voice_id)

    def _evict_clone_renders(self, voice_id: str) -> int:
        """Drop every cached render of one clone (takedown and deletion).

        Bumps the clone's withdrawal generation in the same critical section,
        so every request still in flight for it fails its final authorisation.
        """
        with self._clone_render_lock:
            self._clone_generations[voice_id] = self._clone_generations.get(voice_id, 0) + 1
            keys = self._clone_render_keys.pop(voice_id, set())
        for key in keys:
            self._cache.discard(key)
        return len(keys)

    @staticmethod
    def _record_clone_manifest(
        context: CloneSynthesisContext | None, audio: bytes, text: str
    ) -> dict | None:
        """Emit (or reuse) the signed provenance manifest for a clone render."""
        if context is None:
            return None
        return get_clone_service().record_synthesis(
            context.voice_id,
            audio,
            text_length=len(text),
            engine=context.engine,
        )

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------

    def capabilities(self) -> dict:
        """Describe the default engine (Phase 0 shape, kept for compatibility)."""
        return self._kokoro_engine.descriptor()

    def capability_matrix(self) -> list[dict]:
        """One capability payload per registered engine."""
        return self._manager.descriptors()

    # ------------------------------------------------------------------
    # Direction
    # ------------------------------------------------------------------

    def resolve_engine(
        self,
        *,
        voice: str | None = None,
        engine: str | None = None,
        fallback: Iterable[str] | None = None,
    ):
        """Resolve the primary engine for a request."""
        return self._router.resolve(engine=engine, voice=voice, fallback=fallback)

    def plan_direction(
        self,
        *,
        voice: str | None = None,
        engine: str | None = None,
        direction: Direction | None = None,
        fallback: Iterable[str] | None = None,
        streaming: bool = False,
    ) -> DirectionPlan:
        """Report what a direction would apply, without running inference.

        The adapter's own lowering is used when it provides one, so the plan and
        the synthesis result cannot drift (for example on rate clamping).

        ``streaming=True`` disables style-based routing: the expressive engine
        renders complete buffers and declares ``supports_streaming=False``, so a
        stream is served by the ordered fallback list instead of pretending the
        style will be honoured.
        """
        direction = direction or Direction()
        style = None if streaming else self._requested_style(direction)
        target = self._router.resolve(
            engine=engine, voice=voice, fallback=fallback, style=style
        )
        return self._plan_for_engine(target, direction)

    @staticmethod
    def _requested_style(direction: Direction | None) -> str | None:
        """The explicitly requested non-neutral style, or ``None``.

        Only a style the caller actually expressed participates in routing.  A
        default :class:`Direction` must not silently route away from the default
        engine.
        """
        if direction is None:
            return None
        if "style" not in direction.model_fields_set:
            return None
        if direction.style in (None, "neutral"):
            return None
        return direction.style

    @staticmethod
    def _plan_for_engine(target, direction: Direction) -> DirectionPlan:
        """Lower a direction for one resolved engine adapter."""
        lower = getattr(target, "lower", None)
        if callable(lower):
            return lower(direction)
        return lower_direction(direction, target.capabilities())

    @staticmethod
    def _default_voice_for(target) -> str | None:
        """A voice the target engine can actually render, or ``None``.

        Kokoro keeps the deployment default (``KOKORO_DEFAULT_VOICE``), so a
        fallback does not silently change the voice a caller is used to hearing.

        Every other engine is asked for *its own* first available voice.  That
        list is the adapter's, not the registry's: the Chatterbox adapter filters
        by the deployed ``CHATTERBOX_VARIANT``.  Reading the registry directly
        returned ``chatterbox_standard`` on a turbo deployment, which the adapter
        then refused as a variant mismatch — a 422 on the very fallback path that
        is meant to degrade gracefully.
        """
        if str(target.id) == KOKORO_ENGINE:
            return voice_registry.default_voice_id()
        try:
            ids = target.available_voice_ids()
        except Exception:  # pragma: no cover - defensive
            ids = []
        if ids:
            return ids[0]
        return voice_registry.default_voice_for_engine(str(target.id))

    def _substitute_voice_for(self, target, record) -> str | None:
        """The voice ``target`` renders in place of ``record``, in the same language.

        The engine's default is used when it speaks the pinned voice's language
        (accents may differ: ``en-GB`` for ``en-US``), otherwise the first of the
        engine's own voices that does.  With none, the request is refused rather
        than rendered in another language.  A record with no language keeps the
        old behaviour and takes the default.
        """
        default = self._default_voice_for(target)
        language = _base_language(record.language)
        if not language or default is None or _voice_language(default) == language:
            return default
        try:
            ids = target.available_voice_ids()
        except Exception:  # pragma: no cover - defensive
            ids = []
        for voice_id in ids:
            if _voice_language(voice_id) == language:
                return voice_id
        raise VoiceLanguageUnavailableError(
            f"Voice '{record.id}' speaks '{record.language}', but it can only be served "
            f"by engine '{target.id}', which has no voice in that language. The service "
            "does not answer in another language: enable engine "
            f"'{record.engine}' or pick a voice from GET /api/tts/voices."
        )

    def _prepare_request(
        self, target, request: EngineRequest
    ) -> tuple[EngineRequest, list[str], bool]:
        """Adapt a request to a candidate engine, reporting any voice substitution.

        When a request is routed to an engine other than the one that owns its
        voice — the expressive-engine fallback is the only such path today — the
        voice cannot be rendered as asked.  Substituting the engine's default and
        saying so is better than a 422 or a silent timbre change.

        The substitute keeps the pinned voice's language: a German voice on an
        engine with no German voice raises :class:`VoiceLanguageUnavailableError`
        rather than answering in English (see :meth:`_substitute_voice_for`).
        """
        voice = request.voice
        if not voice:
            return request, [], False
        record = voice_registry.get_record(voice)
        if record is None:
            return request, [], False
        # Same engine is not the same as renderable: a Chatterbox deployment runs
        # one variant, and the other variant's voice is registered under the same
        # engine id.  Ask the adapter rather than comparing ids, so pinning the
        # wrong variant degrades to the deployed one instead of 422-ing where the
        # flag-off path would have substituted.
        can_render = getattr(target, "can_render_voice", None)
        if record.engine == str(target.id):
            if callable(can_render) and not can_render(voice):
                pass  # fall through to substitution
            else:
                return request, [], False
        substitute = self._substitute_voice_for(target, record)
        if substitute is None or substitute == voice:
            return request, [], False
        declared_variant = str(record.style_spec.get("variant") or "")
        deployed_variant = str(getattr(target, "variant", "") or "")
        if record.engine == str(target.id) and declared_variant and deployed_variant:
            why = (
                f"voice '{voice}' belongs to the '{declared_variant}' variant, but this "
                f"deployment runs '{deployed_variant}'"
            )
        elif record.engine == str(target.id):
            why = f"engine '{target.id}' cannot render voice '{voice}'"
        else:
            why = f"voice '{voice}' belongs to engine '{record.engine}'"
        note = (
            f"{why}; engine '{target.id}' rendered its default voice "
            f"'{substitute}' instead"
        )
        return request.model_copy(update={"voice": substitute}), [note], True

    @staticmethod
    def clamp_speed(speed: float | None) -> float:
        """Clamp the speed multiplier into the range kokoro-onnx accepts."""
        return KokoroEngine.clamp_speed(speed)

    # ------------------------------------------------------------------
    # Synthesis — asynchronous request path
    # ------------------------------------------------------------------

    async def synthesize_async(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        *,
        direction: Direction | None = None,
        engine: str | None = None,
        is_phonemes: bool = False,
        phonetic_preprocess: bool | None = None,
        custom_lexicon: dict[str, str] | None = None,
        fallback: Iterable[str] | None = None,
        cache: bool | None = None,
    ) -> SynthesisOutcome:
        """Render a request off the event loop and return the audio.

        Order of operations for each candidate engine:

        1. compute the direction plan (cheap, no inference),
        2. look up the synthesis cache — a hit returns without loading a model,
        3. lazily load the engine if it is not resident,
        4. take a per-engine concurrency slot and run inference in the pool,
        5. store the render in the cache.

        ``cache=False`` bypasses both tiers for this request; the global switch
        is ``SPEECH_CACHE_ENABLED``.
        """
        # A designed voice may ship a default direction (rate/pitch).  It applies
        # only when the caller expressed nothing, so an explicit speed or
        # direction always wins.
        if direction is None and speed is None:
            direction = default_direction(voice)
        merged, _ = resolve_direction(speed, direction)
        # Cloning is authorised before routing and again before returning audio.
        # An inactive clone must never reach an engine, and a clone must never be
        # substituted with another voice: the subject's voice or nothing.
        # Authorisation reads and verifies the signed consent record and
        # decrypts the embedding: file I/O and an Ed25519 verify, so it runs off
        # the event loop like every other per-request disk access here.
        # Snapshot the withdrawal generation *before* authorising: a takedown
        # that lands at any point after this is caught by the final check.
        clone_generation = self._clone_generation(voice) if voice else 0
        clone_context = (
            await asyncio.to_thread(self._clone_context, voice) if voice else None
        )
        request = EngineRequest(
            text=text,
            voice=voice,
            direction=merged,
            is_phonemes=is_phonemes,
            phonetic_preprocess=phonetic_preprocess,
            custom_lexicon=custom_lexicon,
            clone_embedding=clone_context.embedding if clone_context else None,
        )
        use_cache = self._cache.enabled and cache is not False

        unavailable: EngineUnavailableError | None = None
        refused: VoiceLanguageUnavailableError | None = None
        fallback_notes: list[str] = []
        candidates = self._router.candidates(
            engine=engine, voice=voice, fallback=fallback, style=self._requested_style(merged)
        )
        if clone_context is not None:
            candidates = [
                candidate
                for candidate in candidates
                if str(candidate.id) == clone_context.engine
            ]
            if not candidates:
                raise CloningUnavailableError(
                    f"Voice '{voice}' is a clone of engine '{clone_context.engine}', which "
                    "is not registered in this deployment. A clone never falls back to "
                    "another engine."
                )
        for target in candidates:
            if clone_context is not None:
                # No substitution: rendering a clone in another voice would be a
                # different person speaking.
                target_request, voice_notes, voice_substituted = request, [], False
            else:
                try:
                    target_request, voice_notes, voice_substituted = self._prepare_request(
                        target, request
                    )
                except VoiceLanguageUnavailableError as exc:
                    refused = refused or exc
                    continue
            plan = self._plan_for_engine(target, merged)
            if voice_substituted:
                plan = plan.model_copy(
                    update={"ignored": [*plan.ignored, "voice"], "warnings": [*voice_notes, *plan.warnings]}
                )
            key = self._cache_key_for(target, target_request)
            if use_cache and key is not None:
                entry = await self._cache.get(key)
                if entry is not None:
                    manifest = await self._finish_clone_render(
                        clone_context, entry.audio, text
                    )
                    if clone_context is not None:
                        # A hit is served only if the clone was not withdrawn
                        # while the lookup and the re-check were awaiting.
                        self._confirm_clone_render(clone_context.voice_id, clone_generation)
                    return SynthesisOutcome(
                        audio=entry.audio,
                        duration=entry.duration,
                        plan=plan.model_copy(
                            update={"warnings": [*fallback_notes, *plan.warnings]}
                        ),
                        cache="hit",
                        cache_tier=entry.tier,
                        cache_key=key,
                        engine=target.id,
                        manifest=manifest,
                    )

            # Take the engine's concurrency slot *before* the readiness check.
            # ``reap_idle()`` refuses to unload an engine with work in flight, so
            # holding the slot from this point makes the engine un-unloadable for
            # the duration of the request.  Loading first and slotting afterwards
            # left a window in which the idle reaper could unload the engine the
            # request had just been promised, turning a valid request into a 503.
            limiter = self._manager.limiter(target.id)
            try:
                async with limiter.slot():
                    await self._manager.ensure_loaded(target.id)
                    result = await self._executor.run(target.synthesize, target_request)
            except EngineUnavailableError as exc:
                logger.warning("TTS engine '%s' is unavailable: %s", target.id, exc)
                unavailable = exc
                fallback_notes.append(
                    f"engine '{target.id}' was unavailable ({exc}); fell back to the next engine"
                )
                continue
            finally:
                self._manager.touch(target.id)

            applied_plan = DirectionPlan(
                engine=result.engine,
                applied=result.applied,
                ignored=(
                    [*result.ignored, "voice"] if voice_substituted else list(result.ignored)
                ),
                warnings=[*fallback_notes, *voice_notes, *result.warnings],
            )
            manifest = await self._finish_clone_render(clone_context, result.audio, text)
            # A degraded render is never cached.  Caching a fallback made retries
            # serve the substitute engine's audio with ``x-cache: hit``, which hid
            # the degradation and pinned it for the whole TTL (SPEECH-006 known
            # issue).  A clone render must likewise never be a cached fallback.
            degraded = bool(fallback_notes) or voice_substituted
            if use_cache and key is not None and not degraded:
                # A clone render is the subject's voice.  It is kept in the
                # in-memory tier only, never written to the disk tier, and its key
                # is remembered so takedown and deletion can evict it: nothing
                # rendered in a removed voice may outlive the voice at rest.  The
                # key is registered *before* the store so an eviction racing it
                # can see it; the final check below covers an eviction that ran
                # while the store was still awaiting.
                if clone_context is not None:
                    self._remember_clone_render(
                        clone_context.voice_id, key, clone_generation
                    )
                await self._cache.put(
                    key,
                    CacheEntry(
                        audio=result.audio,
                        duration=result.duration,
                        sample_rate=result.sample_rate,
                        engine=result.engine,
                    ),
                    persist=clone_context is None,
                )
            if clone_context is not None:
                self._confirm_clone_render(clone_context.voice_id, clone_generation, key)
            return SynthesisOutcome(
                audio=result.audio,
                duration=result.duration,
                plan=applied_plan,
                cache="miss",
                cache_tier="none",
                cache_key=key,
                engine=result.engine,
                manifest=manifest,
            )

        # An engine that is down outranks a language refusal: the owning engine
        # exists, so a retry can succeed (503), where the refusal (422) cannot.
        if unavailable is not None:
            raise unavailable
        if refused is not None:
            raise refused
        raise UnknownEngineError("No TTS engine could serve the request")

    async def synthesize_streaming_async(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        *,
        direction: Direction | None = None,
        engine: str | None = None,
        is_phonemes: bool = False,
        phonetic_preprocess: bool | None = None,
        custom_lexicon: dict[str, str] | None = None,
        fallback: Iterable[str] | None = None,
        report: dict | None = None,
    ) -> AsyncIterator[tuple[bytes, float]]:
        """Stream ``(wav_chunk_bytes, duration)`` per sentence without blocking.

        Each span is rendered in the inference pool under the engine's
        concurrency slot, so the event loop keeps serving other requests between
        sentences.  Streaming is deliberately not cached: a cache entry is a
        complete buffer, and chunk assembly is the caller's protocol.

        ``report``, when supplied, is filled in with the engine and voice that
        actually rendered (``engine``, ``voice``, ``voice_substituted``,
        ``voice_notes``, ``warnings``).  A stream can fall back to a different
        engine than the caller planned for, and switching voice silently is
        exactly what the HTTP path refuses to do; the transport needs the same
        facts to report in its completion frame.
        """
        if direction is None and speed is None:
            direction = default_direction(voice)
        # Cloned voices are rendered as complete buffers and must not be streamed:
        # the existing fallback would stream a *different* voice, which is exactly
        # the substitution a clone must never allow.
        if self._clone_context(voice) is not None:
            raise CloneInactiveError(
                f"Voice '{voice}' is a cloned reference voice; cloned voices render as "
                "complete buffers. Use POST /api/tts/synthesize."
            )
        merged = direction if direction is not None else _legacy_direction(speed)
        request = EngineRequest(
            text=text,
            voice=voice,
            direction=merged,
            is_phonemes=is_phonemes,
            phonetic_preprocess=phonetic_preprocess,
            custom_lexicon=custom_lexicon,
        )
        # Streaming never style-routes to the expressive engine: it renders whole
        # buffers and declares ``supports_streaming=False``.  Voice ownership and
        # the explicit override still decide, and an unavailable engine falls
        # through to the next candidate rather than failing the socket.
        target = None
        unavailable: EngineUnavailableError | None = None
        for candidate in self._router.candidates(
            engine=engine, voice=voice, fallback=fallback
        ):
            try:
                await self._manager.ensure_loaded(candidate.id)
            except EngineUnavailableError as exc:
                logger.warning("TTS engine '%s' is unavailable: %s", candidate.id, exc)
                unavailable = exc
                continue
            target = candidate
            break
        if target is None:
            if unavailable is not None:
                raise unavailable
            raise UnknownEngineError("No TTS engine could serve the stream")

        request, voice_notes, voice_substituted = self._prepare_request(target, request)
        if report is not None:
            report["engine"] = target.id
            report["voice"] = request.voice
            report["voice_substituted"] = voice_substituted
            report["voice_notes"] = list(voice_notes)
            if unavailable is not None:
                report["fallback_reason"] = str(unavailable)
        limiter = self._manager.limiter(target.id)

        split = getattr(target, "split_sentences", None)
        span_renderer = getattr(target, "synthesize_span", None)
        if callable(split) and callable(span_renderer):
            spans = [span for span in split(text) if span.strip()]
            for span in spans:
                try:
                    async with limiter.slot():
                        chunk = await self._executor.run(span_renderer, request, span)
                finally:
                    self._manager.touch(target.id)
                yield chunk.audio, chunk.duration
            return

        # An adapter without span support renders the whole buffer at once; it is
        # still dispatched to the pool so the loop is never blocked.
        async with limiter.slot():
            try:
                result = await self._executor.run(target.synthesize, request)
            finally:
                self._manager.touch(target.id)
        yield result.audio, result.duration

    # ------------------------------------------------------------------
    # Cache identity
    # ------------------------------------------------------------------

    def _cache_key_for(self, target, request: EngineRequest) -> str | None:
        """The cache key for one engine, or ``None`` when it cannot be built.

        The key includes the *engine-resolved* voice and locale, so two callers
        that name the same voice differently share an entry, and a deployment
        whose default voice changed does not reuse the old audio.
        """
        voice_key = request.voice
        resolve = getattr(target, "resolve_voice", None)
        if callable(resolve):
            try:
                voice_key, _locale = resolve(request.voice)
            except ValueError:
                # An unknown voice is a 422, not a cache lookup; let inference
                # raise the caller-facing error.
                return None

        sample_rate = SAMPLE_RATE
        capabilities = getattr(target, "capabilities", None)
        if callable(capabilities):
            try:
                rates = capabilities().sample_rates
            except Exception:  # pragma: no cover - defensive
                rates = []
            if rates:
                sample_rate = int(rates[0])

        return build_cache_key(
            text=request.text,
            voice=voice_key,
            direction=request.direction,
            engine=str(target.id),
            output_format=OUTPUT_FORMAT,
            sample_rate=sample_rate,
            is_phonemes=request.is_phonemes,
            phonetic_preprocess=request.phonetic_preprocess,
            custom_lexicon=request.custom_lexicon,
        )

    # ------------------------------------------------------------------
    # Synthesis — synchronous compatibility path
    # ------------------------------------------------------------------

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        is_phonemes: bool = False,
        phonetic_preprocess: bool | None = None,
        custom_lexicon: dict[str, str] | None = None,
    ) -> tuple[bytes, float]:
        """Synthesize text to WAV audio bytes.

        Returns ``(wav_bytes, duration_seconds)``.  This legacy signature is
        unchanged; the richer result is available from
        :meth:`synthesize_detailed`, and the non-blocking request path from
        :meth:`synthesize_async`.
        """
        result = self.synthesize_detailed(
            text,
            voice=voice,
            direction=_legacy_direction(speed),
            is_phonemes=is_phonemes,
            phonetic_preprocess=phonetic_preprocess,
            custom_lexicon=custom_lexicon,
        )
        return result.audio, result.duration

    def synthesize_detailed(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        direction: Direction | None = None,
        engine: str | None = None,
        is_phonemes: bool = False,
        phonetic_preprocess: bool | None = None,
        custom_lexicon: dict[str, str] | None = None,
        fallback: Iterable[str] | None = None,
    ) -> AudioResult:
        """Synthesize and return the audio plus the applied/ignored contract.

        ``direction`` wins over ``speed`` when both carry a rate; the router calls
        :func:`app.core.direction.resolve_direction` first, so that precedence is
        reported in the response.  Engines that cannot render (model not loaded)
        are skipped in favour of the next candidate in the ordered fallback list.

        This is the inline, synchronous API.  HTTP and WebSocket handlers use
        :meth:`synthesize_async` so inference never runs on the event loop.
        """
        if direction is None and speed is None:
            direction = default_direction(voice)
        merged, _ = resolve_direction(speed, direction)
        clone_generation = self._clone_generation(voice) if voice else 0
        clone_context = self._clone_context(voice)
        request = EngineRequest(
            text=text,
            voice=voice,
            direction=merged,
            is_phonemes=is_phonemes,
            phonetic_preprocess=phonetic_preprocess,
            custom_lexicon=custom_lexicon,
            clone_embedding=clone_context.embedding if clone_context else None,
        )

        unavailable: EngineUnavailableError | None = None
        refused: VoiceLanguageUnavailableError | None = None
        fallback_notes: list[str] = []
        candidates = self._router.candidates(
            engine=engine, voice=voice, fallback=fallback, style=self._requested_style(merged)
        )
        if clone_context is not None:
            candidates = [
                candidate
                for candidate in candidates
                if str(candidate.id) == clone_context.engine
            ]
            if not candidates:
                raise CloningUnavailableError(
                    f"Voice '{voice}' is a clone of engine '{clone_context.engine}', which "
                    "is not registered in this deployment."
                )
        for target in candidates:
            if clone_context is not None:
                target_request, voice_notes, voice_substituted = request, [], False
            else:
                try:
                    target_request, voice_notes, voice_substituted = self._prepare_request(
                        target, request
                    )
                except VoiceLanguageUnavailableError as exc:
                    refused = refused or exc
                    continue
            try:
                result = target.synthesize(target_request)
            except EngineUnavailableError as exc:
                logger.warning("TTS engine '%s' is unavailable: %s", target.id, exc)
                unavailable = exc
                fallback_notes.append(
                    f"engine '{target.id}' was unavailable ({exc}); fell back to the next engine"
                )
                continue
            if fallback_notes or voice_notes:
                result = result.model_copy(
                    update={
                        "ignored": (
                            [*result.ignored, "voice"] if voice_substituted else result.ignored
                        ),
                        "warnings": [*fallback_notes, *voice_notes, *result.warnings],
                    }
                )
            self._require_clone_still_active(clone_context)
            manifest = self._record_clone_manifest(clone_context, result.audio, text)
            if clone_context is not None:
                self._confirm_clone_render(clone_context.voice_id, clone_generation)
            return result.model_copy(update={"manifest": manifest})

        # An engine that is down outranks a language refusal: the owning engine
        # exists, so a retry can succeed (503), where the refusal (422) cannot.
        if unavailable is not None:
            raise unavailable
        if refused is not None:
            raise refused
        raise UnknownEngineError("No TTS engine could serve the request")

    def synthesize_streaming(
        self,
        text: str,
        voice: str | None = None,
        speed: float | None = None,
        is_phonemes: bool = False,
        phonetic_preprocess: bool | None = None,
        custom_lexicon: dict[str, str] | None = None,
        engine: str | None = None,
        direction: Direction | None = None,
    ) -> Iterator[tuple[bytes, float]]:
        """Generator that yields ``(wav_chunk_bytes, duration)`` per sentence.

        ``engine`` is an explicit override and is resolved through the same
        router as one-shot synthesis, so an unknown engine raises
        :class:`UnknownEngineError` and a known one really is the engine that
        renders the audio.  ``direction`` defaults to the legacy ``speed`` alias.

        This is the inline, synchronous API; the WebSocket endpoint uses
        :meth:`synthesize_streaming_async`.
        """
        if direction is None and speed is None:
            direction = default_direction(voice)
        # Same refusal as the async path. A clone rendered here would carry no
        # embedding, so the engine would use whatever speaker conditioning is
        # currently loaded — a different person under the clone's id, which is
        # the substitution this ticket forbids.
        if self._clone_context(voice) is not None:
            raise CloneInactiveError(
                f"Voice '{voice}' is a cloned reference voice; cloned voices render as "
                "complete buffers. Use POST /api/tts/synthesize."
            )
        request = EngineRequest(
            text=text,
            voice=voice,
            direction=direction if direction is not None else _legacy_direction(speed),
            is_phonemes=is_phonemes,
            phonetic_preprocess=phonetic_preprocess,
            custom_lexicon=custom_lexicon,
        )
        target = None
        unavailable: EngineUnavailableError | None = None
        for candidate in self._router.candidates(engine=engine, voice=voice):
            if not getattr(candidate, "is_ready", False):
                unavailable = unavailable or EngineUnavailableError(
                    f"TTS engine '{candidate.id}' is not loaded"
                )
                continue
            target = candidate
            break
        if target is None:
            if unavailable is not None:
                raise unavailable
            raise UnknownEngineError("No TTS engine could serve the stream")
        request, _voice_notes, _substituted = self._prepare_request(target, request)
        for chunk in target.stream(request):
            yield chunk.audio, chunk.duration

    # ------------------------------------------------------------------
    # Phonemisation (transport-facing helper, untouched by the adapter split)
    # ------------------------------------------------------------------

    def phonemize(
        self,
        text: str,
        language: str = "en-us",
        custom_lexicon: dict[str, str] | None = None,
        voice: str | None = None,
    ) -> dict:
        """Convert text to phonetic writing and report the normalised version.

        The engine locale comes from the **voice** when one is supplied, otherwise
        from the language tag resolved through the registry: ``zh`` becomes ``cmn``,
        the code the Chinese voices actually carry. A language the phonemizer cannot
        handle raises :class:`UnsupportedLanguageError`, which the router returns as
        a 422 rather than a phoneme string full of espeak's spelling fallback.
        """
        locale = engine_locale(language)
        if voice:
            _voice_key, locale = self._kokoro_engine.resolve_voice(voice)
        g2p_capability.ensure_supported(locale)
        normalized = phonetic_converter.normalize_text(
            text, custom_lexicon=custom_lexicon, language=locale
        )
        phonemes = phonetic_converter.convert_to_phonetic(
            text, language=locale, custom_lexicon=custom_lexicon
        )
        return {
            "text": text,
            "normalized": normalized,
            "phonemes": phonemes,
            "language": locale,
        }

    def g2p_capabilities(self) -> dict:
        """Measured text-front-end support, for ``/health``.

        Non-blocking on purpose: the probe loads one espeak-ng dictionary per
        language (about 1.5 s each), and a health check must not wait for that.
        Languages not yet probed are reported as ``pending`` rather than assumed
        supported.
        """
        return g2p_capability.snapshot()

    @staticmethod
    def _samples_to_wav(samples: np.ndarray, sample_rate: int) -> bytes:
        """Convert float32 numpy samples to WAV bytes."""
        return KokoroEngine.samples_to_wav(samples, sample_rate)

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Simple sentence splitter for streaming TTS."""
        return KokoroEngine.split_sentences(text)


__all__: list[str] = [
    "ENGINE_ID",
    "OUTPUT_FORMAT",
    "SAMPLE_RATE",
    "SPEED_MAX",
    "SPEED_MIN",
    "SynthesisOutcome",
    "TTSService",
    "lower_direction",
]
