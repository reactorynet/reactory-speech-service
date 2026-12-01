"""Provenance manifests: hash decoded PCM, sign the record, verify by lookup.

ADR-0003 decision 4a is the provenance control that decision 4 declines to place
in the audio.  Three details are load-bearing and are enforced here rather than
by convention:

* ``audioSha256`` is taken over the **decoded PCM samples**, not the container
  bytes, so re-wrapping identical samples in another container still resolves.
* the manifest is signed over every field it claims, so tampering with the audio
  hash, the voice, the consent id, the instance or the timestamp invalidates it.
* an unknown hash is reported as **"no record found"**.  It is never reported as
  "not ours": absence of a record is not evidence of absence (the file may have
  been transcoded, cropped or simply never registered here).
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import soundfile as sf

from app.services.clone_crypto import Ed25519PrivateKey, Ed25519PublicKey, sign, verify

#: The fields covered by the manifest signature, in canonical order.
SIGNED_MANIFEST_FIELDS: tuple[str, ...] = (
    "audioSha256",
    "voiceId",
    "consentId",
    "instanceId",
    "createdAt",
    "sampleRate",
    "channels",
)

#: The only wording a negative lookup may use.  Exported so tests and support
#: tooling assert the exact string rather than a paraphrase.
NO_RECORD_STATUS = "no record found"

VERIFIED_STATUS = "verified"
INVALID_SIGNATURE_STATUS = "signature invalid"


def canonical_json(payload: dict[str, Any]) -> bytes:
    """Deterministic bytes for signing (sorted keys, no whitespace)."""
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


#: Decoded-size ceiling for any audio this module hashes.  The upload limit
#: bounds *compressed* bytes, and a highly compressed file (long silence in
#: FLAC, say) passes it and expands by orders of magnitude when decoded.  The
#: ceiling is expressed as the most audio a legitimate file plausibly carries —
#: one hour at 48 kHz stereo — and counted in samples (frames x channels), so a
#: header claiming an absurd sample rate or channel count cannot slip past a
#: duration-only test.  A render is far below it (the 10,000-character synthesis
#: cap is well under an hour of mono 24 kHz audio).
MAX_DECODED_DURATION_SECONDS = 60 * 60
MAX_DECODED_SAMPLE_RATE = 48_000
MAX_DECODED_CHANNELS = 2
MAX_DECODED_SAMPLES = (
    MAX_DECODED_DURATION_SECONDS * MAX_DECODED_SAMPLE_RATE * MAX_DECODED_CHANNELS
)

#: Samples (frames x channels) decoded per read.  Hashing streams through blocks
#: of this size, so memory stays bounded whatever the file claims.
DECODE_BLOCK_SAMPLES = 1 << 20


class DecodedAudioTooLargeError(ValueError):
    """Decoding the audio would exceed its decoded-sample ceiling."""


@contextmanager
def open_bounded(
    audio: bytes, *, max_samples: int = MAX_DECODED_SAMPLES
) -> Iterator[sf.SoundFile]:
    """Open ``audio`` for decoding, refusing it if its header claims too much.

    Only the header is read here: ``frames x channels`` is checked **before**
    any sample is decoded.  Read through :func:`read_blocks`, which re-checks
    the count while streaming, so a header that understates the length still
    stops at the ceiling.
    """
    with sf.SoundFile(io.BytesIO(audio)) as handle:
        channels = int(handle.channels)
        if channels < 1:
            raise ValueError("The audio declares no channels.")
        claimed = int(handle.frames) * channels
        if claimed > max_samples:
            raise DecodedAudioTooLargeError(
                f"The audio decodes to {claimed} samples, more than the "
                f"{max_samples}-sample limit."
            )
        yield handle


def read_blocks(
    handle: sf.SoundFile,
    *,
    dtype: str = "int16",
    max_samples: int = MAX_DECODED_SAMPLES,
) -> Iterator[np.ndarray]:
    """Yield C-contiguous ``(frames, channels)`` blocks with bounded memory.

    Each block holds at most :data:`DECODE_BLOCK_SAMPLES` samples, and the
    running total may not exceed ``max_samples`` whatever the header said.
    """
    channels = int(handle.channels)
    block_frames = max(1, DECODE_BLOCK_SAMPLES // channels)
    decoded = 0
    while True:
        block = handle.read(block_frames, dtype=dtype, always_2d=True)
        if block.shape[0] == 0:
            return
        decoded += int(block.shape[0]) * channels
        if decoded > max_samples:
            raise DecodedAudioTooLargeError(
                f"The audio decodes to more than the {max_samples}-sample limit."
            )
        yield np.ascontiguousarray(block)


def decode_pcm(wav_bytes: bytes) -> tuple[np.ndarray, int, int]:
    """Decode WAV bytes to ``(int16 samples, sample_rate, channels)``.

    Integer PCM is canonical: the container's header, metadata chunks and
    wrapping are discarded, so two containers carrying the same samples hash
    identically.  Refused above :data:`MAX_DECODED_SAMPLES`; hashing goes
    through :func:`hash_pcm`, which never holds the whole file.
    """
    with open_bounded(wav_bytes) as handle:
        channels = int(handle.channels)
        blocks = list(read_blocks(handle))
        data = (
            np.concatenate(blocks) if blocks else np.zeros((0, channels), dtype=np.int16)
        )
        return np.ascontiguousarray(data), int(handle.samplerate), channels


def hash_pcm(wav_bytes: bytes) -> tuple[str, int, int]:
    """``(sha256 hex, sample_rate, channels)`` over the decoded int16 PCM.

    Streams in bounded blocks.  The digest equals SHA-256 over the whole
    interleaved int16 array, so it matches every manifest already signed.
    """
    digest = hashlib.sha256()
    with open_bounded(wav_bytes) as handle:
        for block in read_blocks(handle):
            digest.update(block.tobytes())
        return digest.hexdigest(), int(handle.samplerate), int(handle.channels)


def audio_sha256(wav_bytes: bytes) -> str:
    """SHA-256 over the decoded PCM samples of ``wav_bytes``."""
    return hash_pcm(wav_bytes)[0]


def build_manifest(
    *,
    private_key: Ed25519PrivateKey,
    audio: bytes,
    voice_id: str,
    consent_id: str | None,
    instance_id: str,
    created_at: str,
) -> dict[str, Any]:
    """Build and sign a manifest for one rendered file."""
    digest, sample_rate, channels = hash_pcm(audio)
    payload: dict[str, Any] = {
        "audioSha256": digest,
        "voiceId": voice_id,
        "consentId": consent_id,
        "instanceId": instance_id,
        "createdAt": created_at,
        "sampleRate": sample_rate,
        "channels": channels,
    }
    manifest = dict(payload)
    manifest["signature"] = sign(private_key, canonical_json(payload))
    return manifest


def manifest_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    """The signed subset of a manifest, as a new dict."""
    return {field: manifest.get(field) for field in SIGNED_MANIFEST_FIELDS}


def verify_manifest(manifest: dict[str, Any], public_key: Ed25519PublicKey) -> bool:
    """Whether the manifest's signature covers its claimed fields."""
    signature = manifest.get("signature")
    if not isinstance(signature, str) or not signature:
        return False
    return verify(public_key, canonical_json(manifest_payload(manifest)), signature)


__all__ = [
    "DECODE_BLOCK_SAMPLES",
    "INVALID_SIGNATURE_STATUS",
    "MAX_DECODED_CHANNELS",
    "MAX_DECODED_DURATION_SECONDS",
    "MAX_DECODED_SAMPLES",
    "MAX_DECODED_SAMPLE_RATE",
    "NO_RECORD_STATUS",
    "SIGNED_MANIFEST_FIELDS",
    "VERIFIED_STATUS",
    "audio_sha256",
    "build_manifest",
    "canonical_json",
    "DecodedAudioTooLargeError",
    "decode_pcm",
    "hash_pcm",
    "open_bounded",
    "read_blocks",
    "manifest_payload",
    "verify_manifest",
]
