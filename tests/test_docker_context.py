"""The Docker build context must never carry voice-cloning secrets or state.

Both Dockerfiles run ``COPY data/ data/`` and ``scripts/generate_clone_keys.py``
writes into ``data/`` by default, so anything under ``data/`` that
``.dockerignore`` does not exclude ends up in an image layer.  These tests check
the *default* clone paths from :class:`app.config.Settings` (and representative
files inside the clone directories) against ``.dockerignore`` using Docker's
pattern rules, so moving a default without moving the exclusion fails here.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pytest

from app.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=None)
def _rules() -> tuple[tuple[bool, re.Pattern[str]], ...]:
    """``(negated, regex)`` per ``.dockerignore`` line, in file order."""
    rules = []
    for raw in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pattern = line[1:].strip() if negated else line
        pattern = pattern.strip("/")
        regex = ""
        i = 0
        while i < len(pattern):
            if pattern.startswith("**/", i):
                regex += "(?:.*/)?"
                i += 3
            elif pattern.startswith("**", i):
                regex += ".*"
                i += 2
            elif pattern[i] == "*":
                regex += "[^/]*"
                i += 1
            elif pattern[i] == "?":
                regex += "[^/]"
                i += 1
            else:
                regex += re.escape(pattern[i])
                i += 1
        rules.append((negated, re.compile(regex + r"\Z")))
    return tuple(rules)


def _excluded(path: str) -> bool:
    """Docker semantics: last matching rule wins; a matched directory takes its tree."""
    parts = Path(path).parts
    candidates = ["/".join(parts[: n + 1]) for n in range(len(parts))]
    excluded = False
    for candidate in candidates:
        for negated, regex in _rules():
            if regex.match(candidate):
                excluded = not negated
        if excluded:
            return True
    return excluded


_DEFAULTS = Settings.model_fields


def _default(name: str) -> str:
    return str(_DEFAULTS[name].default)


SECRET_PATHS = [
    _default("clone_signing_key_path"),
    _default("clone_reference_key_path"),
    _default("clone_approvers_path"),
    _default("clone_store_dir"),
    f"{_default('clone_store_dir')}/registry.json",
    f"{_default('clone_store_dir')}/manifests.jsonl",
    f"{_default('clone_store_dir')}/manifests.json",
    f"{_default('clone_store_dir')}/audit.jsonl",
    f"{_default('clone_store_dir')}/voices/clone_x/consent.json",
    f"{_default('clone_store_dir')}/voices/clone_x/embedding.enc",
    f"{_default('clone_store_dir')}/voices/clone_x/reference.wav.enc",
    # A clone's preview is the subject's voice.
    "data/previews/clone_x.wav",
    # Keys generated under a non-default name or directory below data/.
    "data/secrets/other_signing_key.pem",
    "data/other.key",
]


@pytest.mark.parametrize("path", SECRET_PATHS)
def test_clone_secrets_and_state_are_excluded_from_the_build_context(path):
    assert path.startswith("data/"), "every default clone path lives under data/"
    assert _excluded(path), f"{path} would be copied into the image by COPY data/ data/"


@pytest.mark.parametrize(
    "path", [_default("designed_voices_path"), _default("lexicon_file_path"), "app/main.py"]
)
def test_shipped_data_is_still_in_the_build_context(path):
    assert (REPO_ROOT / path).exists()
    assert not _excluded(path), f"{path} is needed in the image and must not be ignored"


def test_the_matcher_follows_docker_rules():
    """Guard the helper itself, so the tests above cannot pass vacuously."""
    assert _excluded(".venv/bin/python")
    assert _excluded(".env")
    assert _excluded("models/chatterbox/t3_cfg.safetensors")
    assert not _excluded("models/kokoro-v1.0.onnx")
    assert not _excluded("app/services/clone_store.py")
    # Docker anchors a pattern without ``**`` at the context root.
    assert not _excluded("app/data/keys/x.json")
