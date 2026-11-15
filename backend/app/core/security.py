"""Upload hardening, identifier validation and optional API-key protection."""
from __future__ import annotations

import re
import secrets
import unicodedata
from pathlib import Path

from fastapi import Header, HTTPException, status

from .config import get_settings

_ID = re.compile(r"^[a-f0-9]{32}$")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def validate_id(value: str, label: str = "identifier") -> str:
    """Identifiers are server-generated UUID hex strings; anything else is rejected."""
    if not _ID.match(value or ""):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown {label}.")
    return value


def safe_filename(filename: str | None) -> str:
    """Strip directories and unusual characters from a client supplied filename."""
    name = (filename or "upload").replace("\\", "/").split("/")[-1]
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = _UNSAFE.sub("_", name).lstrip(".") or "upload"
    stem, suffix = Path(name).stem[:80] or "upload", Path(name).suffix.lower()
    return f"{stem}{suffix}"


def ensure_within(base: Path, candidate: Path) -> Path:
    """Guard against path traversal: ``candidate`` must stay inside ``base``."""
    base, candidate = base.resolve(), candidate.resolve()
    if base != candidate and base not in candidate.parents:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid storage path.")
    return candidate


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """If AUTOML_API_KEY is configured, every API call must send it in ``X-API-Key``."""
    expected = get_settings().api_key
    if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid X-API-Key header.")
