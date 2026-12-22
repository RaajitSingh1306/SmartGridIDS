"""API-key check. Empty API_KEY (the default) = no auth, for lab use."""
import hmac

from fastapi import Header, HTTPException

from backend.config import settings


def key_ok(candidate: str | None) -> bool:
    """Return True if auth is disabled or candidate matches the configured API key."""
    if not settings.api_key:
        return True
    return candidate is not None and hmac.compare_digest(candidate, settings.api_key)


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """FastAPI dependency enforcing the X-API-Key header when API_KEY is set."""
    if not key_ok(x_api_key):
        raise HTTPException(401, "Missing or invalid X-API-Key")
