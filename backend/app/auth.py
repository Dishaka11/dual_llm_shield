import secrets

from fastapi import Header, HTTPException, status

from app.config import settings


def _extract_api_key(
    x_shield_api_key: str | None,
    authorization: str | None,
) -> str | None:
    if x_shield_api_key:
        return x_shield_api_key.strip()

    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()

    return None


async def require_gateway_auth(
    x_shield_api_key: str | None = Header(default=None, alias="X-Shield-Api-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    """Protect gateway routes with a shared API key when SHIELD_API_KEY is configured."""
    expected_key = settings.SHIELD_API_KEY.strip()
    if not expected_key:
        return

    provided_key = _extract_api_key(x_shield_api_key, authorization)
    if not provided_key or not secrets.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing gateway API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
