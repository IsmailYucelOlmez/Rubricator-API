import hmac

from fastapi import HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings

_bearer = HTTPBearer(auto_error=False)


def verify_api_key(
    credentials: HTTPAuthorizationCredentials | None = Security(_bearer),
) -> None:
    """Shared-secret check for every non-public route; open only when no key is configured."""
    if not settings.api_key:
        return
    # Compared as bytes: compare_digest raises on non-ASCII str, and headers may carry it.
    if credentials is None or not hmac.compare_digest(
        credentials.credentials.encode(), settings.api_key.encode()
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
