"""Middleware and security dependencies for request processing."""

import hashlib
import hmac
import tempfile
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from loguru import logger
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.utils import g_config

# Persistent directory for storing generated media
MEDIA_STORE_DIR = Path(g_config.storage.media_path)
MEDIA_STORE_DIR.mkdir(parents=True, exist_ok=True)


class RequestBodyLimitMiddleware:
    """Reject request bodies past a local ceiling, before the app buffers them.

    A declared `content-length` is refused up front; a chunked body is measured as it arrives
    and cut off once it crosses the limit. The ceiling exists to bound this process's memory,
    not to describe what Gemini Web will accept - the upstream decides that for itself.
    """

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        """Initialize middleware with ASGI app and maximum allowed body size in bytes."""
        self.app = app
        self.max_body_bytes = max(0, max_body_bytes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Process ASGI HTTP request and enforce body size limit."""
        if scope["type"] != "http" or self.max_body_bytes == 0:
            await self.app(scope, receive, send)
            return

        content_length = next(
            (
                value
                for name, value in scope.get("headers", [])
                if name.lower() == b"content-length"
            ),
            None,
        )
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                declared_size = 0
            if declared_size > self.max_body_bytes:
                await self._send_too_large(scope, receive, send)
                return

        received = 0
        overflowed = False

        async def limited_receive() -> Message:
            nonlocal overflowed, received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    overflowed = True
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=self._detail(),
                    )
            return message

        async def limited_send(message: Message) -> None:
            # FastAPI turns the receive error into its own generic envelope; drop that so the
            # surface-appropriate body below is what the client actually gets.
            if not overflowed:
                await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except HTTPException:
            if not overflowed:
                raise

        if overflowed:
            await self._send_too_large(scope, receive, send)

    def _detail(self) -> str:
        return (
            f"Request body exceeds the wrapper safety ceiling of {self.max_body_bytes} bytes. "
            "This is a local resource guard, not Gemini Web's upstream input limit."
        )

    async def _send_too_large(self, scope: Scope, receive: Receive, send: Send) -> None:
        detail = self._detail()
        response = error_response(
            str(scope.get("path", "")),
            status.HTTP_413_CONTENT_TOO_LARGE,
            detail,
        )
        await response(scope, receive, send)


def get_media_store_dir() -> Path:
    """Returns a persistent directory for storing media."""
    return MEDIA_STORE_DIR


def get_media_token(filename: str) -> str:
    """Generate a HMAC-SHA256 token for a filename using the API key."""
    secret = g_config.server.api_key
    if not secret:
        return ""

    msg = filename.encode("utf-8")
    secret_bytes = secret.encode("utf-8")
    return hmac.new(secret_bytes, msg, hashlib.sha256).hexdigest()


def verify_media_token(filename: str, token: str | None) -> bool:
    """Verify the provided token against the filename."""
    if expected := get_media_token(filename):
        return hmac.compare_digest(token, expected) if token else False
    return True  # No auth required


def cleanup_expired_media(retention_days: int = 14, ttl_seconds: int | None = None) -> int:
    """Delete media files in MEDIA_STORE_DIR older than retention window."""
    if ttl_seconds is not None:
        seconds = max(0, int(ttl_seconds))
    elif retention_days > 0:
        seconds = retention_days * 24 * 60 * 60
    else:
        return 0

    if seconds <= 0:
        return 0

    now = time.time()
    cutoff = now - seconds

    count = 0
    for file_path in MEDIA_STORE_DIR.iterdir():
        if not file_path.is_file():
            continue
        try:
            if file_path.stat().st_mtime < cutoff:
                file_path.unlink()
                count += 1
        except Exception as e:
            logger.warning(f"Failed to delete expired media {file_path}: {e}")

    if count > 0:
        logger.info(f"Cleaned up {count} expired media files.")
    return count


_OPENAI_ERROR_TYPES = {
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    429: "rate_limit_error",
}

_GRPC_STATUS = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    413: "RESOURCE_EXHAUSTED",
    429: "RESOURCE_EXHAUSTED",
    503: "UNAVAILABLE",
}


def google_error_body(status_code: int, message: str) -> dict[str, Any]:
    """An error in the envelope of Google's API."""
    grpc_status = _GRPC_STATUS.get(status_code, "INTERNAL")
    return {"error": {"code": status_code, "message": message, "status": grpc_status}}


def has_google_api_key(request: Request) -> bool:
    """Whether a request sends its key the way Google's Gen AI SDKs do."""
    return "x-goog-api-key" in request.headers or "key" in request.query_params


def _uses_google_envelope(request: Request) -> bool:
    """Whether an error for this request belongs in Google's error envelope."""
    path = request.url.path
    return path.startswith("/v1/models/") or (path == "/v1/models" and has_google_api_key(request))


def error_response(
    path: str, status_code: int, message: str, *, google: bool = False
) -> JSONResponse:
    """An HTTP error in the envelope of the API that `path` belongs to."""
    if google or path.startswith("/v1/models/"):
        return JSONResponse(
            status_code=status_code, content=google_error_body(status_code, message)
        )

    error_type = _OPENAI_ERROR_TYPES.get(
        status_code, "invalid_request_error" if status_code < 500 else "server_error"
    )
    body = {"error": {"message": message, "type": error_type, "param": None, "code": None}}
    return JSONResponse(status_code=status_code, content=body)


def add_exception_handlers(app: FastAPI) -> None:
    """Answer every error in the envelope of the API the request was made to."""

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        response = error_response(
            request.url.path,
            exc.status_code,
            str(exc.detail),
            google=_uses_google_envelope(request),
        )
        response.headers.update(exc.headers or {})  # e.g. `Allow` on a 405
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        """A malformed request is a 400 in both APIs, not FastAPI's 422."""
        return error_response(
            request.url.path,
            400,
            f"Invalid request: {exc.errors() or exc}",
            google=_uses_google_envelope(request),
        )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        return error_response(
            request.url.path, 500, str(exc), google=_uses_google_envelope(request)
        )


def get_temp_dir():
    """Yield a temporary directory path and clean it up afterwards."""
    temp_dir = tempfile.TemporaryDirectory()
    try:
        yield Path(temp_dir.name)
    finally:
        temp_dir.cleanup()


def verify_gemini_api_key(request: Request):
    """Gemini-style auth: x-goog-api-key header, key= query param, or Bearer fallback."""
    if not g_config.server.api_key:
        return ""

    # 1) x-goog-api-key header
    if api_key := request.headers.get("x-goog-api-key"):
        if api_key != g_config.server.api_key:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Wrong API key")
        return api_key

    # 2) key= query parameter
    if api_key := request.query_params.get("key"):
        if api_key != g_config.server.api_key:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Wrong API key")
        return api_key

    # 3) fall back to Authorization: Bearer
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        api_key = auth_header[7:]
        if api_key != g_config.server.api_key:
            raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Wrong API key")
        return api_key

    raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing API key")


def verify_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False)),
):
    """Verify Bearer token against configured API key."""
    if not g_config.server.api_key:
        return ""

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing token")

    api_key = credentials.credentials
    if not hmac.compare_digest(api_key, g_config.server.api_key):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="Wrong API key")

    return api_key


async def verify_request_api_key(request: Request) -> str:
    """Verify an OpenAI Bearer token for routes that dispatch auth styles themselves."""
    credentials = await HTTPBearer(auto_error=False)(request)
    return verify_api_key(credentials)


def add_request_size_limit_middleware(app: FastAPI) -> None:
    """Register request body limit middleware on the FastAPI app."""
    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_body_bytes=g_config.server.max_request_body_bytes,
    )


def add_cors_middleware(app: FastAPI):
    """Register CORS middleware on the FastAPI app if enabled."""
    if g_config.cors.enabled:
        cors = g_config.cors
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors.allow_origins,
            allow_credentials=cors.allow_credentials,
            allow_methods=cors.allow_methods,
            allow_headers=cors.allow_headers,
        )
