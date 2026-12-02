"""Standard JSON error body (SD-11): {"code", "message", "errors"?, "request_id"}.

Clients map `code` to UI behaviour and show `message` directly.
"""

import logging
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.messages import MSG

log = logging.getLogger("app.errors")


class AppError(Exception):
    """Raise for any expected, user-facing failure."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        headers: dict[str, str] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers
        self.extra = extra or {}


def bad_request(code: str, message: str, **extra: Any) -> AppError:
    return AppError(status.HTTP_400_BAD_REQUEST, code, message, extra=extra)


def not_found() -> AppError:
    return AppError(status.HTTP_404_NOT_FOUND, "not_found", MSG["NOT_FOUND"])


def unauthorized(code: str = "unauthorized", message: str = MSG["UNAUTHORIZED"]) -> AppError:
    return AppError(status.HTTP_401_UNAUTHORIZED, code, message, headers={"WWW-Authenticate": "Bearer"})


def _body(request: Request, code: str, message: str, **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"code": code, "message": message, **extra}
    rid = getattr(request.state, "request_id", None)
    if rid:
        body["request_id"] = rid
    return body


def _field_name(loc: tuple[Any, ...]) -> str:
    parts = [str(p) for p in loc if p not in ("body", "query", "path")]
    return ".".join(parts) or "request"


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            _body(request, exc.code, exc.message, **exc.extra),
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = []
        for e in exc.errors():
            msg = e.get("msg", "Invalid value")
            # Pydantic prefixes custom ValueError messages with "Value error, ".
            msg = msg.removeprefix("Value error, ")
            errors.append({"field": _field_name(tuple(e.get("loc", ()))), "message": msg})
        log.warning("validation_failed path=%s fields=%s", request.url.path, [e["field"] for e in errors])
        return JSONResponse(
            _body(request, "validation_error", errors[0]["message"] if errors else "Invalid request", errors=errors),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed", 401: "unauthorized"}.get(exc.status_code, "http_error")
        message = MSG["NOT_FOUND"] if exc.status_code == 404 else str(exc.detail)
        return JSONResponse(
            _body(request, code, message), status_code=exc.status_code, headers=getattr(exc, "headers", None)
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        # Stack trace goes to the server log only (SD-11); never to the client.
        log.exception("unhandled_error path=%s", request.url.path)
        return JSONResponse(_body(request, "server_error", MSG["MSG-18"]), status_code=500)
