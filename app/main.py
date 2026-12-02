"""FastAPI app factory.  Run:  uv run uvicorn app.main:app --reload"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import app_routes, auth
from app.core.config import settings
from app.core.errors import install_error_handlers
from app.core.firebase import get_app
from app.core.logging import RequestIdMiddleware, configure_logging
from app.ml.registry import get_registry


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    get_app()  # fail fast on bad Firebase configuration
    get_registry().load()  # SI-2: models loaded once at startup
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="LifeFriction API",
        version="0.1.0",
        description="Diagnose (XGBoost) -> Predict (2x Random Forest + SHAP) -> Prescribe (JITAI + AI Coach).",
        lifespan=lifespan,
        docs_url=f"{settings.api_prefix}/docs",
        openapi_url=f"{settings.api_prefix}/openapi.json",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,  # auth is a bearer token (Firebase ID token), no cookies
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-Timezone"],
        expose_headers=["X-Request-ID"],
    )
    app.add_middleware(RequestIdMiddleware)
    install_error_handlers(app)

    api = APIRouter(prefix=settings.api_prefix)
    api.include_router(auth.router)
    api.include_router(app_routes.router)

    @api.get("/health", tags=["health"])
    def health() -> JSONResponse:
        """Render health check. 503 when the models aren't loaded, so a broken deploy never goes live."""
        reg = get_registry()
        ok = reg.ensure_loaded()
        body = {
            "status": "ok" if ok else "degraded",
            "environment": settings.environment,
            "models": {"available": ok, "version": reg.model_version, "reason": None if ok else reg.reason},
        }
        return JSONResponse(body, status_code=200 if ok else 503)

    app.include_router(api)
    return app


app = create_app()
