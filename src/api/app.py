"""
FastAPI application for document extraction service.

Provides REST API with comprehensive middleware,
security features, monitoring, and OpenAPI documentation.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import get_logger, get_settings


logger = get_logger(__name__)


# V3 Phase 8 — Sanitise client-supplied tracking IDs.
# ``X-Request-ID`` is interpolated into log fields, response headers,
# audit metadata, AND filesystem paths (upload temp dirs). A raw
# header value containing path-separator chars or control bytes lets
# callers traverse the temp dir, inject log entries, or split response
# headers. We accept only [A-Za-z0-9_-]{1,64} and fall back to a
# fresh UUID4 hex when the input is empty / malformed.
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _safe_request_id(raw: str | None) -> str:
    """Return a sanitised request id safe for paths / headers / logs.

    Accepts the input only if it matches ``[A-Za-z0-9_-]{1,64}``;
    otherwise mints a fresh ``uuid.uuid4().hex``. Empty / None
    input always mints a fresh id.
    """
    if not raw:
        return uuid.uuid4().hex
    raw = raw.strip()
    if not raw or len(raw) > 64 or not _REQUEST_ID_RE.match(raw):
        return uuid.uuid4().hex
    return raw


API_VERSION = "1.0.0"
API_TITLE = "PDF Document Extraction API"
API_DESCRIPTION = """
## Document Extraction API

Enterprise-grade API for extracting structured data from PDF documents.

### Features

- **Sync Processing**: Process documents synchronously for immediate results
- **Async Processing**: Queue documents for background processing
- **Batch Processing**: Process multiple documents in a single request
- **Multiple Export Formats**: JSON, Excel, or both
- **PHI Masking**: HIPAA-compliant data handling
- **Confidence Scoring**: Per-field confidence with thresholds
- **Validation**: Multi-layer anti-hallucination system

### Security Features

- **AES-256 Encryption**: HIPAA-compliant data encryption at rest
- **JWT Authentication**: Secure token-based authentication
- **RBAC**: Role-based access control with granular permissions
- **Audit Logging**: Tamper-evident audit logs for compliance
- **Rate Limiting**: Per-client and per-endpoint rate limits

### Monitoring

- **Prometheus Metrics**: Comprehensive application metrics
- **Health Checks**: Liveness, readiness, and deep health probes
- **Alerting**: Multi-channel alert notifications

### Authentication

API key or JWT authentication is required for all endpoints.
- Bearer token: `Authorization: Bearer <token>`
- API key: `X-API-Key: <key>`

### Rate Limiting

- Sync processing: 10 requests per minute
- Async processing: 100 requests per minute
- Batch processing: 5 requests per minute
- Export: 30 requests per minute

### Error Handling

All errors return a standard error response with:
- `error`: Error type
- `message`: Human-readable message
- `details`: Additional error details
- `request_id`: Request tracking ID
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan handler.

    Initializes and cleans up resources on startup/shutdown.
    """
    logger.info("api_startup", version=API_VERSION)

    # Initialize monitoring
    try:
        from src.monitoring.metrics import MetricsCollector

        collector = MetricsCollector()
        app.state.metrics_collector = collector
        logger.info("metrics_initialized")
    except Exception as e:
        logger.warning("metrics_init_failed", error=str(e))

    # Initialize alert manager
    try:
        from src.monitoring.alerts import AlertManager, get_default_alert_rules

        alert_manager = AlertManager()
        for rule in get_default_alert_rules():
            alert_manager.add_rule(rule)
        app.state.alert_manager = alert_manager
        logger.info("alerts_initialized")
    except Exception as e:
        logger.warning("alerts_init_failed", error=str(e))

    yield

    # Cleanup on shutdown
    logger.info("api_shutdown")

    # Cleanup temporary files if needed
    try:
        import asyncio

        from src.security.data_cleanup import TempFileManager

        temp_manager = TempFileManager()
        await asyncio.to_thread(temp_manager.cleanup_all)
        logger.info("temp_files_cleaned")
    except Exception as e:
        logger.warning("temp_cleanup_failed", error=str(e))


def create_app(
    enable_security: bool = True,
    enable_metrics: bool = True,
    enable_audit: bool = True,
    enable_rate_limiting: bool = True,
) -> FastAPI:
    """
    Create and configure the FastAPI application.

    Args:
        enable_security: Enable security middleware (headers, auth).
        enable_metrics: Enable Prometheus metrics collection.
        enable_audit: Enable HIPAA-compliant audit logging.
        enable_rate_limiting: Enable request rate limiting.

    Returns:
        Configured FastAPI application.
    """
    settings = get_settings()

    app = FastAPI(
        title=API_TITLE,
        description=API_DESCRIPTION,
        version=API_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Configure CORS - strict security requirements
    cors_origins = getattr(getattr(settings, "api", None), "cors_origins", None)
    if not cors_origins:
        # Development defaults - strict even for dev
        cors_origins = ["http://localhost:3000"]
        logger.warning("cors_origins_not_configured", using_defaults=cors_origins)

    # Production validation: NEVER allow wildcards with credentials
    is_production = str(getattr(settings, "app_env", "")).lower() == "production"

    if is_production:
        for origin in cors_origins:
            if not origin.startswith("https://"):
                raise ValueError(
                    f"Production CORS origins must use HTTPS: {origin}. "
                    "HTTP origins are not secure for production."
                )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE"],  # Removed OPTIONS (handled automatically)
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-API-Key",
            "X-Request-ID",
            "X-CSRF-Token",
        ],
        max_age=3600,  # Cache preflight for 1 hour
    )

    # Add security headers middleware
    if enable_security:
        try:
            from src.api.middleware import SecurityHeadersMiddleware

            app.add_middleware(SecurityHeadersMiddleware)
            logger.info("security_headers_middleware_enabled")
        except ImportError as e:
            logger.warning("security_headers_middleware_unavailable", error=str(e))

    # Add metrics middleware
    if enable_metrics:
        try:
            from src.api.middleware import MetricsMiddleware

            app.add_middleware(MetricsMiddleware)
            logger.info("metrics_middleware_enabled")
        except ImportError as e:
            logger.warning("metrics_middleware_unavailable", error=str(e))

    # Add audit middleware
    if enable_audit:
        try:
            from src.api.middleware import AuditMiddleware

            app.add_middleware(
                AuditMiddleware,
                log_dir="./logs/audit",
                mask_phi=True,
            )
            logger.info("audit_middleware_enabled")
        except ImportError as e:
            logger.warning("audit_middleware_unavailable", error=str(e))

    # Add rate limiting middleware
    if enable_rate_limiting:
        try:
            from src.api.middleware import RateLimitMiddleware

            app.add_middleware(
                RateLimitMiddleware,
                default_rpm=60,
                burst_size=10,
            )
            logger.info("rate_limit_middleware_enabled")
        except ImportError as e:
            logger.warning("rate_limit_middleware_unavailable", error=str(e))

    # V3 Phase 8 — Auth middleware. ``api.auth_enabled`` is a
    # first-class Settings field; production-mode validator refuses to
    # boot with auth off unless ``AUTH_BYPASS_ACK`` is set.
    auth_enabled = settings.api.auth_enabled
    if enable_security and auth_enabled:
        try:
            from src.api.middleware import AuthenticationMiddleware
            from src.security.rbac import RBACManager

            rbac_manager = RBACManager(
                secret_key=settings.security.secret_key.get_secret_value(),
            )
            app.add_middleware(
                AuthenticationMiddleware,
                rbac_manager=rbac_manager,
            )
            app.state.rbac_manager = rbac_manager
            logger.info("authentication_middleware_enabled")
        except ImportError as e:
            logger.warning("authentication_middleware_unavailable", error=str(e))
    elif enable_security and not auth_enabled:
        logger.warning(
            "authentication_middleware_disabled",
            reason="api.auth_enabled=False",
            note=(
                "Production deployments must set API_AUTH_ENABLED=true "
                "or AUTH_BYPASS_ACK=acknowledged"
            ),
        )

    # V3 Phase 8 — Tenant resolver middleware. Mounted after
    # AuthenticationMiddleware so JWT claims (which carry the
    # canonical ``tenant_id``) are populated on ``request.state``
    # before this middleware reads them. Mounted before
    # RateLimitMiddleware which already consults
    # ``request.state.tenant_id``.
    try:
        from src.api.tenant_middleware import TenantResolverMiddleware

        app.add_middleware(
            TenantResolverMiddleware,
            default_tenant_id=settings.api.default_tenant_id,
            enabled=settings.api.multi_tenant_enabled,
        )
        logger.info(
            "tenant_resolver_middleware_enabled",
            multi_tenant=settings.api.multi_tenant_enabled,
            default_tenant=settings.api.default_tenant_id,
        )
    except ImportError as e:
        logger.warning("tenant_resolver_middleware_unavailable", error=str(e))

    # Add custom request tracking middleware
    @app.middleware("http")
    async def request_middleware(request: Request, call_next: Any) -> Response:
        """Add request ID and timing to all requests.

        V3 Phase 8 — request_id is sanitised before any downstream use
        (filesystem paths, log fields, response headers). See
        ``_safe_request_id`` for the validation rule.
        """
        request_id = _safe_request_id(request.headers.get("X-Request-ID"))
        start_time = time.perf_counter()

        # Store request ID in state for access in routes
        request.state.request_id = request_id

        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error(
                "request_error",
                request_id=request_id,
                path=request.url.path,
                error=str(exc),
            )
            return JSONResponse(
                status_code=500,
                content={
                    "error": "internal_error",
                    "message": "An unexpected error occurred",
                    "request_id": request_id,
                    "timestamp": datetime.now(UTC).isoformat(),
                },
            )

        # Add response headers
        duration_ms = (time.perf_counter() - start_time) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"

        logger.info(
            "request_completed",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round(duration_ms, 2),
        )

        return response

    # Register exception handlers
    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        """Handle validation errors."""
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return JSONResponse(
            status_code=400,
            content={
                "error": "validation_error",
                "message": str(exc),
                "request_id": request_id,
                "timestamp": datetime.now(UTC).isoformat(),
            },
        )

    @app.exception_handler(FileNotFoundError)
    async def file_not_found_handler(
        request: Request,
        exc: FileNotFoundError,
    ) -> JSONResponse:
        """Handle file not found errors."""
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return JSONResponse(
            status_code=404,
            content={
                "error": "file_not_found",
                "message": str(exc),
                "request_id": request_id,
                "timestamp": datetime.now(UTC).isoformat(),
            },
        )

    @app.exception_handler(PermissionError)
    async def permission_error_handler(
        request: Request,
        exc: PermissionError,
    ) -> JSONResponse:
        """Handle permission errors."""
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        return JSONResponse(
            status_code=403,
            content={
                "error": "permission_denied",
                "message": str(exc),
                "request_id": request_id,
                "timestamp": datetime.now(UTC).isoformat(),
            },
        )

    # Register routes
    from src.api.routes.auth import router as auth_router
    from src.api.routes.dashboard import router as dashboard_router
    from src.api.routes.documents import router as documents_router
    from src.api.routes.era_eob import router as era_eob_router
    from src.api.routes.health import router as health_router
    from src.api.routes.queue import router as queue_router
    from src.api.routes.schemas import router as schemas_router
    from src.api.routes.tasks import router as tasks_router
    from src.api.routes.webhooks import router as webhooks_router

    app.include_router(auth_router, prefix="/api/v1", tags=["Authentication"])
    app.include_router(documents_router, prefix="/api/v1", tags=["Documents"])
    app.include_router(era_eob_router, prefix="/api/v1", tags=["ERA to EOB"])
    app.include_router(tasks_router, prefix="/api/v1", tags=["Tasks"])
    app.include_router(health_router, prefix="/api/v1", tags=["Health"])
    app.include_router(schemas_router, prefix="/api/v1", tags=["Schemas"])
    app.include_router(dashboard_router, prefix="/api/v1", tags=["Dashboard"])
    app.include_router(queue_router, prefix="/api/v1", tags=["Queue"])
    app.include_router(webhooks_router, prefix="/api/v1", tags=["Webhooks"])

    # Root endpoint
    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        """Root endpoint redirect to docs."""
        return {
            "message": "PDF Document Extraction API",
            "version": API_VERSION,
            "docs": "/docs",
        }

    # Favicon endpoint (prevents 404 errors)
    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        """Return empty favicon to prevent 404 errors."""
        # Return a minimal 1x1 transparent PNG
        import base64

        png_data = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )
        return Response(content=png_data, media_type="image/png")

    return app


# Create default app instance
app = create_app()
