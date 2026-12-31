"""VideoAnnotator API Server.

FastAPI-based REST API for video annotation processing.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Scope

from ..utils.logging_config import console, get_logger
from ..version import __version__ as videoannotator_version
from .errors import register_error_handlers
from .middleware import ErrorLoggingMiddleware, RequestLoggingMiddleware
from .restart import boot_identity
from .v1 import api_router

API_VERSION = videoannotator_version

try:
    # Load environment variables from .env early (best-effort)
    from ..config_env import load_env_file

    load_env_file()
except Exception:
    pass


# Logging configuration is handled by entrypoints; this module uses the shared logger.
logger = get_logger("api")


# Apply SciPy compatibility patch for OpenFace 3.0 before any pipeline imports
def apply_scipy_compatibility_patch():
    """Apply SciPy compatibility patch for OpenFace 3.0 globally."""
    try:
        import scipy.integrate

        if not hasattr(scipy.integrate, "simps"):
            logger.info(
                "Applying scipy.integrate.simps compatibility patch for OpenFace 3.0"
            )
            scipy.integrate.simps = scipy.integrate.simpson
            logger.info("Successfully patched scipy.integrate.simps")
    except ImportError:
        pass  # SciPy not available
    except Exception as e:
        logger.warning(f"Failed to apply scipy compatibility patch: {e}")


# Apply patch early
apply_scipy_compatibility_patch()


def _warm_video_index() -> None:
    """Build the video index behind startup, so the first Videos page doesn't
    wait for it (seconds with a few thousand jobs on a slow disk, UAT #73)."""
    import threading

    def warm() -> None:
        try:
            from ..storage.config import get_storage_root
            from ..video_index import cached_index
            from .database import get_storage_backend

            cached_index(get_storage_backend(), uploads_root=get_storage_root())
        except Exception:
            logger.exception("Building the video index at startup failed")

    threading.Thread(target=warm, name="video-index-warm", daemon=True).start()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    # Startup
    logger.info("VideoAnnotator API server starting up...", extra={"event": "startup"})

    # Uvicorn's handlers exist by now; redact model server keys there too.
    from ..secrets_store import install_key_redaction

    install_key_redaction()

    from ..version import warn_if_unsupported_python

    warn_if_unsupported_python()

    # spec 016: weights moved to one directory in v1.6.0; say so once if an upgraded
    # install still has them in the old places, rather than silently re-downloading.
    from ..models_dir import directory_size, legacy_locations, models_dir

    if directory_size(models_dir()) == 0:
        old = legacy_locations()
        if old:
            logger.warning(
                f"Model weights are now kept in {models_dir()} "
                f"(set VIDEOANNOTATOR_MODELS_DIR to change it). Found weights in the "
                f"old locations {', '.join(str(p) for p in old)}: move them there to "
                "avoid downloading again, or delete them. "
                "`videoannotator diagnose models` shows sizes."
            )

    # Job folders moved the same way in v1.6.0 (from ./storage/jobs); old jobs
    # still open from where they are, since each recorded its folder.
    from ..storage.config import get_storage_root, legacy_storage_root

    old_jobs = legacy_storage_root()
    if old_jobs:
        logger.info(
            f"New jobs are kept in {get_storage_root()} (set STORAGE_ROOT to change "
            f"it). Jobs from earlier versions stay in {old_jobs} and still open; "
            "to keep using that folder for new jobs, set STORAGE_ROOT to it."
        )

    # Create any tables not yet present (e.g. saved_datasets/saved_pipeline_presets
    # added by 007-datasets-and-presets) -- idempotent, skips existing tables.
    # ALTER-TABLE-style column migrations for already-existing tables are
    # handled separately by migrate_to_v1_3_0() below.
    try:
        from ..database.database import create_tables

        create_tables()
    except Exception as e:
        logger.error(f"Database table creation failed: {e}")
        # Don't fail startup if this fails, but log prominently

    # spec 027: a try being answered when the server stopped will never finish.
    try:
        from .. import ask_history
        from ..database.database import SessionLocal

        with SessionLocal() as db:
            stopped = ask_history.stop_running_tries(db)
        if stopped:
            logger.info(f"Marked {stopped} unfinished Ask AI tries as stopped")
    except Exception as e:
        logger.error(f"Could not mark unfinished Ask AI tries as stopped: {e}")

    # Run database migrations (v1.3.0)
    try:
        from ..database.migrations import migrate_to_v1_3_0

        logger.info("Running database migrations...")
        migration_success = migrate_to_v1_3_0()
        if migration_success:
            logger.info("Database migrations completed successfully")
        else:
            logger.warning("Database migrations completed with warnings")
    except Exception as e:
        logger.error(f"Database migration failed: {e}")
        # Don't fail startup if migration fails, but log prominently

    # After the tables exist: on a fresh database the first API key has nowhere to go
    # before them, and authentication is on by default.
    try:
        from .startup import initialize_security

        logger.info("Initializing security configuration...")
        initialize_security()
        logger.info("Security configuration initialized")
    except Exception as e:
        logger.error(f"Security initialization failed: {e}")
        # Continue startup but log error

    # Resolve any extras-install jobs orphaned by an unclean shutdown/crash of
    # a previous process (specs/005-pipeline-extras-install) -- a job stuck
    # in pending/running from a process that no longer exists must not be
    # reported as silently running forever.
    try:
        from ..database.database import SessionLocal
        from ..database.models import ExtrasInstallJob, ExtrasInstallJobStatus
        from .extras_install import INTERRUPTED_NOTE

        db = SessionLocal()
        try:
            orphaned = (
                db.query(ExtrasInstallJob)
                .filter(
                    ExtrasInstallJob.status.in_(
                        ExtrasInstallJobStatus.ORPHANABLE_STATUSES
                    )
                )
                .all()
            )
            for job in orphaned:
                job.status = ExtrasInstallJobStatus.FAILED
                job.command_output = (
                    (job.command_output or "")
                    + f"\n{INTERRUPTED_NOTE} Server process restarted while this "
                    "install was in progress; result is unknown. Retry the "
                    "install if the extras group is still unavailable."
                ).strip()
                job.finished_at = datetime.now()
            if orphaned:
                db.commit()
                logger.warning(
                    f"[STARTUP] Marked {len(orphaned)} orphaned extras-install "
                    "job(s) as failed"
                )
        finally:
            db.close()
    except Exception as e:
        logger.error(f"Extras-install orphaned-job cleanup failed: {e}")
        # Don't fail startup if this cleanup fails, but log prominently

    # A container's Python environment is new whenever the container is
    # recreated (an update, a change of shared folders): install again what
    # the researcher installed before (spec 024, R7). Not outside a container,
    # where a missing package is the researcher's own doing.
    from ..results_folder import in_container

    if in_container():
        from .extras_install import restore_missing_groups

        for extra in restore_missing_groups():
            logger.info(
                f"[STARTUP] Restoring the '{extra}' pipelines installed earlier"
            )

    _check_videos_and_results()

    # Log server configuration
    from ..config_env import CORS_ORIGINS, get_bool_env

    # Read at startup rather than import so the test suite's setting always applies:
    # with it on, jobs other tests submitted get picked up and run real models,
    # which ran CI out of memory (macOS) and stack (Windows).
    background_processing = get_bool_env("VIDEOANNOTATOR_BACKGROUND_PROCESSING", True)

    logger.info(
        "Server configuration initialized",
        extra={
            "api_version": API_VERSION,
            "videoannotator_version": videoannotator_version,
            "logging": "enhanced",
            "middleware": ["CORS", "RequestLogging", "ErrorLogging"],
            "cors_origins": CORS_ORIGINS,
            "background_processing": (
                "enabled" if background_processing else "disabled"
            ),
        },
    )

    if background_processing:
        from .background_tasks import start_background_processing

        await start_background_processing()
        logger.info(
            "Background job processing started",
            extra={"component": "background_tasks"},
        )
        _warm_video_index()
    else:
        logger.warning(
            "Background job processing disabled (VIDEOANNOTATOR_BACKGROUND_PROCESSING)",
            extra={"component": "background_tasks"},
        )

    # Warm up torch/CUDA in the background so the first client request to
    # /api/v1/system/health (typically the viewer, right after startup)
    # doesn't pay the one-time import cost itself.
    import asyncio

    from .startup import warm_up_torch

    asyncio.get_running_loop().run_in_executor(None, warm_up_torch)

    # Same for the Ollama reachability that pipeline readiness reports (spec
    # 011), so the first pipeline listing doesn't wait on it.
    from .readiness import warm_up as warm_up_readiness

    asyncio.get_running_loop().run_in_executor(None, warm_up_readiness)

    # TODO: Initialize pipeline cache

    console().info(
        f"VideoAnnotator {videoannotator_version} is ready. Ctrl+C stops it."
    )

    yield

    # Shutdown
    logger.info(
        "VideoAnnotator API server shutting down...", extra={"event": "shutdown"}
    )
    console().info("Stopping...")

    if background_processing:
        from .background_tasks import stop_background_processing

        await stop_background_processing()
        logger.info(
            "Background job processing stopped",
            extra={"component": "background_tasks"},
        )
    console().info("Stopped.")

    # TODO: Cleanup pipeline resources


def _check_videos_and_results() -> None:
    """Say, at startup, what spec 022's settings mean for this server."""
    from ..config_env import INGEST_ROOTS, PUBLISHED_LOCALLY_ENV, published_locally
    from ..results_folder import display_path, results_root, results_root_overlaps
    from .v1.ingest import allowed_roots

    if published_locally():
        logger.warning(
            f"{PUBLISHED_LOCALLY_ENV} is set: every caller is treated as being on "
            "this machine and may read videos in place. That is only true if the "
            "port is published on 127.0.0.1. If you publish it more widely, unset "
            f"{PUBLISHED_LOCALLY_ENV}."
        )
    if INGEST_ROOTS.strip():
        inside = results_root_overlaps(allowed_roots())
        if inside is not None:
            logger.warning(
                f"The results folder {display_path(results_root())} is inside the "
                f"video folder {display_path(inside)}: results will be written "
                "among your videos. Set VIDEOANNOTATOR_RESULTS_DIR to a folder "
                "outside it to keep raw data and results apart."
            )
    logger.info(f"Results folder: {display_path(results_root())}")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    app = FastAPI(
        title="VideoAnnotator API",
        description="Production-ready REST API for video annotation processing",
        version=API_VERSION,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        redirect_slashes=True,  # Enable automatic trailing slash redirects (standard behavior)
    )

    # Add middleware in correct order (last added = first executed)

    # Error logging middleware (innermost)
    app.add_middleware(ErrorLoggingMiddleware)

    # Request logging middleware
    app.add_middleware(
        RequestLoggingMiddleware,
        exclude_paths={"/health", "/docs", "/redoc", "/openapi.json", "/favicon.ico"},
    )

    # CORS middleware (outermost) - permissive defaults for local development
    from ..config_env import CORS_ORIGINS

    # CORS_ORIGINS is already a string from config_env
    cors_origins = [origin.strip() for origin in CORS_ORIGINS.split(",")]

    # Handle wildcard CORS with credentials (common dev requirement)
    # If "*" is present, we use allow_origin_regex to match any http/https origin
    # This allows credentials to work, which strict allow_origins=["*"] does not permit
    allow_origin_regex = None
    if "*" in cors_origins:
        cors_origins = []
        allow_origin_regex = r"https?://.*"

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,  # Configured via CORS_ORIGINS env var
        allow_origin_regex=allow_origin_regex,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        # A dev viewer on another port reads the export summary (spec 025) and
        # the server's file name for downloads.
        expose_headers=["X-VideoAnnotator-Export-Summary", "Content-Disposition"],
    )

    # Include API routes
    app.include_router(api_router, prefix="/api/v1")

    # Register standard error handlers
    register_error_handlers(app)

    # Register v1.3.0 exception handlers (VideoAnnotatorException -> ErrorEnvelope)
    from .v1.handlers import register_v1_exception_handlers

    register_v1_exception_handlers(app)

    # Health check endpoint
    @app.get("/health")
    async def health_check():
        """Return basic health status information."""
        logger.debug("Health check requested")
        # Lightweight system metrics (avoid heavy psutil calls here)
        try:
            import psutil  # local import to keep import cost low

            mem = psutil.virtual_memory()
            memory_percent = mem.percent
        except Exception:
            memory_percent = None
        # Database quick status
        try:
            from .database import check_database_health

            db_ok, db_msg = check_database_health()
            db_status = {
                "status": "healthy" if db_ok else "unhealthy",
                "message": db_msg,
            }
        except Exception:
            db_status = {"status": "unknown", "message": "database check failed"}
        return {
            "status": "healthy",
            "api_version": API_VERSION,
            "videoannotator_version": videoannotator_version,
            "message": "VideoAnnotator API is running",
            "logging": "enhanced",
            "memory_percent": memory_percent,  # backward-compatible alias expected by some tests
            "database": db_status,
            **boot_identity(),
        }

    # One-click bridge for onboarding: stores an API token (from `setup-db` /
    # `generate-token`) into the browser's localStorage under the keys the
    # bundled viewer reads, then redirects to /viewer/. Avoids asking users to
    # manually copy the token into the viewer's Settings page.
    @app.get("/viewer-connect", response_class=HTMLResponse, include_in_schema=False)
    async def viewer_connect(token: str = "", url: str = ""):
        import json

        html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Connecting Video Annotation Viewer…</title></head>
<body style="font-family: system-ui, sans-serif; max-width: 32rem; margin: 4rem auto; text-align: center;">
<p>Connecting the viewer to your VideoAnnotator server…</p>
<p><a href="/viewer/">Click here</a> if you are not redirected automatically.</p>
<script>
  var token = {json.dumps(token)};
  var url = {json.dumps(url)};
  if (token) {{
    localStorage.setItem('videoannotator_api_token', token);
    sessionStorage.setItem('videoannotator_just_connected', '1');
  }}
  if (url) {{ localStorage.setItem('videoannotator_api_url', url); }}
  window.location.replace('/viewer/');
</script>
</body></html>"""
        return HTMLResponse(content=html)

    # The browser keeps the viewer's saved API key per origin, and every link
    # the server prints (viewer-connect included) uses 127.0.0.1, so a viewer
    # opened at `localhost` would start with no key. Send browsers to the one
    # origin the key is saved under.
    @app.middleware("http")
    async def viewer_on_loopback_ip(request: Request, call_next):
        path = request.url.path
        if (
            request.method in ("GET", "HEAD")
            and request.url.hostname == "localhost"
            and (path in ("/viewer", "/viewer-connect") or path.startswith("/viewer/"))
        ):
            netloc = "127.0.0.1" + (f":{request.url.port}" if request.url.port else "")
            return RedirectResponse(
                str(request.url.replace(netloc=netloc)), status_code=307
            )
        return await call_next(request)

    _mount_viewer(app)

    return app


class SPAStaticFiles(StaticFiles):
    """StaticFiles that falls back to index.html (status 200) for any GET/HEAD
    path that doesn't match a real file, instead of Starlette's built-in
    html=True behaviour of returning a plain 404 (or a 404.html's content,
    still with a 404 status). A client-side-routed SPA needs this: without
    it, direct navigation or a refresh on any route other than the mount
    root (e.g. /viewer/jobs) never reaches the app shell at all.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            response = await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if (
                exc.status_code != 404
                or scope["method"] not in ("GET", "HEAD")
                or _is_build_asset(path)
            ):
                raise
            response = await super().get_response("index.html", scope)
        if response.status_code == 404 and not _is_build_asset(path):
            response = await super().get_response("index.html", scope)
        if not _is_build_asset(path):
            # The app shell names the current build's hashed assets; a cached
            # copy after an upgrade asks for files that no longer exist.
            response.headers["Cache-Control"] = "no-cache"
        return response


def _is_build_asset(path: str) -> bool:
    """A hashed file from the viewer build. A missing one must stay a 404: a
    tab opened before an upgrade asks for the old build's files, and getting
    index.html back (as HTML, status 200) breaks the page with "Failed to fetch
    dynamically imported module" instead of letting it reload."""
    return path.replace("\\", "/").startswith("assets/")


def _mount_viewer(app: FastAPI) -> None:
    """Serve the bundled Video Annotation Viewer at /viewer, if enabled and present.

    The viewer's static build is vendored into videoannotator/viewer_static at release
    time (see docs/development/roadmap_v1.5.0.md). It calls the API via root-relative
    /api/v1/... paths, so mounting it same-origin needs no CORS or API-URL configuration.
    Absent in editable/dev installs unless the vendoring step has been run locally.
    """
    from ..config_env import ENABLE_VIEWER

    if not ENABLE_VIEWER:
        logger.info(
            "Video Annotation Viewer disabled (VIDEOANNOTATOR_ENABLE_VIEWER=false)"
        )
        return

    viewer_dir = Path(__file__).resolve().parent.parent / "viewer_static"
    if not (viewer_dir / "index.html").exists():
        logger.info(
            "Video Annotation Viewer assets not found at %s; /viewer not mounted",
            viewer_dir,
        )
        return

    app.mount("/viewer", SPAStaticFiles(directory=viewer_dir, html=True), name="viewer")
    logger.info(
        "Video Annotation Viewer mounted at /viewer", extra={"path": str(viewer_dir)}
    )


# Create app instance
app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app", host="0.0.0.0", port=18011, reload=True, log_level="info"
    )
