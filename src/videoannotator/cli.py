"""VideoAnnotator CLI - Unified command-line interface."""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer
import uvicorn

from .config_env import API_PORT, MAX_CONCURRENT_JOBS, WORKER_POLL_INTERVAL
from .validation.emotion_validator import validate_emotion_file
from .version import __version__, warn_if_unsupported_python

app = typer.Typer(
    name="videoannotator",
    help=f"VideoAnnotator v{__version__} - Production-ready video annotation toolkit\n\n"
    "Default: Starts API server when run without a command (uv run videoannotator)",
    add_completion=False,
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"VideoAnnotator v{__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def _default(
    ctx: typer.Context,
    dev: bool = typer.Option(
        False,
        "--dev",
        help="Enable development mode: allows all CORS origins (*), disables auth",
    ),
    version: bool = typer.Option(
        False,
        "--version",
        callback=_print_version,
        is_eager=True,
        help="Show the version and exit.",
    ),
):
    """Start the API server when no subcommand is provided.

    This makes `uv run videoannotator` behave like `uv run videoannotator server`
    with the recommended host and port.
    """
    warn_if_unsupported_python()

    # If a subcommand was invoked, do nothing here and let Typer handle it.
    if ctx.invoked_subcommand is not None:
        return

    # Launch server with recommended defaults
    # NOTE: calling server() directly will run uvicorn and block the process.
    server(host="0.0.0.0", port=18011, reload=False, workers=1, dev=dev, verbose=False)


@app.command()
def server(
    host: str = typer.Option("127.0.0.1", help="Host to bind the server to"),
    port: int = typer.Option(18011, help="Port to bind the server to"),
    reload: bool = typer.Option(False, help="Enable auto-reload for development"),
    workers: int = typer.Option(1, help="Number of worker processes"),
    dev: bool = typer.Option(
        False,
        "--dev",
        help="Enable development mode: allows all CORS origins (*), disables auth",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Show every log line in the terminal, including each request "
        "(otherwise they go only to the log files)",
    ),
):
    """Start the VideoAnnotator API server.

    By default, the server runs with secure settings (authentication required,
    restricted CORS origins). For local development with web clients, common
    development ports (3000, 5173, 8080, etc.) are already allowed.

    If you need to allow ALL origins (e.g., for testing with a remote client),
    use --dev mode or set CORS_ORIGINS="*" environment variable.
    """
    # Check if port is already in use before starting
    import socket

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
        sock.close()
    except OSError:
        typer.echo("")
        typer.echo(f"[ERROR] Port {port} is already in use", err=True)
        typer.echo("")
        typer.echo("To find the VideoAnnotator server process:", err=True)
        typer.echo("  ps aux | grep videoannotator | grep -v grep", err=True)
        typer.echo("")
        typer.echo("To stop ALL VideoAnnotator processes:", err=True)
        typer.echo("  pkill -f videoannotator", err=True)
        typer.echo("")
        typer.echo("To stop a specific process:", err=True)
        typer.echo("  kill <PID>  # Use PID from ps command above", err=True)
        typer.echo("")
        typer.echo(
            "Alternatively, start on a different port (18012-18020 are CORS-enabled):",
            err=True,
        )
        typer.echo("  uv run videoannotator server --port 18012", err=True)
        typer.echo("")
        raise typer.Exit(code=1)

    # The first-start API key message builds the viewer link from this.
    os.environ["API_PORT"] = str(port)
    if verbose:
        from .utils.logging_config import VERBOSE_ENV

        os.environ[VERBOSE_ENV] = "1"
    from .utils.logging_config import console_verbose

    # uvicorn's own lines (one per request, startup chatter) only with --verbose.
    uvicorn_level = "info" if console_verbose() else "warning"
    typer.echo(f"[START] Starting VideoAnnotator API server on http://{host}:{port}")
    typer.echo(f"[INFO] API documentation available at http://{host}:{port}/docs")
    from videoannotator.utils.logging_config import logs_dir

    typer.echo(f"[INFO] Logs: {logs_dir()}")
    from videoannotator.database_location import database_url

    db_url = database_url()
    # A server URL can carry a password; only a SQLite path is safe to print.
    db_shown = (
        db_url.removeprefix("sqlite:///")
        if db_url.startswith("sqlite")
        else "DATABASE_URL"
    )
    typer.echo(f"[INFO] Database: {db_shown}")
    from .storage.config import get_storage_root

    typer.echo(f"[INFO] Jobs: {get_storage_root()}")
    from .results_folder import display_path, results_root

    typer.echo(f"[INFO] Results: {display_path(results_root())}")

    from .config_env import ENABLE_VIEWER

    if ENABLE_VIEWER:
        # 127.0.0.1, not localhost: the viewer only works from that origin
        # (see the redirect in api/main.py).
        display_host = "127.0.0.1" if host in ("0.0.0.0", "localhost") else host
        typer.echo(
            f"[INFO] Video Annotation Viewer available at http://{display_host}:{port}/viewer"
        )

    # Configure development mode if requested
    if dev:
        os.environ["CORS_ORIGINS"] = "*"
        os.environ["AUTH_REQUIRED"] = "false"
        typer.echo("")
        typer.echo("[DEV MODE] Development mode enabled:")
        typer.echo("  - CORS: All origins allowed (*)")
        typer.echo("  - Authentication: Disabled")
        typer.echo("  - [WARNING] Do not use in production!")
        typer.echo("")

    try:
        if reload or workers > 1:
            # No self-restart here (spec 011): the reloader/worker supervisor
            # owns the processes, so /api/v1/system/restart reports
            # RESTART_UNSUPPORTED.
            uvicorn.run(
                "videoannotator.api.main:app",
                host=host,
                port=port,
                reload=reload,
                # Only the package: by default the reloader watches the whole
                # working directory, which in a checkout includes .venv,
                # viewer/node_modules and gigabytes of models (scanning that on a
                # slow mount left the server hung in disk I/O).
                reload_dirs=[str(Path(__file__).resolve().parent)] if reload else None,
                workers=workers
                if not reload
                else 1,  # Reload doesn't work with multiple workers
                log_level=uvicorn_level,
                access_log=console_verbose(),
            )
        else:
            from .api import restart

            uvicorn_server = uvicorn.Server(
                uvicorn.Config(
                    "videoannotator.api.main:app",
                    host=host,
                    port=port,
                    log_level=uvicorn_level,
                    access_log=console_verbose(),
                    # Bounded, so an open SSE stream or long poll can't stall
                    # a requested restart indefinitely.
                    timeout_graceful_shutdown=10,
                )
            )
            restart.enable_execv(uvicorn_server)
            uvicorn_server.run()
            if restart.restart_requested():
                typer.echo("[RESTART] Server stopped; starting it again...")
                restart.relaunch()
    except OSError as e:
        if e.errno == 98:  # Address already in use
            typer.echo("")
            typer.echo(f"[ERROR] Port {port} is already in use", err=True)
            typer.echo("")
            typer.echo("To find the process using this port:", err=True)
            typer.echo(f"  lsof -i :{port}", err=True)
            typer.echo("  OR", err=True)
            typer.echo(f"  ss -tlnp | grep :{port}", err=True)
            typer.echo("")
            typer.echo("To stop the process:", err=True)
            typer.echo(
                "  pkill -f 'uvicorn.*videoannotator'  # Stop any VideoAnnotator server",
                err=True,
            )
            typer.echo("  OR", err=True)
            typer.echo(
                "  kill <PID>  # Replace <PID> with the process ID from lsof/ss",
                err=True,
            )
            typer.echo("")
            typer.echo("Alternatively, start the server on a different port:", err=True)
            typer.echo("  uv run videoannotator server --port <PORT>", err=True)
            typer.echo("")
        else:
            typer.echo(f"[ERROR] Failed to start server: {e}", err=True)
        raise typer.Exit(code=1)
    except Exception as e:
        typer.echo(f"[ERROR] Failed to start server: {e}", err=True)
        raise typer.Exit(code=1)


@app.command()
def process(
    video: Path = typer.Argument(..., help="Path to video file to process"),
    pipelines: str = typer.Option(
        ...,
        help="Comma-separated pipelines to run (see 'videoannotator pipelines list')",
    ),
    output: Path | None = typer.Option(
        None, help="Also copy the result files to this folder"
    ),
    config: Path | None = typer.Option(
        None, help="Pipeline settings, YAML or JSON keyed by pipeline name"
    ),
):
    """Run pipelines on one video here and now, without a server.

    The job is recorded like a submitted one, so it appears in the viewer and
    in 'videoannotator job list'. Exits 1 if any pipeline failed.
    """
    import shutil

    import yaml

    from .batch.local_job import LocalJobError, result_files, run_local_job
    from .batch.types import JobStatus

    if not video.is_file():
        typer.echo(f"[ERROR] Video file not found: {video}", err=True)
        raise typer.Exit(code=1)

    config_data = None
    if config is not None:
        try:
            config_data = yaml.safe_load(config.read_text())  # JSON is YAML too
        except (OSError, yaml.YAMLError) as e:
            typer.echo(f"[ERROR] Cannot read config {config}: {e}", err=True)
            raise typer.Exit(code=1) from e

    selected = [p.strip() for p in pipelines.split(",") if p.strip()]
    typer.echo(f"[PROCESS] {video.name}: {', '.join(selected)}")
    try:
        job = run_local_job(video, selected, config_data)
    except LocalJobError as e:
        typer.echo(f"[ERROR] {e}", err=True)
        if e.hint:
            typer.echo(f"Hint: {e.hint}", err=True)
        raise typer.Exit(code=1) from e

    files = result_files(job)
    for name, result in job.pipeline_results.items():
        if result.status == JobStatus.COMPLETED:
            typer.echo(f"[OK] {name}")
            for f in files.get(name, []):
                typer.echo(f"     {f}")
        else:
            typer.echo(f"[FAILED] {name}: {result.error_message}", err=True)

    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        for f in (f for fs in files.values() for f in fs):
            shutil.copy2(f, output / f.name)
        typer.echo(f"[INFO] Result files copied to {output}")

    if job.output_dir is not None:
        from .results_folder import display_path

        typer.echo(f"[INFO] Results: {display_path(job.output_dir)}")
    typer.echo(f"[INFO] Job {job.job_id}: {job.status.value}")
    if job.status != JobStatus.COMPLETED or job.error_message:
        raise typer.Exit(code=1)


@app.command()
def worker(
    poll_interval: int = typer.Option(
        WORKER_POLL_INTERVAL,
        help="Seconds between database polls (default: env WORKER_POLL_INTERVAL or 5)",
    ),
    max_concurrent: int = typer.Option(
        MAX_CONCURRENT_JOBS,
        help="Maximum concurrent jobs (default: env MAX_CONCURRENT_JOBS or 2)",
    ),
):
    """Start the background job processing worker.

    Environment variables:
        MAX_CONCURRENT_JOBS: Maximum number of jobs to process simultaneously (default: 2)
        WORKER_POLL_INTERVAL: Seconds between database polls (default: 5)
        MAX_JOB_RETRIES: Maximum retry attempts for failed jobs (default: 3)
        RETRY_DELAY_BASE: Base delay for exponential backoff (default: 2.0)
    """
    import asyncio

    from videoannotator.utils.logging_config import setup_videoannotator_logging
    from videoannotator.worker import run_job_processor

    # Setup logging: capture Python warnings so torch/CUDA compatibility warnings
    # (which are often emitted via warnings.warn) are routed to our log files.
    setup_videoannotator_logging(capture_warnings=True)

    typer.echo("[START] Starting VideoAnnotator background job processor")
    typer.echo(
        f"[CONFIG] Poll interval: {poll_interval}s, Max concurrent: {max_concurrent}"
    )
    typer.echo("[INFO] Press Ctrl+C to stop gracefully")

    try:
        asyncio.run(
            run_job_processor(
                poll_interval=poll_interval, max_concurrent_jobs=max_concurrent
            )
        )
    except KeyboardInterrupt:
        typer.echo("\n[STOP] Worker stopped by user")
    except Exception as e:
        typer.echo(f"[ERROR] Worker failed: {e}", err=True)
        raise typer.Exit(code=1)


# Create a sub-app for job management
_SERVER_OPTION = typer.Option("http://127.0.0.1:18011", help="API server URL")
_KEY_OPTION = typer.Option(
    None,
    "--api-key",
    envvar="VIDEOANNOTATOR_API_KEY",
    help="API key (or set VIDEOANNOTATOR_API_KEY); not needed with auth off",
)

_AS_JSON = typer.Option(
    False, "--json", help="Print the server's answer as JSON, for scripts"
)


def _print_json(data: Any) -> None:
    import json

    typer.echo(json.dumps(data, indent=2, default=str))


def _auth_headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


job_app = typer.Typer(name="job", help="Manage remote processing jobs")
app.add_typer(job_app, name="job")


@job_app.command("submit")
def submit_job(
    video: Path = typer.Argument(..., help="Path to video file to process"),
    pipelines: str | None = typer.Option(
        None, help="Comma-separated list of pipelines to run"
    ),
    config: Path | None = typer.Option(None, help="Path to configuration file"),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    as_json: bool = _AS_JSON,
):
    """Submit a video processing job to the API server."""
    import json

    import requests

    if not as_json:
        typer.echo(f"[SUBMIT] Submitting job for video: {video}")

    if not video.exists():
        typer.echo(f"[ERROR] Video file not found: {video}", err=True)
        raise typer.Exit(code=1)

    try:
        # Prepare files and data
        with open(video, "rb") as video_file:
            files = {"video": (video.name, video_file, "video/mp4")}
            data = {}

            if pipelines:
                data["selected_pipelines"] = pipelines

            if config and config.exists():
                with open(config) as f:
                    if config.suffix.lower() in (".yaml", ".yml"):
                        import yaml

                        config_data = yaml.safe_load(f) or {}
                    else:
                        config_data = json.load(f)
                from .pipelines.vlm_annotation.vlm_pipeline import (
                    KEY_IN_CONFIG_MESSAGE,
                    _secret_keys,
                )

                # Spec 033 FR-017: a key never leaves this machine in a config.
                if _secret_keys(config_data):
                    typer.echo(KEY_IN_CONFIG_MESSAGE, err=True)
                    raise typer.Exit(code=1)
                data["config"] = json.dumps(config_data)

            # Submit job
            response = requests.post(
                f"{server}/api/v1/jobs/",
                files=files,
                data=data,
                headers=_auth_headers(api_key),
                timeout=30,
            )

        if response.status_code == 201 and as_json:
            _print_json(response.json())
        elif response.status_code == 201:
            job_data = response.json()
            typer.echo("[OK] Job submitted successfully!")
            typer.echo(f"Job ID: {job_data['id']}")
            typer.echo(f"Status: {job_data['status']}")
            typer.echo(
                f"[INFO] Track progress with: videoannotator job status {job_data['id']}"
            )
        elif response.status_code in (404, 422):
            # Pipeline-not-found / pipeline-unavailable
            # (contracts/unavailable-pipeline-error.md): show the actionable
            # message, not a raw JSON blob or traceback.
            try:
                body = response.json()
            except ValueError:
                body = {}
            message = body.get("detail") or body.get("error", {}).get(
                "message", response.text
            )
            typer.echo(f"Error: {message}", err=True)
            install_cmd = body.get("install_hint")
            if install_cmd:
                typer.echo(f"Install it with: {install_cmd}", err=True)
            else:
                hint = body.get("error", {}).get("hint")
                if hint:
                    typer.echo(f"Hint: {hint}", err=True)
            raise typer.Exit(code=1)
        else:
            typer.echo(f"[ERROR] Job submission failed: {response.status_code}")
            typer.echo(f"Response: {response.text}")
            raise typer.Exit(code=1)

    except typer.Exit:
        raise
    except requests.RequestException as e:
        typer.echo(f"[ERROR] Failed to connect to API server: {e}", err=True)
        typer.echo("[INFO] Make sure server is running: videoannotator server")
        raise typer.Exit(code=1)
    except Exception as e:
        typer.echo(f"[ERROR] Job submission failed: {e}", err=True)
        raise typer.Exit(code=1)
    finally:
        # Close file handles
        for file_tuple in files.values():
            if hasattr(file_tuple[1], "close"):
                file_tuple[1].close()


@job_app.command("download-annotations")
def download_annotations(
    job_id: str = typer.Argument(..., help="ID of the job to download annotations for"),
    output: Path = typer.Option(
        Path("."), "--output", "-o", help="Directory to save the annotations to"
    ),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
):
    """Download all annotations for a specific job."""
    import requests

    url = f"{server}/api/v1/jobs/{job_id}/artifacts"
    typer.echo(f"[INFO] Downloading annotations for job {job_id} from {url}...")

    try:
        with requests.get(url, stream=True, headers=_auth_headers(api_key)) as r:
            if r.status_code == 404:
                typer.echo(
                    f"[ERROR] Job {job_id} not found or has no artifacts.", err=True
                )
                raise typer.Exit(code=1)
            r.raise_for_status()

            # Determine filename from header or default
            filename = f"job_{job_id}_artifacts.zip"
            if "Content-Disposition" in r.headers:
                import re

                fname = re.findall("filename=(.+)", r.headers["Content-Disposition"])
                if fname:
                    filename = fname[0].strip('"')

            output_path = output / filename
            output.mkdir(parents=True, exist_ok=True)

            with open(output_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

        typer.echo(f"[SUCCESS] Annotations saved to {output_path}")

    except requests.RequestException as e:
        typer.echo(f"[ERROR] Failed to download annotations: {e}", err=True)
        raise typer.Exit(code=1)


@job_app.command("status")
def job_status(
    job_id: str = typer.Argument(..., help="Job ID to check status for"),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    as_json: bool = _AS_JSON,
):
    """Check the status of a processing job."""
    import requests

    if not as_json:
        typer.echo(f"[STATUS] Checking status for job: {job_id}")

    try:
        response = requests.get(
            f"{server}/api/v1/jobs/{job_id}", headers=_auth_headers(api_key), timeout=10
        )

        if response.status_code == 200 and as_json:
            _print_json(response.json())
        elif response.status_code == 200:
            job_data = response.json()
            typer.echo(f"[OK] Job Status: {job_data['status']}")
            typer.echo(f"Created: {job_data.get('created_at', 'Unknown')}")
            if job_data.get("completed_at"):
                typer.echo(f"Completed: {job_data['completed_at']}")
            if job_data.get("error_message"):
                typer.echo(f"Error: {job_data['error_message']}")
            if job_data.get("selected_pipelines"):
                typer.echo(f"Pipelines: {', '.join(job_data['selected_pipelines'])}")
        elif response.status_code == 404:
            typer.echo(f"[ERROR] Job {job_id} not found", err=True)
            raise typer.Exit(code=1)
        else:
            typer.echo(f"[ERROR] Failed to get job status: {response.status_code}")
            typer.echo(f"Response: {response.text}")
            raise typer.Exit(code=1)

    except requests.RequestException as e:
        typer.echo(f"[ERROR] Failed to connect to API server: {e}", err=True)
        raise typer.Exit(code=1)


@job_app.command("results")
def job_results(
    job_id: str = typer.Argument(..., help="Job ID to get results for"),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    download: str | None = typer.Option(
        None, help="Pipeline name to download results for"
    ),
    as_json: bool = _AS_JSON,
):
    """Get detailed results for a completed job."""
    import requests

    if not as_json:
        typer.echo(f"[RESULTS] Getting results for job: {job_id}")

    try:
        response = requests.get(
            f"{server}/api/v1/jobs/{job_id}/results",
            headers=_auth_headers(api_key),
            timeout=10,
        )

        if response.status_code == 200 and as_json:
            _print_json(response.json())
        elif response.status_code == 200:
            results = response.json()
            typer.echo(f"[OK] Job Status: {results['status']}")
            typer.echo(f"Output Directory: {results.get('output_dir', 'N/A')}")
            typer.echo("")
            typer.echo("Pipeline Results:")

            for pipeline_name, result in results["pipeline_results"].items():
                typer.echo(f"  {pipeline_name}:")
                typer.echo(f"    Status: {result['status']}")
                if result.get("processing_time"):
                    typer.echo(f"    Processing Time: {result['processing_time']:.2f}s")
                if result.get("annotation_count"):
                    typer.echo(f"    Annotations: {result['annotation_count']}")
                if result.get("output_file"):
                    typer.echo(f"    Output File: {result['output_file']}")
                if result.get("error_message"):
                    typer.echo(f"    Error: {result['error_message']}")
                provenance = result.get("provenance")
                if provenance:
                    version = provenance.get("videoannotator_version")
                    typer.echo(f"    Made by: VideoAnnotator {version}")
                    for model in provenance.get("models", []):
                        revision = model.get("revision") or "revision not recorded"
                        typer.echo(f"    Model: {model['name']} ({revision})")
                typer.echo("")
        elif response.status_code == 404:
            typer.echo(f"[ERROR] Job {job_id} not found", err=True)
            raise typer.Exit(code=1)
        else:
            typer.echo(f"[ERROR] Failed to get job results: {response.status_code}")
            raise typer.Exit(code=1)

    except requests.RequestException as e:
        typer.echo(f"[ERROR] Failed to connect to API server: {e}", err=True)
        raise typer.Exit(code=1)


@job_app.command("list")
def list_jobs(
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    status_filter: str | None = typer.Option(
        None, help="Filter by status (pending, running, completed, failed)"
    ),
    page: int = typer.Option(1, help="Page number"),
    per_page: int = typer.Option(10, help="Jobs per page"),
    as_json: bool = _AS_JSON,
):
    """List processing jobs."""
    import requests

    if not as_json:
        typer.echo("[LIST] Getting job list...")

    try:
        params: dict[str, int | str] = {"page": page, "per_page": per_page}
        if status_filter:
            params["status_filter"] = status_filter

        response = requests.get(
            f"{server}/api/v1/jobs/",
            params=params,
            headers=_auth_headers(api_key),
            timeout=10,
        )

        if response.status_code == 200 and as_json:
            _print_json(response.json())
        elif response.status_code == 200:
            data = response.json()
            jobs = data["jobs"]
            total: int = data["total"]

            typer.echo(f"[OK] Found {total} total jobs (showing page {page})")
            typer.echo("")

            if not jobs:
                typer.echo("No jobs found.")
                return

            for job in jobs:
                typer.echo(f"Job ID: {job['id']}")
                typer.echo(f"  Status: {job['status']}")
                typer.echo(f"  Created: {job.get('created_at', 'Unknown')}")
                if job.get("video_path"):
                    typer.echo(f"  Video: {Path(job['video_path']).name}")
                if job.get("selected_pipelines"):
                    typer.echo(f"  Pipelines: {', '.join(job['selected_pipelines'])}")
                typer.echo("")
        else:
            typer.echo(f"[ERROR] Failed to list jobs: {response.status_code}")
            raise typer.Exit(code=1)

    except requests.RequestException as e:
        typer.echo(f"[ERROR] Failed to connect to API server: {e}", err=True)
        raise typer.Exit(code=1)


@job_app.command("rerun")
def rerun_job(
    job_id: str = typer.Argument(
        ..., help="A finished job (completed, failed or cancelled)"
    ),
    pipelines: str | None = typer.Option(
        None, help="Comma-separated pipelines to run instead of the original's"
    ),
    config: Path | None = typer.Option(
        None, help="Settings (YAML or JSON) to use instead of the original's"
    ),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    as_json: bool = _AS_JSON,
):
    """Run a finished job again as a new job linked to it; the original is kept."""
    import yaml

    body: dict[str, Any] = {}
    if pipelines:
        body["selected_pipelines"] = [
            p.strip() for p in pipelines.split(",") if p.strip()
        ]
    if config is not None:
        try:
            body["config"] = yaml.safe_load(config.read_text())  # JSON is YAML too
        except (OSError, yaml.YAMLError) as e:
            typer.echo(f"[ERROR] Cannot read config {config}: {e}", err=True)
            raise typer.Exit(code=1) from e
    job = _api_request(
        "POST", f"{server}/api/v1/jobs/{job_id}/rerun", api_key, json=body
    )
    if as_json:
        _print_json(job)
        return
    typer.echo(f"[OK] Job {job['id']} runs {job_id} again ({job['status']})")
    typer.echo(f"[INFO] Track it with: videoannotator job status {job['id']}")


dataset_app = typer.Typer(
    name="dataset",
    help="Saved datasets: named lists of videos to run jobs on (shared on the server)",
)
app.add_typer(dataset_app, name="dataset")


def _api_request(method: str, url: str, api_key: str | None, **kwargs: Any) -> Any:
    """Call the datasets API; print the server's message and exit 1 on an error."""
    import requests

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        kwargs.setdefault("timeout", 30)
        resp = requests.request(method, url, headers=headers, **kwargs)
    except requests.RequestException as e:
        typer.echo(f"[ERROR] Cannot reach the server: {e}", err=True)
        raise typer.Exit(code=1) from e
    if resp.status_code == 401:
        typer.echo(
            "[ERROR] Authentication required: pass --api-key or set "
            "VIDEOANNOTATOR_API_KEY (create one with: videoannotator generate-token)",
            err=True,
        )
        raise typer.Exit(code=1)
    if not resp.ok:
        try:
            error = resp.json().get("error", {})
            message = error.get("message") or resp.text
        except ValueError:
            message = resp.text
        typer.echo(f"[ERROR] {message}", err=True)
        raise typer.Exit(code=1)
    return resp.json() if resp.content else None


@dataset_app.command("list")
def dataset_list(
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    as_json: bool = _AS_JSON,
):
    """List the server's saved datasets."""
    body = _api_request("GET", f"{server}/api/v1/datasets/", api_key)
    if as_json:
        _print_json(body)
        return
    if not body["datasets"]:
        typer.echo("No saved datasets.")
    for d in body["datasets"]:
        source = (
            f"server folder {d['server_folder']}"
            if d.get("server_folder")
            else "uploaded"
        )
        owner = d.get("owner_name") or d["owner_user_id"]
        typer.echo(
            f"{d['id']}  {d['name']}  ({len(d['video_manifest'])} videos, {source}, "
            f"saved by {owner})"
        )


@dataset_app.command("show")
def dataset_show(
    dataset_id: str, server: str = _SERVER_OPTION, api_key: str | None = _KEY_OPTION
):
    """Show a dataset and its videos."""
    d = _api_request("GET", f"{server}/api/v1/datasets/{dataset_id}", api_key)
    typer.echo(f"{d['name']}  ({d['id']})")
    if d.get("description"):
        typer.echo(d["description"])
    if d.get("server_folder"):
        recursive = (
            " (chosen videos)"
            if d.get("server_selection")
            else " (with subfolders)"
            if d.get("server_folder_recursive")
            else ""
        )
        typer.echo(f"Server folder: {d['server_folder']}{recursive}")
    for entry in d["video_manifest"]:
        typer.echo(
            f"  {entry.get('relative_path') or entry['filename']}  "
            f"{entry['size_bytes']} bytes"
        )


@dataset_app.command("export")
def dataset_export(
    dataset_id: str,
    output: Path | None = typer.Option(None, "-o", "--output", help="File to write"),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
):
    """Write a dataset's definition as JSON, to share or import elsewhere."""
    d = _api_request("GET", f"{server}/api/v1/datasets/{dataset_id}", api_key)
    for field in ("id", "owner_user_id", "owner_name"):
        d.pop(field, None)
    text = json.dumps(d, indent=2)
    if output is None:
        typer.echo(text)
    else:
        output.write_text(text + "\n", encoding="utf-8")
        typer.echo(f"[OK] Exported to {output}")


@dataset_app.command("import")
def dataset_import(
    file: Path, server: str = _SERVER_OPTION, api_key: str | None = _KEY_OPTION
):
    """Import an exported dataset, as yours. A name you already use is an error."""
    try:
        body = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        typer.echo(f"[ERROR] Cannot read {file}: {e}", err=True)
        raise typer.Exit(code=1) from e
    if not isinstance(body, dict) or "name" not in body:
        typer.echo(f"[ERROR] {file} is not an exported dataset", err=True)
        raise typer.Exit(code=1)
    d = _api_request("POST", f"{server}/api/v1/datasets/", api_key, json=body)
    typer.echo(f"[OK] Imported {d['name']} ({d['id']})")


@dataset_app.command("delete")
def dataset_delete(
    dataset_id: str,
    yes: bool = typer.Option(False, "--yes", help="Don't ask for confirmation"),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
):
    """Delete a dataset (yours, or any as an admin). Videos and past jobs stay."""
    if not yes and not typer.confirm(f"Delete dataset {dataset_id}?"):
        raise typer.Exit(code=1)
    _api_request("DELETE", f"{server}/api/v1/datasets/{dataset_id}", api_key)
    typer.echo(f"[OK] Deleted {dataset_id}")


prompts_app = typer.Typer(
    name="prompts", help="The prompt library: every VLM prompt that ran (spec 020)"
)
app.add_typer(prompts_app, name="prompts")
vlm_app = typer.Typer(name="vlm", help="Try VLM prompts without creating a job")
app.add_typer(vlm_app, name="vlm")


@prompts_app.command("list")
def prompts_list(
    search: str | None = typer.Option(
        None, "--search", "-s", help="Words in the text or name"
    ),
    model: str | None = typer.Option(None, help="Only prompts run with this model"),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    as_json: bool = _AS_JSON,
):
    """List prompts, starred first, then most recently used."""
    params = {k: v for k, v in {"q": search, "model": model}.items() if v}
    body = _api_request("GET", f"{server}/api/v1/prompts/", api_key, params=params)
    if as_json:
        _print_json(body)
        return
    if not body["prompts"]:
        typer.echo("No prompts yet: they are added when a VLM job or preview runs.")
    for p in body["prompts"]:
        star = "*" if p["starred"] else " "
        title = p["name"] or p["text"].strip().splitlines()[0][:60]
        typer.echo(
            f"{star} {p['sha256'][:12]}  {title}  ({p['use_count']} uses; "
            f"{', '.join(p['models'])})"
        )


@prompts_app.command("show")
def prompts_show(
    sha: str = typer.Argument(..., help="Hash, or its first characters"),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    as_json: bool = _AS_JSON,
):
    """Show a prompt's full text, models and jobs."""
    p = _api_request("GET", f"{server}/api/v1/prompts/{sha}", api_key)
    if as_json:
        _print_json(p)
        return
    typer.echo(f"{p['name'] or '(unnamed)'}  sha256 {p['sha256']}")
    typer.echo(f"Models: {', '.join(p['models'])}")
    typer.echo(f"Jobs: {', '.join(p['job_ids']) or 'none'}")
    typer.echo(f"First used {p['first_used_at']}, last used {p['last_used_at']}")
    typer.echo("")
    typer.echo(p["text"])


@prompts_app.command("diff")
def prompts_diff(
    a: str,
    b: str,
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
):
    """Show how two prompts differ, word by word."""
    import difflib

    first = _api_request("GET", f"{server}/api/v1/prompts/{a}", api_key)["text"]
    second = _api_request("GET", f"{server}/api/v1/prompts/{b}", api_key)["text"]
    if first.split() == second.split():
        typer.echo("Same words; they differ only in whitespace.")
        return
    for token in difflib.ndiff(first.split(), second.split()):
        if token.startswith(("- ", "+ ")):
            typer.echo(token)


@vlm_app.command("preview")
def vlm_preview(
    video: Path = typer.Argument(
        ..., help="A video the server can read (same machine)"
    ),
    at: float = typer.Option(..., "--at", help="Seconds into the video"),
    model: str = typer.Option(..., help="An Ollama model (videoannotator vlm models)"),
    prompt_file: Path | None = typer.Option(
        None, help="Prompt text; default: the pipeline's"
    ),
    burst: bool = typer.Option(False, help="Send a burst of frames around --at"),
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    as_json: bool = _AS_JSON,
):
    """Ask a model about one moment of a video. The prompt is kept in the library."""
    data: dict[str, Any] = {
        "video_path": str(video.resolve()),
        "timestamp_sec": at,
        "model": model,
        "sampling_mode": "frame_burst" if burst else "single_frame",
    }
    if prompt_file is not None:
        data["prompt"] = prompt_file.read_text(encoding="utf-8")
    result = _api_request(
        "POST", f"{server}/api/v1/vlm/preview", api_key, data=data, timeout=300
    )
    if as_json:
        _print_json(result)
        return
    typer.echo(f"Label: {result['label']}")
    typer.echo(f"Frames: {[f['frame_number'] for f in result.get('frames', [])]}")
    typer.echo(f"Time: {result['total_time']}s")
    typer.echo("")
    typer.echo(result["reasoning"])


@vlm_app.command("models")
def vlm_models(
    server: str = _SERVER_OPTION,
    api_key: str | None = _KEY_OPTION,
    as_json: bool = _AS_JSON,
):
    """List the models the server's Ollama has."""
    body = _api_request("GET", f"{server}/api/v1/vlm/models", api_key)
    if as_json:
        _print_json(body)
        return
    typer.echo(f"Ollama at {body['base_url']}:")
    for name in body["models"]:
        typer.echo(f"  {name}")


export_app = typer.Typer(
    name="export",
    help="Results out of VideoAnnotator: one table, ELAN files, a methods paragraph "
    "(spec 025). Works on any results folder, with or without a server.",
)
app.add_typer(export_app, name="export")

_FOLDER_ARGUMENT = typer.Argument(
    ...,
    help="A results folder: a video's, a run's, a folder of runs, or a downloaded "
    "results zip, extracted",
)
_JSON_OPTION = typer.Option(
    False, "--json", help="Print the export summary as JSON instead of text"
)
_EXPORT_SUFFIXES = (".csv", ".parquet", ".eaf", ".md", ".bib", ".zip")


def _export_results(folder: Path) -> Any:
    """The results under `folder`, or exit 1 saying why there are none."""
    from .exporters.results_set import from_folder

    try:
        results = from_folder(folder)
    except FileNotFoundError as e:
        typer.echo(f"[ERROR] {e}", err=True)
        raise typer.Exit(code=1) from e
    if results.is_empty():
        typer.echo(f"[ERROR] No VideoAnnotator results in {folder}", err=True)
        for m in results.missing:
            typer.echo(f"  {m.video}: {m.reason}", err=True)
        raise typer.Exit(code=1)
    return results


def _export_path(folder: Path, output: str | None, default_name: str) -> Path | None:
    """Where to write: `output`, stdout (`-`, as None), or `default_name` in `folder`."""
    if output == "-":
        return None
    if output is None:
        return folder / default_name
    path = Path(output).expanduser()
    if (
        path.exists()
        and not path.is_dir()
        and path.suffix.lower() not in _EXPORT_SUFFIXES
    ):
        typer.echo(
            f"[ERROR] {path} exists and isn't an export; choose another --output",
            err=True,
        )
        raise typer.Exit(code=1)
    return path


def _report(summary: Any, output: str, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps({**summary.to_dict(), "output": output}, indent=2))
        return
    pipelines = len(summary.pipelines)
    typer.echo(
        f"[OK] {summary.rows:,} rows, {summary.videos} video"
        f"{'' if summary.videos == 1 else 's'}, {pipelines} pipeline"
        f"{'' if pipelines == 1 else 's'} -> {output}",
        err=output == "stdout",
    )
    for line in summary.lines():
        typer.echo(f"  {line}", err=True)


def _write_failed(path: Path, error: OSError) -> typer.Exit:
    typer.echo(
        f"[ERROR] Cannot write {path}: {error.strerror or error}. "
        "Choose somewhere else with --output.",
        err=True,
    )
    return typer.Exit(code=1)


def _export_notes_for() -> Any:
    """Each video's researcher notes for an export (spec 028), from this
    machine's database; an export of a copied folder may have none, and says so."""
    from . import video_notes
    from .database_location import database_path, database_url
    from .exporters.table import NotesUnavailable, notes_path

    def unavailable(_video: Any) -> list[Any]:
        raise NotesUnavailable()

    if database_url().startswith("sqlite") and not database_path().is_file():
        return unavailable
    try:
        from sqlalchemy.exc import SQLAlchemyError

        from .database.database import SessionLocal

        db = SessionLocal()
    except Exception:
        return unavailable

    def notes_for(video: Any) -> list[Any]:
        try:
            return video_notes.for_media_path(db, notes_path(video))
        except SQLAlchemyError as e:
            raise NotesUnavailable() from e

    return notes_for


@export_app.command("table")
def export_table(
    folder: Path = _FOLDER_ARGUMENT,
    format: str = typer.Option("csv", "--format", help="csv or parquet"),
    output: str | None = typer.Option(
        None,
        "-o",
        "--output",
        help="File to write ('-' for stdout); default <folder>/<folder name>.<format>",
    ),
    as_json: bool = _JSON_OPTION,
):
    """One table of every pipeline's results: one row per event and measure."""
    import sys

    from .exporters.table import (
        ParquetNotInstalled,
        parquet_available,
        write_csv,
        write_parquet,
    )

    if format not in ("csv", "parquet"):
        typer.echo("[ERROR] --format must be csv or parquet", err=True)
        raise typer.Exit(code=2)
    if format == "parquet" and not parquet_available():
        typer.echo(f"[ERROR] {ParquetNotInstalled()}", err=True)
        raise typer.Exit(code=3)
    folder = folder.expanduser()
    results = _export_results(folder)
    path = _export_path(folder, output, f"{folder.resolve().name}.{format}")
    if path is None:
        if format == "parquet":
            typer.echo("[ERROR] Parquet can't be written to stdout", err=True)
            raise typer.Exit(code=2)
        summary = write_csv(results, sys.stdout, _export_notes_for())
        _report(summary, "stdout", as_json)
        return
    try:
        notes_for = _export_notes_for()
        if format == "parquet":
            summary = write_parquet(results, path, notes_for)
        else:
            with open(path, "w", encoding="utf-8", newline="") as out:
                summary = write_csv(results, out, notes_for)
    except OSError as e:
        raise _write_failed(path, e) from e
    _report(summary, str(path), as_json)


@export_app.command("elan")
def export_elan(
    folder: Path = _FOLDER_ARGUMENT,
    output: Path | None = typer.Option(
        None,
        "-o",
        "--output",
        help="Folder to write the .eaf files to; default: each beside its results",
    ),
    as_json: bool = _JSON_OPTION,
):
    """One ELAN (.eaf) file per video, one tier per pipeline track."""
    from .exporters.elan import beside_results, file_name, write_videos

    results = _export_results(folder.expanduser())

    def target(video: Any) -> Path:
        if output is None:
            return beside_results(video)
        base = output.expanduser()
        return (base / video.run if video.run else base) / file_name(video)

    try:
        summary = write_videos(results, target, _export_notes_for())
    except OSError as e:
        raise _write_failed(Path(e.filename or folder), e) from e
    if as_json:
        typer.echo(json.dumps({**summary.to_dict(), "output": str(output or folder)}))
        return
    where = output or "beside each video's results"
    typer.echo(
        f"[OK] {summary.videos} ELAN file{'' if summary.videos == 1 else 's'}, "
        f"{summary.rows:,} annotations -> {where}"
    )
    for line in summary.lines():
        typer.echo(f"  {line}", err=True)


@export_app.command("methods")
def export_methods(
    folder: Path = _FOLDER_ARGUMENT,
    output: str | None = typer.Option(
        None, "-o", "--output", help="Markdown file to write; default: print it"
    ),
    as_json: bool = _JSON_OPTION,
):
    """A methods paragraph with BibTeX: models, exact weights, settings, citations."""
    from .exporters.methods import describe

    described = describe(_export_results(folder.expanduser()))
    if as_json:
        typer.echo(json.dumps(described.to_dict(), indent=2))
        return
    path = _export_path(folder, output or "-", "methods.md")
    if path is None:
        typer.echo(described.to_markdown())
        return
    try:
        path.write_text(described.to_markdown(), encoding="utf-8")
    except OSError as e:
        raise _write_failed(path, e) from e
    typer.echo(f"[OK] Methods for {described.summary['videos']} video(s) -> {path}")


pipelines_app = typer.Typer(
    name="pipelines",
    help="Inspect and manage annotation pipelines",
    add_completion=False,
)
app.add_typer(pipelines_app, name="pipelines")


@pipelines_app.callback(invoke_without_command=True)
def _pipelines_default(
    ctx: typer.Context,
    server: str = typer.Option("http://localhost:18011", help="API server URL"),
    detailed: bool = typer.Option(False, help="Show extended pipeline information"),
    json: bool = typer.Option(False, "--json", help="Output JSON for scripting"),
    format: str | None = typer.Option(None, help="Alternate output format (markdown)"),
    all: bool = typer.Option(
        False,
        "--all",
        help=(
            "Include pipelines whose required extras aren't installed "
            "(shown with an install hint instead of being omitted)."
        ),
    ),
):
    """List available processing pipelines. Bare `videoannotator pipelines` runs
    `pipelines list`; see `pipelines install` to add a missing one."""
    if ctx.invoked_subcommand is not None:
        return
    list_pipelines(server=server, detailed=detailed, json=json, format=format, all=all)


def _list_label(p: dict[str, Any]) -> str:
    return f"{p['name']}  {p['title']}" if p.get("title") else p["name"]


@pipelines_app.command("list")
def list_pipelines(
    server: str = typer.Option("http://localhost:18011", help="API server URL"),
    detailed: bool = typer.Option(False, help="Show extended pipeline information"),
    json: bool = typer.Option(False, "--json", help="Output JSON for scripting"),
    format: str | None = typer.Option(None, help="Alternate output format (markdown)"),
    all: bool = typer.Option(
        False,
        "--all",
        help=(
            "Include pipelines whose required extras aren't installed "
            "(shown with an install hint instead of being omitted)."
        ),
    ),
):
    """List available processing pipelines retrieved from the registry."""
    import json as jsonlib

    import requests

    try:
        response = requests.get(
            f"{server}/api/v1/pipelines",
            params={"include_unavailable": "true"} if all else None,
            timeout=10,
        )
        if response.status_code != 200:
            typer.echo(f"[ERROR] Failed to get pipelines: {response.status_code}")
            raise typer.Exit(code=1)
        data = response.json()
        pipelines = data.get("pipelines", [])

        if json:
            typer.echo(jsonlib.dumps(pipelines, indent=2))
            return

        if format:
            fmt = format.lower()
            if fmt not in {"markdown", "md"}:
                typer.echo(f"[ERROR] Unsupported format: {format}")
                raise typer.Exit(code=1)
            # Build markdown table similar to generated spec (subset columns)
            cols = [
                ("Name", lambda p: p.get("name", "")),
                ("Title", lambda p: p.get("title") or "-"),
                ("Display Name", lambda p: p.get("display_name") or p.get("name")),
                ("Family", lambda p: p.get("pipeline_family") or "-"),
                ("Variant", lambda p: p.get("variant") or "-"),
                ("Tasks", lambda p: ",".join(p.get("tasks", [])) or "-"),
                ("Modalities", lambda p: ",".join(p.get("modalities", [])) or "-"),
                ("Capabilities", lambda p: ",".join(p.get("capabilities", [])) or "-"),
                ("Backends", lambda p: ",".join(p.get("backends", [])) or "-"),
                (
                    "Outputs",
                    lambda p: ";".join(
                        f"{o['format']}:{'/'.join(o['types'])}"
                        for o in p.get("outputs", [])
                    ),
                ),
            ]
            header = "| " + " | ".join(c for c, _ in cols) + " |"
            sep = "| " + " | ".join(["---"] * len(cols)) + " |"
            rows = []
            for p in sorted(pipelines, key=lambda x: x.get("name", "")):
                rows.append("| " + " | ".join(fn(p) for _, fn in cols) + " |")
            typer.echo(header)
            typer.echo(sep)
            for r in rows:
                typer.echo(r)
            typer.echo("")
            typer.echo(f"Total pipelines: {len(pipelines)}")
            return

        typer.echo(f"[OK] Pipelines: {len(pipelines)} found")
        for p in pipelines:
            if p.get("available") is False:
                typer.echo(f"- {_list_label(p)} [unavailable]")
                typer.echo(f"  Install with: {p.get('install_hint', '')}")
            else:
                typer.echo(f"- {_list_label(p)}")
            if detailed:
                typer.echo(f"  Display: {p.get('display_name', p['name'])}")
                if p.get("pipeline_family"):
                    typer.echo(
                        f"  Family: {p.get('pipeline_family')}  Variant: {p.get('variant', '-')}"
                    )
                if p.get("tasks"):
                    typer.echo(f"  Tasks: {', '.join(p.get('tasks'))}")
                if p.get("modalities"):
                    typer.echo(f"  Modalities: {', '.join(p.get('modalities'))}")
                if p.get("capabilities"):
                    typer.echo(f"  Capabilities: {', '.join(p.get('capabilities'))}")
                if p.get("backends"):
                    typer.echo(f"  Backends: {', '.join(p.get('backends'))}")
                if p.get("stability"):
                    typer.echo(f"  Stability: {p.get('stability')}")
                typer.echo(
                    f"  Outputs: {', '.join(f'{o["format"]}[{",".join(o["types"])}]' for o in p.get('outputs', []))}"
                )
                if p.get("config_schema"):
                    typer.echo(
                        f"  Config Keys: {', '.join(p.get('config_schema').keys())}"
                    )
                typer.echo("")
    except requests.RequestException as e:
        typer.echo(f"[ERROR] Failed to connect to API server: {e}", err=True)
        typer.echo(
            "[INFO] Ensure server is running: videoannotator server --port 18011"
        )
        raise typer.Exit(code=1)


def _describe_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None or value == "":
        return "-"
    text = " ".join(str(value).split())
    return text if len(text) <= 40 else text[:37] + "..."


def _describe_setting(key: str, field: Any) -> str:
    value = _describe_value(field.default)
    if field.unit and value != "-":
        value = f"{value} {field.unit}"
    bounds = [f"min {field.min:g}"] if field.min is not None else []
    bounds += [f"max {field.max:g}"] if field.max is not None else []
    if bounds:
        value = f"{value} ({', '.join(bounds)})"
    label = field.label or key.replace("_", " ").title()
    line = f"  {key:<22} {label:<26} {value}"
    if field.applies_when:
        conditions = " and ".join(
            f"{k} is {' or '.join(v)}" for k, v in field.applies_when.items()
        )
        line += f"   only when {conditions}"
    if field.reason:
        source = f" ({field.reason_source})" if field.reason_source else ""
        line += f"\n  {'':<22} Why this default: {field.reason}{source}"
    return line


@pipelines_app.command("describe")
def describe_pipeline(
    name: str = typer.Argument(..., help="Pipeline name, e.g. face_analysis"),
    json: bool = typer.Option(False, "--json", help="Output JSON for scripting"),
):
    """Say what a pipeline does, its settings, and where it comes from (no server needed)."""
    import json as jsonlib

    from .registry.pipeline_registry import (
        config_schema_dict,
        get_registry,
        guide_fields,
    )

    meta = get_registry().get(name)
    if meta is None:
        typer.echo(
            f"Unknown pipeline '{name}'. Run `videoannotator pipelines list`.",
            err=True,
        )
        raise typer.Exit(code=1)

    if json:
        payload = {
            "name": meta.name,
            "display_name": meta.display_name,
            "description": meta.description,
            **guide_fields(meta),
            "config_schema": config_schema_dict(meta),
        }
        typer.echo(jsonlib.dumps(payload, indent=2))
        return

    if meta.deprecated:
        instead = ", ".join(meta.deprecated.replacement) or "another pipeline"
        typer.echo(
            f"Deprecated: removed in {meta.deprecated.removal_version}; "
            f"use {instead} instead."
        )
        typer.echo("")
    typer.echo(f"{meta.guide_title}  ({meta.name})")
    typer.echo(meta.guide_summary)

    behavioural = {
        k: f for k, f in meta.config_schema.items() if f.group == "behavioural"
    }
    technical = {
        k: f for k, f in meta.config_schema.items() if f.group != "behavioural"
    }
    if behavioural:
        typer.echo("")
        typer.echo("What to measure")
        for key, field in behavioural.items():
            typer.echo(_describe_setting(key, field))
    if technical:
        typer.echo("")
        typer.echo(f"Technical ({len(technical)})")
        for key, field in technical.items():
            typer.echo(_describe_setting(key, field))

    typer.echo("")
    typer.echo("About")
    if meta.homepage:
        typer.echo(f"  Homepage   {meta.homepage}")
    if meta.quality_note:
        typer.echo(f"  Quality    {meta.quality_note}")
    if meta.benchmarks is None:
        if not meta.quality_note:
            typer.echo("  Benchmark  not stated")
    elif not meta.benchmarks:
        typer.echo("  Benchmark  No published benchmark")
    for b in meta.benchmarks or []:
        note = f" ({b.note})" if b.note else ""
        typer.echo(f"  Benchmark  {b.name}, {b.measure} {b.figure}{note}")
        typer.echo(f"             {b.source}")
    if meta.citations:
        typer.echo(f"  Cite       {', '.join(c.key for c in meta.citations)}")
        typer.echo("             (--json includes the BibTeX)")
    card = meta.model_card
    if card is not None:
        typer.echo("")
        typer.echo("Model card")
        typer.echo(f"  Model      {card.model}")
        typer.echo(f"  Trained on {card.trained_on}")
        typer.echo(f"  Licence    {card.licence}")
        for failure in card.known_failures:
            typer.echo(f"  Fails      {failure}")


def _require_api_key(api_key: str | None) -> str:
    if not api_key:
        typer.echo("[ERROR] An admin API key is required.", err=True)
        typer.echo(
            "[INFO] Create one with: videoannotator generate-token --admin",
            err=True,
        )
        typer.echo(
            "[INFO] Then pass it with --api-key or set VIDEOANNOTATOR_API_KEY",
            err=True,
        )
        raise typer.Exit(code=1)
    return api_key


def _auth_error(status_code: int) -> None:
    if status_code == 401:
        typer.echo("[ERROR] Authentication required or API key invalid.", err=True)
        typer.echo(
            "[INFO] Create one with: videoannotator generate-token --admin", err=True
        )
        raise typer.Exit(code=1)
    if status_code == 403:
        typer.echo("[ERROR] This API key is not an admin key.", err=True)
        typer.echo(
            "[INFO] Create an admin key with: videoannotator generate-token --admin",
            err=True,
        )
        raise typer.Exit(code=1)


@pipelines_app.command("install")
def install_pipeline(
    extra: str = typer.Argument(
        ...,
        help="Extras group to install, e.g. 'face', 'audio', 'llm', 'all' "
        "(run 'videoannotator pipelines --all' to see which pipelines need which group)",
    ),
    server: str = typer.Option("http://localhost:18011", help="API server URL"),
    api_key: str | None = typer.Option(
        None,
        "--api-key",
        envvar="VIDEOANNOTATOR_API_KEY",
        help="Admin API key (or set VIDEOANNOTATOR_API_KEY)",
    ),
    wait: bool = typer.Option(
        True, help="Poll until the install finishes instead of returning immediately"
    ),
    poll_interval: float = typer.Option(
        2.0, help="Seconds between status polls when --wait"
    ),
):
    """Trigger an admin-only, in-app install of a pipeline extras group
    (specs/005-pipeline-extras-install).

    Runs `pip install videoannotator[<extra>]` on the server as a tracked background
    job -- the same self-service install a future viewer UI will trigger, usable from
    the terminal in the meantime. A completed install needs a server restart before
    the new pipeline(s) show up.
    """
    import time

    import requests

    key = _require_api_key(api_key)
    headers = {"Authorization": f"Bearer {key}"}

    try:
        resp = requests.post(
            f"{server}/api/v1/pipelines/extras/{extra}/install",
            headers=headers,
            timeout=30,
        )
    except requests.RequestException as e:
        typer.echo(f"[ERROR] Failed to connect to API server: {e}", err=True)
        typer.echo(
            "[INFO] Ensure server is running: videoannotator server --port 18011"
        )
        raise typer.Exit(code=1) from e

    _auth_error(resp.status_code)
    if resp.status_code == 422:
        body = resp.json()
        typer.echo(
            f"[ERROR] {body.get('error', {}).get('message', resp.text)}", err=True
        )
        hint = body.get("error", {}).get("hint")
        if hint:
            typer.echo(f"[INFO] {hint}", err=True)
        raise typer.Exit(code=1)
    if resp.status_code != 202:
        typer.echo(
            f"[ERROR] Failed to start install: {resp.status_code} {resp.text}",
            err=True,
        )
        raise typer.Exit(code=1)

    job = resp.json()
    job_id = job["job_id"]
    status = job["status"]
    typer.echo(f"[OK] Install job {job_id} for '{extra}': {status}")

    if status == "completed":
        typer.echo(f"[OK] '{extra}' was already installed; nothing to do.")
        return

    if not wait:
        typer.echo(
            f"[INFO] Check progress with: videoannotator pipelines install-status {job_id}"
        )
        return

    typer.echo(
        "[INFO] Waiting for install to finish (this can take several minutes)..."
    )
    while status in ("pending", "running"):
        time.sleep(poll_interval)
        try:
            poll_resp = requests.get(
                f"{server}/api/v1/pipelines/extras/install-jobs/{job_id}",
                headers=headers,
                timeout=10,
            )
        except requests.RequestException as e:
            typer.echo(f"[ERROR] Lost connection to API server: {e}", err=True)
            raise typer.Exit(code=1) from e
        if poll_resp.status_code != 200:
            typer.echo(
                f"[ERROR] Failed to check install status: {poll_resp.status_code}",
                err=True,
            )
            raise typer.Exit(code=1)
        job = poll_resp.json()
        status = job["status"]

    if status == "failed":
        typer.echo(f"[ERROR] Install of '{extra}' failed.", err=True)
        if job.get("command_output"):
            typer.echo(job["command_output"], err=True)
        raise typer.Exit(code=1)

    typer.echo(f"[OK] Install of '{extra}' completed.")
    if job.get("restart_required"):
        typer.echo(
            "[INFO] Restart the server for the new pipeline(s) to become available: "
            "videoannotator server"
        )


@pipelines_app.command("install-status")
def install_status(
    job_id: str = typer.Argument(
        ..., help="Install job id returned by 'pipelines install'"
    ),
    server: str = typer.Option("http://localhost:18011", help="API server URL"),
    api_key: str | None = typer.Option(
        None,
        "--api-key",
        envvar="VIDEOANNOTATOR_API_KEY",
        help="Admin API key (or set VIDEOANNOTATOR_API_KEY)",
    ),
    as_json: bool = _AS_JSON,
):
    """Check the status of an extras-group install job started by 'pipelines install'."""
    import requests

    key = _require_api_key(api_key)

    try:
        resp = requests.get(
            f"{server}/api/v1/pipelines/extras/install-jobs/{job_id}",
            headers={"Authorization": f"Bearer {key}"},
            timeout=10,
        )
    except requests.RequestException as e:
        typer.echo(f"[ERROR] Failed to connect to API server: {e}", err=True)
        raise typer.Exit(code=1) from e

    if resp.status_code == 404:
        typer.echo(f"[ERROR] Install job '{job_id}' not found", err=True)
        raise typer.Exit(code=1)
    _auth_error(resp.status_code)
    if resp.status_code != 200:
        typer.echo(f"[ERROR] {resp.status_code} {resp.text}", err=True)
        raise typer.Exit(code=1)

    job = resp.json()
    if as_json:
        _print_json(job)
        return
    typer.echo(f"[OK] {job['extra_name']}: {job['status']}")
    if job.get("command_output"):
        typer.echo(job["command_output"])
    if job.get("restart_required"):
        typer.echo(
            "[INFO] Restart the server for the new pipeline(s) to become available."
        )


@app.command()
def config(
    validate: Path | None = typer.Option(
        None, help="Path to configuration file to validate"
    ),
    server: str = typer.Option("http://localhost:8000", help="API server URL"),
    show_default: bool = typer.Option(False, help="Show default configuration"),
):
    """Validate and manage configuration."""
    import json

    import requests
    import yaml

    if show_default:
        typer.echo("[CONFIG] Getting default configuration...")
        try:
            response = requests.get(f"{server}/api/v1/system/config", timeout=10)
            if response.status_code == 200:
                config_data = response.json()
                typer.echo("[OK] Default configuration:")
                typer.echo(json.dumps(config_data, indent=2))
            else:
                typer.echo(
                    f"[ERROR] Failed to get default config: {response.status_code}"
                )
        except requests.RequestException as e:
            typer.echo(f"[ERROR] Failed to connect to API server: {e}", err=True)
        return

    if validate:
        typer.echo(f"[VALIDATE] Validating configuration file: {validate}")

        if not validate.exists():
            typer.echo(f"[ERROR] Configuration file not found: {validate}", err=True)
            raise typer.Exit(code=1)

        try:
            # Load and parse the configuration file
            with open(validate) as f:
                if validate.suffix.lower() in [".yaml", ".yml"]:
                    config_data = yaml.safe_load(f)
                else:
                    config_data = json.load(f)

            typer.echo("[OK] Configuration file is valid JSON/YAML")

            # TODO: Add schema validation against pipeline requirements
            typer.echo("[INFO] Schema validation not yet implemented")
            typer.echo("[INFO] Basic syntax validation passed")

        except (json.JSONDecodeError, yaml.YAMLError) as e:
            typer.echo(f"[ERROR] Invalid configuration file: {e}", err=True)
            raise typer.Exit(code=1)
        except Exception as e:
            typer.echo(f"[ERROR] Failed to validate config: {e}", err=True)
            raise typer.Exit(code=1)
    else:
        typer.echo("[CONFIG] Configuration management")
        typer.echo("")
        typer.echo("Usage:")
        typer.echo("  videoannotator config --validate path/to/config.yaml")
        typer.echo("  videoannotator config --show-default")
        typer.echo("")
        typer.echo("Configuration files can be in JSON or YAML format.")


@app.command()
def info():
    """Show VideoAnnotator system information including database status."""
    from videoannotator.api.database import check_database_health, get_database_info
    from videoannotator.version import __version__

    typer.echo(f"VideoAnnotator v{__version__}")
    typer.echo(f"API Version: {__version__}")
    typer.echo("")

    # Database information
    try:
        is_healthy, health_message = check_database_health()
        db_info = get_database_info()

        if is_healthy:
            typer.echo("[OK] Database Status: Healthy")
        else:
            typer.echo(f"[ERROR] Database Status: {health_message}")

        typer.echo(f"Backend: {db_info['backend_type']}")

        if db_info["backend_type"] == "sqlite":
            conn_info = db_info["connection_info"]
            typer.echo(f"Database file: {conn_info['database_path']}")
            typer.echo(f"Database size: {conn_info['database_size_mb']} MB")

        # Job statistics
        stats = db_info["statistics"]
        typer.echo("")
        typer.echo("Job Statistics:")
        typer.echo(f"  Total jobs: {stats['total_jobs']}")
        typer.echo(f"  Pending: {stats['pending_jobs']}")
        typer.echo(f"  Running: {stats['running_jobs']}")
        typer.echo(f"  Completed: {stats['completed_jobs']}")
        typer.echo(f"  Failed: {stats['failed_jobs']}")
        typer.echo(f"  Total annotations: {stats['total_annotations']}")

    except Exception as e:
        typer.echo(f"[ERROR] Failed to get database info: {e}")


@app.command()
def backup(
    output_path: Path = typer.Argument(..., help="Path where to save backup file"),
):
    """Backup database to specified location (SQLite only)."""
    from videoannotator.api.database import backup_database, get_current_database_path

    try:
        current_path = get_current_database_path()

        if backup_database(output_path):
            typer.echo("[OK] Database backed up successfully")
            typer.echo(f"Source: {current_path}")
            typer.echo(f"Backup: {output_path}")
        else:
            typer.echo("[ERROR] Backup failed - see logs for details")

    except ValueError as e:
        typer.echo(f"[ERROR] {e}")
    except Exception as e:
        typer.echo(f"[ERROR] Backup failed: {e}")


settings_app = typer.Typer(help="Server settings kept on this machine.")
app.add_typer(settings_app, name="settings")

model_servers_app = typer.Typer(
    help="Model servers Ask AI and VLM runs can use (Ollama, OpenAI-compatible)."
)
app.add_typer(model_servers_app, name="model-servers")

# `model-servers check` exit codes, one per outcome (spec 033 contracts/api.md).
CHECK_EXIT_CODES = {
    "models": 0,
    "unreachable": 2,
    "wrong_kind": 3,
    "no_models": 4,
    "key_refused": 5,
}


def _model_servers_session():
    from .database.database import SessionLocal, create_tables

    create_tables()
    return SessionLocal()


def _model_server_failed(error: Exception) -> None:
    typer.echo(str(error), err=True)
    hint = getattr(error, "hint", None)
    if hint:
        typer.echo(hint, err=True)
    raise typer.Exit(code=1)


@model_servers_app.command("list")
def model_servers_list(
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
):
    """The servers this server knows, the default Ollama one first. Never a key."""
    import json as json_module

    from . import endpoint_policy, model_servers

    with _model_servers_session() as db:
        servers = []
        for server in model_servers.list_servers(db):
            state = endpoint_policy.endpoint_state(db, server["base_url"])
            source = model_servers.key_source(server)
            servers.append(
                {
                    **{k: server[k] for k in ("id", "name", "kind", "base_url")},
                    "has_key": source is not None,
                    "key_source": source,
                    "api_key_env": server["api_key_env"],
                    "endpoint_class": state["class"],
                    "sendable": state["sendable"],
                }
            )
        allowed, fixed = endpoint_policy.remote_allowed(db)
    if as_json:
        typer.echo(
            json_module.dumps(
                {
                    "servers": servers,
                    "remote": {"allowed": allowed, "fixed_by_environment": fixed},
                },
                indent=2,
            )
        )
        return
    for server in servers:
        key = (
            f"key from ${server['api_key_env']}"
            if server["key_source"] == "env"
            else "key set"
            if server["has_key"]
            else "no key"
        )
        typer.echo(
            f"{server['name']}  {server['kind']}  {server['base_url']}  "
            f"{server['endpoint_class']}  {key}"
        )
    typer.echo(f"Remote model servers: {'on' if allowed else 'off'}.")


@model_servers_app.command("add")
def model_servers_add(
    name: str = typer.Argument(..., help="What to call it, e.g. lab-gpu"),
    url: str = typer.Argument(..., help="Its address, e.g. http://10.0.4.12:8000/v1"),
    kind: str = typer.Option(
        "openai_compatible", "--kind", help="ollama or openai_compatible"
    ),
    key_env: str | None = typer.Option(
        None, "--key-env", help="An environment variable holding its key"
    ),
    no_key: bool = typer.Option(False, "--no-key", help="It needs no key."),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
):
    """Add a model server. A key is never a flag: name an environment variable
    with --key-env, or type it at the hidden prompt when run in a terminal."""
    import sys

    from . import model_servers

    key = None
    if not key_env and not no_key and sys.stdin.isatty():
        key = (
            typer.prompt(
                "Key (press Enter for none; it isn't shown)",
                default="",
                hide_input=True,
                show_default=False,
            ).strip()
            or None
        )
    with _model_servers_session() as db:
        try:
            server = model_servers.add(
                db, name, kind, url, api_key=key, api_key_env=key_env
            )
        except model_servers.ModelServerError as e:
            _model_server_failed(e)
    if as_json:
        _print_json(server)
        return
    typer.echo(f"Added {server['name']} ({server['kind']}) at {server['base_url']}.")


@model_servers_app.command("check")
def model_servers_check(
    url: str = typer.Argument(..., help="The server's address"),
    kind: str = typer.Option(
        "openai_compatible", "--kind", help="ollama or openai_compatible"
    ),
    model: str | None = typer.Option(
        None, "--model", help="Also ask whether this model takes video"
    ),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
):
    """Reachable? The right kind? Any models? Does it take the key?

    Exit codes: 0 reachable with models, 2 unreachable, 3 wrong kind, 4 no
    models, 5 key refused.
    """
    import json as json_module

    from . import endpoint_policy, model_servers
    from .pipelines.vlm_annotation.clients import check_server

    with _model_servers_session() as db:
        try:
            base_url = model_servers.check_base_url(url)
        except model_servers.ModelServerError as e:
            _model_server_failed(e)
        key = model_servers.key_for(db, base_url)
        state = endpoint_policy.endpoint_state(db, base_url)
        result = check_server(kind, base_url, key, model if state["sendable"] else None)
        if result["video"] is not None and model:
            model_servers.record_capabilities(
                db, base_url, video=(model, result["video"])
            )
    result["endpoint"] = {
        k: state[k] for k in ("host", "class", "confirmed", "sendable")
    }
    if as_json:
        typer.echo(json_module.dumps(result, indent=2))
    else:
        typer.echo(result["message"])
        if result["hint"]:
            typer.echo(result["hint"])
        for listed in result["models"]:
            typer.echo(f"  {listed}")
        if result["video"] is not None:
            typer.echo(
                f"{model} {'takes' if result['video'] else 'does not take'} video."
            )
    raise typer.Exit(code=CHECK_EXIT_CODES[result["outcome"]])


@model_servers_app.command("remove")
def model_servers_remove(
    name: str = typer.Argument(..., help="The server's name (or id)"),
):
    """Remove a model server and its stored key. Results that used it stay."""
    from . import model_servers

    with _model_servers_session() as db:
        matches = [
            s
            for s in model_servers.list_servers(db)
            if name in (s["name"], s["id"]) and s["removable"]
        ]
        if len(matches) != 1:
            typer.echo(
                f"No model server called {name!r}."
                if not matches
                else f"More than one server is called {name!r}: remove it by id.",
                err=True,
            )
            raise typer.Exit(code=1)
        model_servers.remove(db, matches[0]["id"])
    typer.echo(f"Removed {matches[0]['name']}.")


@settings_app.command("huggingface-token")
def settings_huggingface_token(
    remove: bool = typer.Option(False, "--remove", help="Delete the saved token."),
    status: bool = typer.Option(False, "--status", help="Show whether one is set."),
):
    """Save a Hugging Face token where the server reads it (no restart needed).

    Asks for the token without showing it; with no terminal (scripts, agents)
    it reads one line from standard input, so it never goes on the command line.
    """
    import sys

    from .api.readiness import check_huggingface_token
    from .config_env import huggingface_token, huggingface_token_source
    from .secrets_store import (
        clean_huggingface_token,
        huggingface_token_path,
        mask_huggingface_token,
        remove_saved_huggingface_token,
        save_huggingface_token,
        token_shape_problem,
    )

    if remove:
        removed = remove_saved_huggingface_token()
        typer.echo(
            "Removed the saved token." if removed else "No saved token to remove."
        )
        source, variable = huggingface_token_source()
        if source == "environment":
            typer.echo(f"{variable} in the environment still sets one.")
        return

    if status:
        source, variable = huggingface_token_source()
        token = huggingface_token()
        if not token:
            typer.echo("Not set.")
            return
        check, account = check_huggingface_token(token)
        where = (
            f"from {variable} in the environment"
            if source == "environment"
            else f"saved in {huggingface_token_path()}"
        )
        verdict = {
            "ok": f"works (account: {account})" if account else "works",
            "invalid": "rejected by Hugging Face",
            "unknown": "couldn't check it with Hugging Face",
        }[check]
        typer.echo(f"Set, {where}; {verdict}.")
        return

    if sys.stdin.isatty():
        typer.echo("Create a Read token at https://huggingface.co/settings/tokens")
        typer.echo("Paste it and press Enter (it isn't shown as you type).")
        token = typer.prompt("Hugging Face token", hide_input=True)
    else:
        token = sys.stdin.readline()
    token = clean_huggingface_token(token)
    problem = token_shape_problem(token)
    if problem:
        typer.echo(
            f"That isn't a Hugging Face token ({problem}). Nothing saved.", err=True
        )
        raise typer.Exit(code=1)
    typer.echo(f"Got {mask_huggingface_token(token)} ({len(token)} characters).")
    check, account = check_huggingface_token(token)
    if check == "invalid":
        typer.echo(
            "Hugging Face rejects this token (expired, revoked or mis-pasted). "
            "Nothing saved.",
            err=True,
        )
        raise typer.Exit(code=1)
    path = save_huggingface_token(token)
    if check == "ok":
        who = f" (account: {account})" if account else ""
        typer.echo(f"Saved to {path}; Hugging Face accepts it{who}.")
    else:
        typer.echo(f"Saved to {path}; couldn't reach Hugging Face to check it yet.")
    source, variable = huggingface_token_source()
    if source == "environment":
        typer.echo(
            f"Note: {variable} in the environment is used instead while it's set."
        )


@app.command()
def version():
    """Show version information."""
    from videoannotator.version import __version__

    typer.echo(f"VideoAnnotator v{__version__}")
    typer.echo(f"API Version: {__version__}")
    typer.echo("https://github.com/InfantLab/VideoAnnotator")


# ============================================================================
# Diagnostic Commands (v1.3.0 - Phase 11 T070-T074)
# ============================================================================


@app.command()
def diagnose(
    component: str = typer.Argument(
        "all",
        help="Component to diagnose: system, gpu, storage, database, models, ollama, or all",
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Output results as JSON for scripting"
    ),
):
    """Run system diagnostics for VideoAnnotator components.

    Exit codes:
    - 0: All checks passed
    - 1: Critical errors found
    - 2: Warnings found (non-critical issues)
    """
    import json

    from videoannotator.diagnostics import (
        diagnose_database,
        diagnose_gpu,
        diagnose_models,
        diagnose_ollama,
        diagnose_storage,
        diagnose_system,
    )

    # Map component names to diagnostic functions
    components_map: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
        "system": ("System", diagnose_system),
        "gpu": ("GPU", diagnose_gpu),
        "storage": ("Storage", diagnose_storage),
        "database": ("Database", diagnose_database),
        "models": ("Models", diagnose_models),
        "ollama": ("Ollama", diagnose_ollama),
    }

    # Determine which components to check
    if component.lower() == "all":
        components_to_check = list(components_map.items())
    elif component.lower() in components_map:
        component_item = components_map[component.lower()]
        components_to_check = [(component.lower(), component_item)]
    else:
        typer.echo(
            f"[ERROR] Unknown component: {component}",
            err=True,
        )
        typer.echo(
            f"Valid components: {', '.join(components_map.keys())}, all",
            err=True,
        )
        raise typer.Exit(1)

    # Run diagnostics
    all_results = {}
    overall_status = "ok"
    has_errors = False
    has_warnings = False

    for comp_name, (_display_name, diag_func) in components_to_check:
        result = diag_func()
        all_results[comp_name] = result

        if result["status"] == "error":
            has_errors = True
            overall_status = "error"
        elif result["status"] == "warning" and overall_status == "ok":
            has_warnings = True
            overall_status = "warning"

    # Output results
    if json_output:
        # JSON output for scripting
        output = {
            "overall_status": overall_status,
            "components": all_results,
        }
        typer.echo(json.dumps(output, indent=2))
    else:
        # Human-readable output (ASCII-safe)
        typer.echo("\n=== VideoAnnotator Diagnostics ===\n")

        for comp_name, (display_name, _) in components_to_check:
            result = all_results[comp_name]
            # status = result["status"].upper()

            # Status indicator (ASCII-safe, no emoji)
            if result["status"] == "ok":
                indicator = "[OK]"
            elif result["status"] == "warning":
                indicator = "[WARNING]"
            else:
                indicator = "[ERROR]"

            typer.echo(f"{display_name}: {indicator}")

            # Show errors
            if result["errors"]:
                for error in result["errors"]:
                    typer.echo(f"  [ERROR] {error}")

            # Show warnings
            if result["warnings"]:
                for warning in result["warnings"]:
                    typer.echo(f"  [WARN] {warning}")

            # Show key information
            if comp_name == "system" and result["status"] != "error":
                python_ver = result.get("python", {}).get("version", "unknown")
                ffmpeg_ver = result.get("ffmpeg", {}).get("version", "not installed")
                typer.echo(f"  Python: {python_ver}")
                typer.echo(f"  FFmpeg: {ffmpeg_ver}")

            elif comp_name == "gpu" and result["status"] != "error":
                cuda_avail = result.get("cuda_available", False)
                device_count = result.get("device_count", 0)
                if cuda_avail:
                    typer.echo(f"  CUDA: Available ({device_count} device(s))")
                else:
                    typer.echo("  CUDA: Not available")

            elif comp_name == "storage" and result["status"] != "error":
                disk = result.get("disk_usage", {})
                free_gb = disk.get("free_gb", 0)
                percent = disk.get("percent_used", 0)
                typer.echo(f"  Disk: {free_gb:.1f} GB free ({percent:.1f}% used)")

            elif comp_name == "models" and result["status"] != "error":
                typer.echo(f"  Directory: {result['models_dir']}")
                typer.echo(f"  Size: {result['total_bytes'] / 1e9:.2f} GB")
                for source, size in result["sources"].items():
                    if size:
                        typer.echo(f"    {source}: {size / 1e9:.2f} GB")

            elif comp_name == "database" and result["status"] != "error":
                connected = result.get("connected", False)
                job_count = result.get("job_count")
                if connected:
                    jobs_str = f", {job_count} jobs" if job_count is not None else ""
                    typer.echo(f"  Status: Connected{jobs_str}")

            typer.echo("")  # Blank line between components

        # Overall summary
        if overall_status == "ok":
            typer.echo("[OK] All diagnostics passed")
        elif overall_status == "warning":
            typer.echo("[WARNING] Some checks have warnings")
        else:
            typer.echo("[ERROR] Critical issues detected")

    # Set exit code based on status
    if has_errors:
        raise typer.Exit(1)
    elif has_warnings:
        raise typer.Exit(2)
    else:
        raise typer.Exit(0)


@app.command()
def storage_cleanup(
    retention_days: int | None = typer.Option(
        None,
        "--retention-days",
        help="Days to retain jobs (overrides STORAGE_RETENTION_DAYS env var)",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Actually delete files (default is dry-run preview)",
    ),
    json_output: bool = typer.Option(False, "--json", help="Output results as JSON"),
):
    """Clean up old job storage based on retention policy.

    By default, this command runs in DRY-RUN mode (safe preview).
    Use --force to actually delete files.

    Cleanup is disabled by default. Enable by setting STORAGE_RETENTION_DAYS
    environment variable or using --retention-days option.

    Exit codes:
    - 0: Success (jobs deleted or would be deleted)
    - 1: Errors occurred during cleanup
    - 2: Cleanup is disabled (no retention policy set)
    """
    import json

    from videoannotator.storage.cleanup import cleanup_old_jobs, is_cleanup_enabled

    # Check if cleanup is enabled
    if retention_days is None and not is_cleanup_enabled():
        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "enabled": False,
                        "error": "Cleanup disabled (STORAGE_RETENTION_DAYS not set)",
                    }
                )
            )
        else:
            typer.echo("[WARNING] Cleanup is disabled")
            typer.echo(
                "Set STORAGE_RETENTION_DAYS environment variable or use --retention-days"
            )
        raise typer.Exit(2)

    # Run cleanup
    dry_run = not force

    if not json_output:
        mode = "DRY-RUN" if dry_run else "FORCE"
        days = retention_days or "from env"
        typer.echo(f"[START] Storage cleanup ({mode}, retention={days} days)")

    try:
        result = cleanup_old_jobs(retention_days=retention_days, dry_run=dry_run)

        if json_output:
            output = result.to_dict()
            output["dry_run"] = dry_run
            output["enabled"] = True
            typer.echo(json.dumps(output, indent=2))
        else:
            # Human-readable output
            typer.echo(f"[INFO] Found {result.jobs_found} eligible jobs")

            if dry_run:
                typer.echo(
                    f"[INFO] Would delete {result.jobs_deleted + result.jobs_skipped} jobs"
                )
                typer.echo(
                    f"[INFO] Would free {result.bytes_freed / 1024 / 1024:.2f} MB"
                )
                if result.jobs_found > 0:
                    typer.echo("")
                    typer.echo("[INFO] Use --force to actually delete files")
            else:
                typer.echo(f"[OK] Deleted {result.jobs_deleted} jobs")
                typer.echo(f"[OK] Freed {result.bytes_freed / 1024 / 1024:.2f} MB")

            if result.jobs_skipped > 0:
                typer.echo(f"[WARNING] Skipped {result.jobs_skipped} jobs")
                for skip_info in result.skipped_jobs[:5]:  # Show first 5
                    typer.echo(f"  - {skip_info['job_id']}: {skip_info['reason']}")
                if len(result.skipped_jobs) > 5:
                    typer.echo(f"  ... and {len(result.skipped_jobs) - 5} more")

            if result.errors:
                typer.echo(f"[ERROR] {len(result.errors)} errors occurred")
                for error in result.errors[:5]:  # Show first 5
                    typer.echo(f"  - {error}")
                if len(result.errors) > 5:
                    typer.echo(f"  ... and {len(result.errors) - 5} more")

    except Exception as e:
        if json_output:
            typer.echo(
                json.dumps({"enabled": True, "error": str(e)}),
                err=True,
            )
        else:
            typer.echo(f"[ERROR] Cleanup failed: {e}", err=True)
        raise typer.Exit(1) from e

    raise typer.Exit(1 if result.errors else 0)


@app.command("validate-emotion")
def validate_emotion(
    file: Path = typer.Argument(..., help="Path to .emotion.json file"),
    quiet: bool = typer.Option(False, help="Suppress OK output; only print errors"),
):
    """Validate an emotion output JSON file against the spec."""
    if not file.exists():
        typer.echo(f"[ERROR] File not found: {file}", err=True)
        raise typer.Exit(code=1)
    errors = validate_emotion_file(file)
    if errors:
        typer.echo(f"[ERROR] Emotion file invalid: {file}")
        for e in errors:
            typer.echo(f" - {e}")
        raise typer.Exit(code=1)
    if not quiet:
        typer.echo(f"[OK] Emotion file valid: {file}")


def _viewer_connect_url(token: str, port: int = API_PORT) -> str:
    """Build a one-click link that logs the bundled viewer into this server.

    Opening it stores `token` under the localStorage key the viewer reads and
    redirects to /viewer/, so users don't have to paste the key into the
    viewer's Settings page by hand. See the `/viewer-connect` route.
    """
    from urllib.parse import quote

    return f"http://127.0.0.1:{port}/viewer-connect?token={quote(token)}"


@app.command("generate-token")
def generate_token(
    user: str = typer.Option(None, "--user", help="User email address"),
    username: str = typer.Option(
        None, "--username", help="Username (defaults to email prefix)"
    ),
    key_name: str = typer.Option(
        None, "--key-name", help="Descriptive name for the key"
    ),
    expires_days: int = typer.Option(
        365, "--expires-days", help="Days until expiration (0 for never)"
    ),
    output_file: Path = typer.Option(
        None, "--output", "-o", help="Save token to JSON file"
    ),
    port: int = typer.Option(
        API_PORT,
        "--port",
        help="Port the server runs/will run on (used only for the printed usage example and viewer-connect link)",
    ),
    admin: bool = typer.Option(
        None,
        "--admin/--no-admin",
        help=(
            "Grant (or deny) administrator privileges explicitly. If omitted: a "
            "brand-new user is made admin automatically while this is still a "
            "single-user deployment (0-1 existing users before this one) -- the "
            "common case of re-issuing a key for what is still practically one "
            "person's own server; an existing user's admin status is left "
            "unchanged."
        ),
    ),
):
    """Generate a new API token for authentication (stored in database).

    Examples:
        # Interactive mode (prompts for details)
        uv run videoannotator generate-token

        # With parameters
        uv run videoannotator generate-token --user john@example.com --username john

        # No expiration
        uv run videoannotator generate-token --user john@example.com --expires-days 0

        # Explicitly grant admin (e.g. promoting a second lab member)
        uv run videoannotator generate-token --user jane@example.com --admin
    """
    import json

    from videoannotator.database.crud import APIKeyCRUD, UserCRUD
    from videoannotator.database.database import SessionLocal
    from videoannotator.database.migrations import init_database, migrate_to_v1_3_0
    from videoannotator.utils.logging_config import setup_videoannotator_logging

    # Setup logging
    setup_videoannotator_logging(log_level="INFO")

    # Ensure database schema is ready before interacting with it
    try:
        init_ok = init_database(force=False)
        if not init_ok:
            typer.echo(
                "[WARNING] Database initialization reported issues; continuing...",
                err=True,
            )
        migration_ok = migrate_to_v1_3_0()
        if migration_ok is False:
            typer.echo(
                "[WARNING] Database migration skipped or incomplete; continuing...",
                err=True,
            )
    except Exception as prep_err:
        typer.echo(
            f"[WARNING] Database preparation failed (continuing anyway): {prep_err}",
            err=True,
        )

    # Get user information (interactive if not provided)
    if not user:
        user = typer.prompt("Enter user email")

    if not username:
        default_username = user.split("@")[0]
        username = typer.prompt("Enter username", default=default_username)

    if not key_name:
        key_name = typer.prompt(
            "Enter key name/description", default=f"{username}'s API key"
        )

    # Handle expiration
    expires_in_days_val = None if expires_days == 0 else expires_days

    # Generate token in database
    db = SessionLocal()
    try:
        # Get or create user
        db_user = UserCRUD.get_by_email(db, user)
        if not db_user:
            existing_user_count = UserCRUD.count(db)
            grant_admin = admin if admin is not None else existing_user_count <= 1
            typer.echo(f"[INFO] Creating new user: {username} ({user})")
            db_user = UserCRUD.create(db, email=user, username=username)
            if grant_admin:
                db_user = UserCRUD.update(db, str(db_user.id), is_admin=True)
                reason = (
                    "explicit --admin"
                    if admin is not None
                    else "single-user deployment default"
                )
                typer.echo(f"[INFO] Granted administrator privileges ({reason})")
        elif admin is not None:
            db_user = UserCRUD.update(db, str(db_user.id), is_admin=admin)
            verb = "Granted" if admin else "Revoked"
            typer.echo(
                f"[INFO] {verb} administrator privileges for existing user "
                "(explicit --admin/--no-admin)"
            )

        if db_user is None:
            typer.echo(f"[ERROR] User {user} disappeared while updating it", err=True)
            raise typer.Exit(code=1)

        # Create API key
        api_key_obj, raw_key = APIKeyCRUD.create(
            db,
            user_id=str(db_user.id),
            key_name=key_name,
            expires_days=expires_in_days_val,
        )

        # Display results
        typer.echo("")
        typer.echo("=" * 80)
        typer.echo("[SUCCESS] API Key Created Successfully!")
        typer.echo("=" * 80)
        typer.echo(f"Token:      {raw_key}")
        typer.echo(f"User:       {username} ({user})")
        typer.echo(f"Admin:      {'Yes' if db_user.is_admin else 'No'}")
        typer.echo(f"Key Name:   {key_name}")
        typer.echo(f"Key ID:     {api_key_obj.id}")
        typer.echo(
            f"Created:    {api_key_obj.created_at.strftime('%Y-%m-%d %H:%M:%S')}"
        )

        expires_at = api_key_obj.expires_at
        if expires_at is not None:
            typer.echo(f"Expires:    {expires_at.strftime('%Y-%m-%d %H:%M:%S')}")
        else:
            typer.echo("Expires:    Never")

        typer.echo("")
        typer.echo("[IMPORTANT] Save this token securely - it cannot be recovered!")
        typer.echo("=" * 80)
        typer.echo("")
        typer.echo("Usage:")
        typer.echo(f'  export API_KEY="{raw_key}"')
        typer.echo(
            f'  curl -H "Authorization: Bearer $API_KEY" http://localhost:{port}/api/v1/jobs'
        )
        typer.echo("")
        typer.echo(
            f"Connect the viewer with one click: {_viewer_connect_url(raw_key, port=port)}"
        )
        typer.echo("")

        # Save to file if requested
        if output_file:
            token_data = {
                "token": raw_key,
                "username": username,
                "email": user,
                "key_name": key_name,
                "key_id": str(api_key_obj.id),
                "created_at": api_key_obj.created_at.isoformat(),
                "expires_at": expires_at.isoformat()
                if expires_at is not None
                else None,
            }

            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, "w") as f:
                json.dump(token_data, f, indent=2)

            typer.echo(f"[OK] Token saved to: {output_file}")
            typer.echo("")

    except Exception as e:
        typer.echo(f"[ERROR] Failed to generate token: {e}", err=True)
        import traceback

        typer.echo(traceback.format_exc(), err=True)
        raise typer.Exit(code=1)
    finally:
        db.close()


@app.command("setup-db")
def setup_db(
    force: bool = typer.Option(
        False,
        "--force",
        help="Drop and recreate tables before initialization (destructive)",
    ),
    create_admin: bool = typer.Option(
        True,
        "--create-admin/--skip-admin",
        help="Create an admin user and API key after ensuring schema",
    ),
    admin_username: str = typer.Option("admin", help="Username for the admin user"),
    admin_email: str = typer.Option(
        "admin@videoannotator.com", help="Email for the admin user"
    ),
    admin_full_name: str = typer.Option(
        "Administrator", help="Full name for the admin user"
    ),
    port: int = typer.Option(
        API_PORT,
        "--port",
        help="Port the server runs/will run on (used only for the printed viewer-connect link)",
    ),
):
    """Initialize the local database and optionally create an admin API key."""
    from videoannotator.database.migrations import (
        create_admin_user,
        init_database,
        migrate_to_v1_3_0,
    )
    from videoannotator.utils.logging_config import setup_videoannotator_logging

    setup_videoannotator_logging(log_level="INFO")

    typer.echo("[START] Ensuring database schema is up to date...")
    init_ok = init_database(force=force)
    if not init_ok:
        typer.echo("[ERROR] Database initialization failed", err=True)
        raise typer.Exit(code=1)

    migration_ok = migrate_to_v1_3_0()
    if migration_ok is False:
        typer.echo(
            "[WARNING] v1.3.0 schema migration skipped or incomplete; review logs.",
            err=True,
        )
    typer.echo("[OK] Database tables ready")

    if not create_admin:
        typer.echo("[INFO] Skipping admin API key creation per user request")
        return

    typer.echo("[START] Creating admin user and API key (idempotent)...")
    result = create_admin_user(
        username=admin_username,
        email=admin_email,
        full_name=admin_full_name,
    )

    if result is None:
        typer.echo(
            "[ERROR] Unable to create admin user; see logs for details.", err=True
        )
        raise typer.Exit(code=1)

    user_obj, raw_key = result
    typer.echo(f"[OK] Admin user ready: {user_obj.username} <{user_obj.email}>")

    if raw_key:
        typer.echo(
            """
================ ADMIN API KEY =================
{key}
================================================
Save this key now; it will not be shown again.

Connect the viewer with one click: {url}
""".strip().format(key=raw_key, url=_viewer_connect_url(raw_key, port=port))
        )
    else:
        typer.echo(
            "[INFO] Admin already existed; no new API key generated (existing keys "
            "cannot be displayed again). Run `uv run videoannotator generate-token` "
            "to create a new one — it will also print a one-click viewer-connect link."
        )


if __name__ == "__main__":
    app()
