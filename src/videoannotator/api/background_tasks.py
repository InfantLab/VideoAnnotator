"""Background task management for VideoAnnotator API server.

Integrates job processing directly into the API server using FastAPI's
background tasks and asyncio for seamless operation.
"""

import asyncio
import threading
import time
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from ..batch.types import JobStatus
from ..config_env import MAX_CONCURRENT_JOBS, WORKER_POLL_INTERVAL
from ..results_folder import display_path, run_folder_of
from ..storage.base import StorageBackend
from ..utils.logging_config import console, get_logger
from .database import get_storage_backend

logger = get_logger("api")


class BackgroundJobManager:
    """Manages background job processing within the API server.

    Runs as a background task that continuously polls for pending jobs
    and processes them using the existing pipeline infrastructure.
    """

    def __init__(
        self,
        storage_backend: StorageBackend | None = None,
        poll_interval: int | None = None,
        max_concurrent_jobs: int | None = None,
    ):
        """Initialize the background job manager.

        Args:
            storage_backend: Storage backend for job management
            poll_interval: Seconds between database polls (default: env WORKER_POLL_INTERVAL or 5)
            max_concurrent_jobs: Maximum jobs to process simultaneously (default: env MAX_CONCURRENT_JOBS or 2)
        """
        # NOTE: Avoid binding to a potentially stale cached backend at import/
        # test-collection time. When storage_backend is not explicitly provided,
        # we refresh from the current environment at start().
        self._storage_backend_provided = storage_backend is not None
        self.storage = storage_backend or get_storage_backend()
        self.poll_interval = (
            poll_interval if poll_interval is not None else WORKER_POLL_INTERVAL
        )
        self.max_concurrent_jobs = (
            max_concurrent_jobs
            if max_concurrent_jobs is not None
            else MAX_CONCURRENT_JOBS
        )
        # Defer creating JobProcessor until the first job is actually processed.
        # Constructing JobProcessor eagerly triggers imports of pipeline modules
        # (which may load heavy ML libraries or perform IO) and can block
        # FastAPI application startup. Create it lazily in _run_single_job_processing.
        self.job_processor: Any = None
        # Concurrent first jobs would otherwise each build their own
        # JobProcessor, importing every pipeline module in parallel.
        self._job_processor_lock = threading.Lock()

        self.running = False
        self.processing_jobs: set[str] = set()
        self.background_task: asyncio.Task | None = None
        self._job_tasks: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        """Start the background job processing."""
        if self.running:
            logger.warning("Background job manager is already running")
            return

        # If the manager was created before env vars/caches were finalized (a
        # common pattern in test suites), refresh the storage backend now.
        if not self._storage_backend_provided:
            self.storage = get_storage_backend()

        self._resolve_orphaned_running_jobs()

        self.running = True
        self.background_task = asyncio.create_task(self._job_processing_loop())
        logger.info(
            f"[START] Background job processing started (poll: {self.poll_interval}s, max concurrent: {self.max_concurrent_jobs})"
        )

    def _resolve_orphaned_running_jobs(self) -> None:
        """FR-008: a job left RUNNING when the server process previously
        stopped (crash, kill, deliberate restart) has no process still
        advancing it — nothing will ever move it out of RUNNING on its own.
        Resolve any such jobs to FAILED on startup so they're discoverable
        rather than reported as running forever."""
        try:
            orphaned_ids = self.storage.list_jobs(status_filter="running")
        except Exception as e:
            logger.warning(f"Could not check for orphaned running jobs: {e}")
            return

        for job_id in orphaned_ids:
            try:
                job = self.storage.load_job_metadata(job_id)
                if job is None:
                    continue
                job.status = JobStatus.FAILED
                # Shown in the viewer as the reason (UAT #81): say it plainly.
                job.error_message = (
                    "The server stopped while this was running (a restart or "
                    "a crash). Nothing is wrong with the video: run it again."
                )
                job.completed_at = datetime.fromtimestamp(time.time())
                self.storage.save_job_metadata(job)
                logger.warning(
                    f"[STARTUP] Resolved orphaned running job {job_id} to failed"
                )
            except Exception as e:
                logger.error(f"Failed to resolve orphaned job {job_id}: {e}")

    async def stop(self) -> None:
        """Stop the background job processing gracefully."""
        if not self.running:
            return

        logger.info("[STOP] Stopping background job processing...")
        self.running = False

        if self.background_task:
            self.background_task.cancel()
            with suppress(asyncio.CancelledError):
                await self.background_task

        # Wait for any ongoing jobs to complete (with timeout)
        if self.processing_jobs:
            logger.info(
                f"[WAIT] Waiting for {len(self.processing_jobs)} jobs to complete..."
            )
            wait_time = 0
            while self.processing_jobs and wait_time < 30:
                await asyncio.sleep(1)
                wait_time += 1

            if self.processing_jobs:
                logger.warning(
                    f"[TIMEOUT] {len(self.processing_jobs)} jobs still running after shutdown timeout"
                )

        logger.info("[STOP] Background job processing stopped")

    async def _job_processing_loop(self):
        """Run the main background processing loop."""
        try:
            while self.running:
                await self._process_cycle()
                await asyncio.sleep(self.poll_interval)
        except asyncio.CancelledError:
            logger.info("Background job processing loop cancelled")
            raise
        except Exception as e:
            logger.error(f"Background job processing loop crashed: {e}", exc_info=True)
            # Restart the loop after a brief delay
            if self.running:
                await asyncio.sleep(10)
                self.background_task = asyncio.create_task(self._job_processing_loop())

    async def _process_cycle(self):
        """Run a single processing cycle to check for and process jobs."""
        try:
            # Get pending jobs from database
            pending_job_ids = self.storage.list_jobs(status_filter="pending")

            if not pending_job_ids:
                logger.debug("No pending jobs found")
                return

            # v1.3.0 (T065): Count RUNNING jobs to ensure we respect concurrent limit
            running_job_ids = self.storage.list_jobs(status_filter="running")

            # Clean up completed jobs from our tracking
            completed_jobs = (
                self.processing_jobs - set(pending_job_ids) - set(running_job_ids)
            )
            for job_id in completed_jobs:
                self.processing_jobs.discard(job_id)
                logger.debug(f"Job {job_id} completed, removed from tracking")

            # v1.3.0 (T065): Determine how many new jobs we can start
            # Count both tracked jobs and database RUNNING jobs to avoid race conditions
            current_running_count = len(running_job_ids)
            available_slots = self.max_concurrent_jobs - current_running_count

            # v1.3.0 (T065): Log queue status and skip if at limit
            if available_slots <= 0:
                pending_count = len(pending_job_ids)
                logger.info(
                    f"[QUEUE] At concurrent job limit ({current_running_count}/{self.max_concurrent_jobs}), "
                    f"{pending_count} jobs waiting in queue"
                )
                return

            # Select jobs to process
            jobs_to_process = []
            for job_id in pending_job_ids:
                if len(jobs_to_process) >= available_slots:
                    break
                if job_id not in self.processing_jobs:
                    try:
                        job = self.storage.load_job_metadata(job_id)
                        if self._waits_for_restore(job):
                            continue
                        jobs_to_process.append(job)
                        self.processing_jobs.add(job_id)
                    except Exception as e:
                        # Log full exception traceback to identify offending imports
                        logger.error(f"Failed to load job {job_id}: {e}", exc_info=True)

            # Start processing selected jobs
            for job in jobs_to_process:
                task: asyncio.Task[None] = asyncio.create_task(
                    self._process_job_async(job)
                )
                self._job_tasks.add(task)
                task.add_done_callback(self._job_tasks.discard)
                logger.info(f"[START] Processing job {job.job_id} ({job.video_path})")

        except Exception as e:
            logger.error(f"Error in processing cycle: {e}", exc_info=True)

    def _waits_for_restore(self, job) -> bool:
        """Whether `job` must not start yet: a pipeline it needs is being
        restored in a new container (spec 024, R7), so it stays queued. If
        that restore failed, the job fails now with the reason, rather than
        waiting for something that won't come."""
        from ..registry.pipeline_registry import get_registry
        from . import extras_install

        registry = get_registry()
        for name in job.selected_pipelines or []:
            meta = registry.get(name)
            for extra in meta.requires_extras if meta else []:
                if extras_install.restoring(extra):
                    return True
                failure = extras_install.restore_failure(extra)
                if failure:
                    job.status = JobStatus.FAILED
                    job.error_message = (
                        f"The {extra} pipelines couldn't be restored after "
                        f"VideoAnnotator was updated or restarted ({failure}). "
                        "Install them again from New job, then run this video again."
                    )
                    job.completed_at = datetime.now()
                    self.storage.save_job_metadata(job)
                    return True
        return False

    async def _process_job_async(self, job):
        """Process a single job asynchronously.

        `_run_single_job_processing` (via the shared `run_job_pipelines`
        execution path, spec 006) already settles and persists the job's
        final status — COMPLETED/FAILED/CANCELLED — before returning, so
        this only logs based on that outcome rather than re-deciding or
        re-saving it. Overwriting it here would risk clobbering a CANCELLED
        result with COMPLETED if a `/cancel` request landed while this job
        was mid-run.
        """
        job_id = job.job_id

        try:
            logger.info(f"[PROCESS] Starting job {job_id}")
            console().info(f"Started {_job_label(job)}: {_pipelines_label(job)}")

            # Process the job using the shared execution path in a thread pool
            loop = asyncio.get_event_loop()
            job = await loop.run_in_executor(None, self._run_single_job_processing, job)

            if job.status == JobStatus.COMPLETED:
                logger.info(f"[SUCCESS] Completed job {job_id}")
                console().info(
                    f"Finished {_job_label(job)}{_took(job)}{_saved_to(job)}"
                )
            elif job.status == JobStatus.CANCELLED:
                logger.info(f"[CANCELLED] Job {job_id} cancelled during processing")
                console().info(f"Cancelled {_job_label(job)}")
            else:
                # Not logger.error too: the console line carries the reason, and
                # logs/ gets both.
                logger.info(
                    f"[FAILED] Job {job_id} processing failed: {job.error_message}"
                )
                console().error(f"Failed {_job_label(job)}: {_reason(job)}")

        except Exception as e:
            # Handle job failure
            try:
                job.status = JobStatus.FAILED
                job.error_message = str(e)
                job.completed_at = datetime.fromtimestamp(time.time())
                self.storage.save_job_metadata(job)
                logger.error(f"[ERROR] Job {job_id} failed: {e}", exc_info=True)
                console().error(f"Failed {_job_label(job)}: {_reason(job)}")
            except Exception as save_error:
                logger.error(
                    f"Failed to save error state for job {job_id}: {save_error}"
                )

        finally:
            # Remove from processing set
            self.processing_jobs.discard(job_id)

    def _run_single_job_processing(self, job: Any) -> Any:
        """Run the actual job processing using JobProcessor.

        This is a synchronous method that runs in a thread executor. Returns
        the job with its final status already settled and persisted.
        """
        try:
            logger.info(f"Starting pipeline processing for job {job.job_id}")

            # Mark RUNNING before the JobProcessor import below: on a cold
            # start that import (TensorFlow, torch, ...) takes minutes, and a
            # job still reading PENDING through it looks stuck in the queue.
            job.status = JobStatus.RUNNING
            job.started_at = job.started_at or datetime.now()
            self.storage.save_job_metadata(job)

            # Lazily create JobProcessor to avoid heavy imports during server startup
            try:
                with self._job_processor_lock:
                    if self.job_processor is None:
                        from videoannotator.api.job_processor import JobProcessor

                        self.job_processor = JobProcessor()
            except Exception as e:
                logger.error(f"Failed to initialize JobProcessor: {e}")
                job.status = JobStatus.FAILED
                job.error_message = f"JobProcessor initialization failed: {e}"
                job.completed_at = datetime.fromtimestamp(time.time())
                self.storage.save_job_metadata(job)
                return job

            return self.job_processor.process_job(job, self.storage)

        except Exception as e:
            logger.error(f"Exception during job processing: {e}", exc_info=True)
            job.status = JobStatus.FAILED
            job.error_message = str(e)
            job.completed_at = datetime.fromtimestamp(time.time())
            self.storage.save_job_metadata(job)
            return job

    def get_status(self) -> dict:
        """Get current status of the background job manager."""
        return {
            "running": self.running,
            "processing_jobs": list(self.processing_jobs),
            "concurrent_jobs": len(self.processing_jobs),
            "max_concurrent_jobs": self.max_concurrent_jobs,
            "poll_interval": self.poll_interval,
        }


# Global background job manager instance
_background_manager: BackgroundJobManager | None = None


def get_background_manager() -> BackgroundJobManager:
    """Get the global background job manager instance."""
    global _background_manager
    if _background_manager is None:
        _background_manager = BackgroundJobManager()
    return _background_manager


async def start_background_processing():
    """Start background job processing."""
    manager = get_background_manager()
    await manager.start()


async def stop_background_processing():
    """Stop background job processing."""
    manager = get_background_manager()
    await manager.stop()


@asynccontextmanager
async def background_job_lifespan():
    """Context manager for background job processing lifecycle."""
    try:
        await start_background_processing()
        yield
    finally:
        await stop_background_processing()


def _job_label(job) -> str:
    name = Path(job.video_path).name if job.video_path else "a job"
    return f"{name} [{job.job_id[:8]}]"


def _pipelines_label(job) -> str:
    return ", ".join(job.selected_pipelines or []) or "default pipelines"


def _took(job) -> str:
    if not (job.started_at and job.completed_at):
        return ""
    seconds = int((job.completed_at - job.started_at).total_seconds())
    minutes, seconds = divmod(seconds, 60)
    return f" in {minutes}m {seconds:02d}s" if minutes else f" in {seconds}s"


def _saved_to(job) -> str:
    try:
        folder = run_folder_of(job)
    except Exception:
        return ""
    return f"; results in {display_path(folder)}" if folder else ""


def _reason(job) -> str:
    first = (job.error_message or "unknown error").strip().splitlines()[0]
    return first if len(first) <= 200 else first[:197] + "..."
