"""Job management endpoints for VideoAnnotator API."""

import json
import logging
import mimetypes
import os
import shutil
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ...batch.result_files import pipeline_result_files
from ...batch.types import BatchJob, JobStatus
from ...database.crud import SavedDatasetCRUD
from ...database.database import get_db
from ...registry.pipeline_loader import (
    deprecation_message,
    extras_available,
    removed_pipeline_message,
)
from ...registry.pipeline_registry import get_registry
from ...results_folder import (
    ResultsFolderError,
    RunFolder,
    display_path,
    folder_ref,
    rerun_video_missing,
    run_folder_of,
    run_name,
    video_unavailable_reason,
)
from ...storage.base import StorageBackend
from ...storage.manager import get_storage_provider
from ...validation.validator import ConfigValidator
from .. import extras_install
from ..database import get_storage_backend
from ..errors import APIError
from ..middleware.auth import validate_api_key
from .exceptions import (
    InvalidConfigException,
    InvalidRequestException,
    JobAlreadyCompletedException,
    JobNotFoundException,
    JobNotRetryableException,
    PipelineRemovedException,
    PipelineUnavailableException,
)

router = APIRouter()

# Module-level logger for API job endpoints
logger = logging.getLogger(__name__)


def get_storage() -> StorageBackend:
    """Get storage backend for job management."""
    return get_storage_backend()


def extract_video_metadata(
    video_path: Path | str | None,
) -> tuple[str | None, int | None, int | None]:
    """Extract video metadata (filename, size, duration).

    Args:
        video_path: Path to video file

    Returns:
        Tuple of (filename, size_bytes, duration_seconds)
    """
    video_filename = None
    video_size_bytes = None
    video_duration_seconds = None

    if not video_path:
        return video_filename, video_size_bytes, video_duration_seconds

    video_path = Path(video_path)
    if not video_path.exists():
        return video_filename, video_size_bytes, video_duration_seconds

    video_filename = video_path.name

    try:
        video_size_bytes = video_path.stat().st_size
    except Exception as e:
        logger.debug(f"Could not get video file size: {e}")

    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps > 0:
                video_duration_seconds = int(frame_count / fps)
            cap.release()
    except Exception as e:
        logger.debug(f"Could not extract video duration: {e}")

    return video_filename, video_size_bytes, video_duration_seconds


# Pydantic models for API
class JobSubmissionRequest(BaseModel):
    """Request model for job submission."""

    config: dict[str, Any] | None = Field(
        default=None, description="Processing configuration"
    )
    selected_pipelines: list[str] | None = Field(
        default=None, description="Pipelines to run"
    )


class FolderRef(BaseModel):
    path: str
    display_path: str = Field(
        description="The same location as the researcher's own machine shows it "
        "(differs from `path` under Docker)"
    )


class JobResultsFolder(FolderRef):
    exists: bool = Field(
        description="Whether the folder is still there: false when it was moved, "
        "renamed or deleted outside VideoAnnotator"
    )


def location_fields(job: BatchJob) -> dict[str, Any]:
    """Where a job's results are, and whether its video still is (spec 022)."""
    video = Path(job.video_path) if job.video_path else None
    results = folder_ref(job.output_dir)
    if results is not None:
        results["exists"] = Path(results["path"]).is_dir()
    available = bool(video and video.is_file())
    return {
        "results_folder": results,
        "video_available": available,
        "video_display_path": display_path(video) if video else None,
        "video_unavailable_reason": (
            video_unavailable_reason(video) if video and not available else None
        ),
    }


class JobResponse(BaseModel):
    """Response model for job information (aligned with DB Job model)."""

    id: str
    status: str
    video_path: str | None = None
    video_filename: str | None = Field(
        default=None, description="Original video filename"
    )
    video_size_bytes: int | None = Field(
        default=None, description="Video file size in bytes"
    )
    video_duration_seconds: int | None = Field(
        default=None, description="Video duration in seconds"
    )
    config: dict[str, Any] | None = None
    selected_pipelines: list[str] | None = None
    created_at: datetime | None = None
    completed_at: datetime | None = None
    error_message: str | None = None
    result_path: str | None = None
    storage_path: str | None = None  # v1.3.0: Persistent job storage directory
    queue_position: int | None = Field(
        default=None,
        description="1-based position in the pending queue (only set when status is 'pending')",
    )
    progress_percentage: float = Field(
        default=0.0,
        description="Completed/total selected pipelines, as a percentage (spec 006)",
    )
    batch_id: str | None = Field(
        default=None,
        description="Client-supplied identifier grouping jobs submitted together (spec 008)",
    )
    batch_name: str | None = Field(
        default=None,
        description="Human-readable label for that batch, if one was supplied (spec 008)",
    )
    dataset_id: str | None = Field(
        default=None,
        description="Saved dataset (spec 007) this job was submitted from, if any",
    )
    rerun_of: str | None = Field(
        default=None, description="The job this one runs again (spec 019)"
    )
    reruns: list[str] = Field(
        default_factory=list,
        description="Jobs that run this one again, oldest first (single-job reads only)",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal notices about the submission, e.g. a deprecated pipeline (spec 014)",
    )
    results_folder: JobResultsFolder | None = Field(
        default=None,
        description="This video's results folder (spec 022); null for jobs made "
        "before results folders existed",
    )
    video_available: bool = Field(
        default=True,
        description="Whether the job's video is still at its location (spec 022)",
    )
    video_display_path: str | None = Field(
        default=None,
        description="`video_path` as the researcher's own machine shows it "
        "(differs under Docker; spec 024)",
    )
    video_unavailable_reason: str | None = Field(
        default=None,
        description="Why the video isn't available, for researchers: moved or "
        "deleted, or its folder isn't shared any more (spec 024)",
    )


def deprecation_warnings(selected_pipelines: list[str] | None) -> list[str]:
    """Warnings for any deprecated pipelines among `selected_pipelines`."""
    registry = get_registry()
    messages = []
    for name in selected_pipelines or []:
        meta = registry.get(name)
        message = deprecation_message(meta) if meta else None
        if message:
            messages.append(message)
    return messages


class JobListResponse(BaseModel):
    """Response model for job listing."""

    jobs: list[JobResponse]
    total: int
    page: int
    per_page: int


class ResultFileResponse(BaseModel):
    """One file a pipeline wrote to the job folder."""

    name: str
    download_url: str


class PipelineResultResponse(BaseModel):
    """Response model for individual pipeline results."""

    pipeline_name: str
    status: str
    start_time: datetime | None = None
    end_time: datetime | None = None
    processing_time: float | None = None
    annotation_count: int | None = None
    output_file: str | None = None
    download_url: str | None = None
    files: list[ResultFileResponse] = Field(default_factory=list)
    error_message: str | None = None
    provenance: dict[str, Any] | None = Field(
        default=None,
        description="What made this pipeline's outputs (spec 017); null for older jobs",
    )


class JobResultsResponse(BaseModel):
    """Response model for job results (aligned with DB schema)."""

    job_id: str
    status: str
    pipeline_results: dict[str, PipelineResultResponse]
    created_at: datetime | None = None
    completed_at: datetime | None = None
    result_path: str | None = None
    error_message: str | None = None  # Job-level error message for failed jobs


def record_run_settings(db: Any, user: dict[str, Any] | None, job: BatchJob) -> None:
    """Remember `job`'s settings as the caller's last run, and its project's
    (spec 029 R5, R6)."""
    from ... import run_settings

    run_settings.record_run(
        db,
        user=user,
        dataset_id=job.dataset_id,
        selected_pipelines=job.selected_pipelines,
        config=job.config,
        run_id=job.batch_id or job.job_id,
        run_name=job.batch_name,
    )


def check_vlm_config(vlm: Any) -> None:
    """Spec 033's submission checks for a vlm_annotation config: no keys, a
    server for a non-Ollama kind, a valid answer shape, and an address frames
    may go to. The pipeline repeats them for routes that skip this one."""
    if not isinstance(vlm, dict):
        return
    from ...endpoints import classify_endpoint
    from ...model_servers import ModelServerError
    from ...pipelines.vlm_annotation.vlm_pipeline import ConfigProblem, check_config

    try:
        check_config(vlm)
    except ConfigProblem as e:
        raise APIError(status_code=422, code=e.code, message=str(e)) from e
    base_url = vlm.get("base_url")
    if base_url and classify_endpoint(base_url).cls == "remote":
        from ... import endpoint_policy

        try:
            endpoint_policy.require_sendable_for_url(base_url)
        except ModelServerError as e:
            raise APIError(
                status_code=e.status,
                code=e.code,
                message=str(e),
                hint=e.hint,
                details=e.details,
            ) from e


def validate_pipeline_selection(
    selected_pipelines: list[str] | None,
    config: dict[str, Any] | None,
) -> None:
    """Reject an unusable pipeline selection or configuration.

    Shared by job submission and spec 008's folder ingest (`api/v1/ingest.py`)
    so both reject the same things for the same reasons -- an ingest that
    created forty jobs and only then discovered the pipeline isn't installed
    would be worse than useless.

    Raises:
        PipelineUnavailableException: a recognized pipeline whose extras aren't
            installed (422 + install_hint, per
            contracts/unavailable-pipeline-error.md). A name the registry
            doesn't recognize at all is left to ConfigValidator's "unknown
            pipeline" path below.
        InvalidConfigException: config that fails validation for a selected
            pipeline.
    """
    if not selected_pipelines:
        return

    registry = get_registry()
    registry.load()
    for pipeline_name in selected_pipelines:
        if removed_pipeline_message(pipeline_name):
            raise PipelineRemovedException(pipeline_name)
        meta = registry.get(pipeline_name)
        if meta is not None and not extras_available(meta.requires_extras):
            # Being reinstalled in a new container: the job waits for it
            # (spec 024 R7, `_waits_for_restore`) rather than being refused.
            if all(extras_install.restoring(e) for e in meta.requires_extras):
                continue
            raise PipelineUnavailableException(pipeline_name, meta.requires_extras)

    # Validate configuration if pipelines are specified (v1.3.0)
    if not config:
        return

    if "vlm_annotation" in selected_pipelines:
        check_vlm_config(config.get("vlm_annotation"))

    validator = ConfigValidator()
    validation_results = validator.validate_batch(
        {pipeline: config for pipeline in selected_pipelines}
    )

    failed = {
        pipeline: result
        for pipeline, result in validation_results.items()
        if not result.valid
    }
    if not failed:
        return

    error_messages = []
    for pipeline, result in failed.items():
        for error in result.errors:
            msg = f"{pipeline}: {error.message}"
            if error.hint:
                msg += f" ({error.hint})"
            error_messages.append(msg)

    raise InvalidConfigException(
        message=f"Configuration validation failed: {'; '.join(error_messages)}",
        hint="Fix the validation errors and resubmit",
    )


@router.post("", include_in_schema=False)
@router.post(
    "/",
    response_model=JobResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit Video Processing Job",
    description="""
Submit a video file for processing with one or more annotation pipelines.

The video is uploaded as multipart/form-data and processed asynchronously.
Returns immediately with a job ID that can be used to check status and retrieve results.

**Configuration Validation**: If both config and selected_pipelines are provided,
the configuration is validated against each pipeline's requirements before job creation.

**Supported Video Formats**: MP4, AVI, MOV, MKV, WEBM (FFmpeg-compatible formats)

**curl Example - Basic Submission**:
```bash
curl -X POST "http://localhost:18011/api/v1/jobs/" \\
  -H "Authorization: Bearer YOUR_API_KEY" \\
  -F "video=@/path/to/video.mp4"
```

**curl Example - With Pipeline Selection**:
```bash
curl -X POST "http://localhost:18011/api/v1/jobs/" \\
  -H "Authorization: Bearer YOUR_API_KEY" \\
  -F "video=@/path/to/video.mp4" \\
  -F "selected_pipelines=person_tracking,face_recognition"
```

**curl Example - With Configuration**:
```bash
curl -X POST "http://localhost:18011/api/v1/jobs/" \\
  -H "Authorization: Bearer YOUR_API_KEY" \\
  -F "video=@/path/to/video.mp4" \\
  -F "selected_pipelines=person_tracking" \\
  -F 'config={"person_tracking":{"confidence_threshold":0.7}}'
```

**Success Response** (201 Created):
```json
{
  "id": "abc123-def456-ghi789",
  "status": "pending",
  "video_path": "/tmp/uploads/video.mp4",
  "config": {"person_tracking": {"confidence_threshold": 0.7}},
  "selected_pipelines": ["person_tracking"],
  "created_at": "2025-10-22T10:30:00Z",
  "completed_at": null,
  "error_message": null,
  "result_path": null,
  "storage_path": "/storage/jobs/abc123-def456-ghi789"
}
```

**Error Response** (400 Bad Request - Invalid Configuration):
```json
{
  "error": {
    "code": "INVALID_CONFIG",
    "message": "Configuration validation failed: person_tracking: Invalid value for confidence_threshold (must be between 0 and 1)",
    "hint": "Fix the validation errors and resubmit",
    "timestamp": "2025-10-22T10:30:00Z"
  }
}
```

**Error Response** (401 Unauthorized - Missing/Invalid API Key):
```json
{
  "error": {
    "code": "UNAUTHORIZED",
    "message": "Invalid or missing API key",
    "hint": "Include valid API key in Authorization header: Bearer YOUR_KEY",
    "timestamp": "2025-10-22T10:30:00Z"
  }
}
```
""",
)
async def submit_job(
    video: UploadFile = File(
        ..., description="Video file to process (MP4, AVI, MOV, MKV, WEBM)"
    ),
    config: str | None = Form(
        None,
        description="JSON configuration object for pipeline parameters. "
        'Example: \'{"person_tracking":{"confidence_threshold":0.7}}\'',
    ),
    selected_pipelines: str | None = Form(
        None,
        description="Comma-separated list of pipeline names to run. "
        "Example: 'person_tracking,face_recognition'. "
        "Use GET /api/v1/pipelines to list available pipelines.",
    ),
    batch_id: str | None = Form(
        None,
        description="Client-generated identifier grouping this job with others "
        "submitted in the same wizard pass (spec 008). Omit for a standalone job.",
    ),
    batch_name: str | None = Form(
        None,
        description="Human-readable label for this batch (spec 008), e.g. the "
        "folder the videos came from. Send the same value with every job in the "
        "batch; it is stored per-job and read back off whichever job carries it. "
        "Ignored when batch_id is omitted.",
    ),
    dataset_id: str | None = Form(
        None,
        description="Saved dataset (spec 007) this job was submitted from, if any. "
        "Purely informational -- not validated against /api/v1/datasets.",
    ),
    storage: StorageBackend = Depends(get_storage),
    db: Session = Depends(get_db),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> JobResponse:
    """Submit a video processing job (see endpoint description for details)."""
    try:
        # Parse configuration if provided
        parsed_config = None
        if config:
            try:
                parsed_config = json.loads(config)
            except json.JSONDecodeError as e:
                raise InvalidRequestException(
                    message="Invalid JSON configuration",
                    hint="Check JSON syntax for missing brackets, quotes, or commas",
                ) from e

        # Parse selected pipelines if provided
        parsed_pipelines = None
        if selected_pipelines:
            parsed_pipelines = [
                p.strip() for p in selected_pipelines.split(",") if p.strip()
            ]

        validate_pipeline_selection(parsed_pipelines, parsed_config)

        # Save uploaded video to temporary file first.
        # NOTE: In some ASGI stacks the underlying UploadFile file pointer may be
        # positioned at EOF after request parsing. Always seek to start.
        temp_dir = tempfile.mkdtemp()
        filename = video.filename or "video"
        temp_video_path = os.path.join(temp_dir, filename)

        try:
            await video.seek(0)
            with open(temp_video_path, "wb") as f:
                while True:
                    chunk = await video.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)

            # Extract video metadata from temp file
            video_filename, video_size_bytes, video_duration_seconds = (
                extract_video_metadata(temp_video_path)
            )

            # Create BatchJob instance to get job_id
            batch_job = BatchJob(
                video_path=Path(temp_video_path),  # Temporary, will be updated
                config=parsed_config or {},
                status=JobStatus.PENDING,
                selected_pipelines=parsed_pipelines,
                batch_id=batch_id,
                batch_name=batch_name if batch_id else None,
                dataset_id=dataset_id,
            )

            # Before the copy is stored, so an unwritable results folder
            # refuses the job (FR-026). The copy stays in internal storage;
            # only results go to the results folder (FR-020).
            def new_run() -> RunFolder:
                return RunFolder.create(
                    run_name(batch_name=batch_job.batch_name, video=Path(filename)),
                    batch_id=batch_id,
                    pipelines=parsed_pipelines,
                    config=parsed_config,
                )

            run = RunFolder.for_batch(batch_id, new_run) if batch_id else new_run()
            run.add_video(
                batch_job,
                Path(filename),
                uploaded_name=filename,
                size_bytes=video_size_bytes,
            )

            # Use StorageProvider to save the file
            provider = get_storage_provider()

            with open(temp_video_path, "rb") as upload:
                provider.save_file(batch_job.job_id, filename, upload)

            # Update job to use persistent path
            batch_job.storage_path = provider.get_absolute_path(batch_job.job_id, "")
            batch_job.video_path = provider.get_absolute_path(
                batch_job.job_id, filename
            )

        finally:
            # Clean up temporary directory
            try:
                shutil.rmtree(temp_dir)
            except Exception as cleanup_error:
                logger.warning(
                    f"Failed to cleanup temp directory {temp_dir}: {cleanup_error}"
                )

        # Save job to database
        storage.save_job_metadata(batch_job)

        # Spec 007 FR-010: record that this dataset was just used. Best-effort
        # and non-blocking -- an unknown/stale dataset_id is silently a no-op
        # (dataset_id is informational metadata, not a validated reference).
        if dataset_id:
            try:
                SavedDatasetCRUD.touch_last_used(db, dataset_id)
            except Exception as e:
                logger.debug(
                    f"Could not touch last_used_at for dataset {dataset_id}: {e}"
                )
        record_run_settings(db, user, batch_job)

        queue_position: int | None = None
        if batch_job.status == JobStatus.PENDING:
            try:
                pending_ids = storage.list_jobs(status_filter=JobStatus.PENDING.value)
                queue_position = next(
                    (
                        idx + 1
                        for idx, pending_job_id in enumerate(pending_ids)
                        if pending_job_id == batch_job.job_id
                    ),
                    None,
                )
            except Exception as e:
                logger.debug(
                    f"Could not compute queue_position for {batch_job.job_id}: {e}"
                )

        return JobResponse(
            id=batch_job.job_id,
            status=batch_job.status.value,
            video_path=str(batch_job.video_path),
            video_filename=video_filename,
            video_size_bytes=video_size_bytes,
            video_duration_seconds=video_duration_seconds,
            config=batch_job.config,
            selected_pipelines=batch_job.selected_pipelines,
            created_at=batch_job.created_at,
            completed_at=batch_job.completed_at,
            result_path=None,
            storage_path=str(batch_job.storage_path)
            if batch_job.storage_path
            else None,
            queue_position=queue_position,
            progress_percentage=batch_job.progress_percentage,
            batch_id=batch_job.batch_id,
            batch_name=batch_job.batch_name,
            dataset_id=batch_job.dataset_id,
            rerun_of=batch_job.rerun_of,
            **location_fields(batch_job),
            warnings=deprecation_warnings(batch_job.selected_pipelines),
        )

    except (
        InvalidRequestException,
        InvalidConfigException,
        APIError,
        PipelineRemovedException,
        PipelineUnavailableException,
        ResultsFolderError,
    ):
        # Let validation errors and other custom exceptions propagate
        raise
    except Exception as e:
        # The hint below sends people to the logs, so the traceback has to be
        # there: this handler used to discard it, leaving a bare 500 and nothing
        # to debug (GitHub issue #1). The exception type and message also go in
        # the response, for users who can't read the server's logs.
        logger.exception("Job submission failed")
        raise APIError(
            status_code=500,
            code="JOB_SUBMIT_FAILED",
            message=f"Failed to submit job: {type(e).__name__}: {e}",
            hint="The server log has the full traceback.",
        ) from e


@router.get("/{job_id}/", include_in_schema=False)
@router.get(
    "/{job_id}",
    response_model=JobResponse,
    summary="Get Job Status",
    description="""
Retrieve the current status and details of a specific video processing job.

Use this endpoint to poll job status during processing. The status field indicates
the current state of the job: pending, running, completed, failed, or cancelled.

**Status Values**:
- `pending`: Job queued, not yet started
- `running`: Job currently processing
- `completed`: Job finished successfully, results available
- `failed`: Job encountered an error (see error_message)
- `cancelled`: Job was cancelled by user request

**curl Example**:
```bash
curl -X GET "http://localhost:18011/api/v1/jobs/abc123-def456" \\
  -H "Authorization: Bearer YOUR_API_KEY"
```

**Success Response** (200 OK - Running Job):
```json
{
  "id": "abc123-def456",
  "status": "running",
  "video_path": "/tmp/uploads/video.mp4",
  "config": {"person_tracking": {"confidence_threshold": 0.7}},
  "selected_pipelines": ["person_tracking", "face_recognition"],
  "created_at": "2025-10-22T10:00:00Z",
  "completed_at": null,
  "error_message": null,
  "result_path": null,
  "storage_path": "/storage/jobs/abc123-def456"
}
```

**Success Response** (200 OK - Completed Job):
```json
{
  "id": "abc123-def456",
  "status": "completed",
  "video_path": "/tmp/uploads/video.mp4",
  "config": {"person_tracking": {"confidence_threshold": 0.7}},
  "selected_pipelines": ["person_tracking"],
  "created_at": "2025-10-22T10:00:00Z",
  "completed_at": "2025-10-22T10:05:23Z",
  "error_message": null,
  "result_path": "/storage/jobs/abc123-def456/results",
  "storage_path": "/storage/jobs/abc123-def456"
}
```

**Error Response** (404 Not Found):
```json
{
  "error": {
    "code": "JOB_NOT_FOUND",
    "message": "Job abc123-invalid not found",
    "detail": {"job_id": "abc123-invalid"},
    "hint": "Check job ID or use GET /api/v1/jobs to list all jobs",
    "timestamp": "2025-10-22T10:30:00Z"
  }
}
```

**Error Response** (401 Unauthorized):
```json
{
  "error": {
    "code": "UNAUTHORIZED",
    "message": "Invalid or missing API key",
    "hint": "Include valid API key in Authorization header",
    "timestamp": "2025-10-22T10:30:00Z"
  }
}
```
""",
)
async def get_job_status(
    job_id: str,
    storage: StorageBackend = Depends(get_storage),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> JobResponse:
    """Get job status and details (see endpoint description for details)."""
    try:
        # Load job from database
        job = storage.load_job_metadata(job_id)
        if not job:
            raise JobNotFoundException(
                job_id=job_id,
                hint="Check job ID or use GET /api/v1/jobs to list all jobs",
            )

        queue_position: int | None = None
        if job.status == JobStatus.PENDING:
            try:
                pending_ids = storage.list_jobs(status_filter=JobStatus.PENDING.value)
                queue_position = next(
                    (
                        idx + 1
                        for idx, pending_job_id in enumerate(pending_ids)
                        if pending_job_id == job.job_id
                    ),
                    None,
                )
            except Exception as e:
                logger.debug(f"Could not compute queue_position for {job.job_id}: {e}")

        # Extract video metadata if available
        video_filename, video_size_bytes, video_duration_seconds = (
            extract_video_metadata(job.video_path)
        )

        return JobResponse(
            id=job.job_id,
            status=job.status.value,
            video_path=str(job.video_path) if job.video_path else None,
            video_filename=video_filename,
            video_size_bytes=video_size_bytes,
            video_duration_seconds=video_duration_seconds,
            config=job.config,
            selected_pipelines=job.selected_pipelines,
            created_at=job.created_at,
            completed_at=job.completed_at,
            error_message=job.error_message,
            result_path=getattr(job, "result_path", None),
            storage_path=str(job.storage_path) if job.storage_path else None,
            queue_position=queue_position,
            progress_percentage=job.progress_percentage,
            batch_id=job.batch_id,
            batch_name=job.batch_name,
            dataset_id=job.dataset_id,
            rerun_of=job.rerun_of,
            **location_fields(job),
            reruns=storage.list_reruns(job.job_id),
        )

    except FileNotFoundError as e:
        # Message must include exact substring expected by tests: "Job not found"
        raise JobNotFoundException(
            job_id=job_id,
            hint="Check job ID or use GET /api/v1/jobs to list all jobs",
        ) from e
    except (
        JobNotFoundException,
        InvalidRequestException,
        InvalidConfigException,
        JobAlreadyCompletedException,
        APIError,
    ):
        raise
    except Exception as e:
        raise APIError(
            status_code=500,
            code="JOB_STATUS_FAILED",
            message="Failed to get job status",
            hint="Check server logs",
        ) from e


@router.get("", include_in_schema=False)
@router.get(
    "/",
    response_model=JobListResponse,
    summary="List Processing Jobs",
    description="""
List all video processing jobs with pagination and optional status filtering.

Returns a paginated list of jobs with their current status, configuration, and metadata.
Use this endpoint to monitor multiple jobs or filter by status.

**Status Values**: pending, running, completed, failed, cancelled

**curl Example - List All Jobs**:
```bash
curl -X GET "http://localhost:18011/api/v1/jobs/" \\
  -H "Authorization: Bearer YOUR_API_KEY"
```

**curl Example - Filter by Status**:
```bash
curl -X GET "http://localhost:18011/api/v1/jobs/?status_filter=completed" \\
  -H "Authorization: Bearer YOUR_API_KEY"
```

**curl Example - Pagination**:
```bash
curl -X GET "http://localhost:18011/api/v1/jobs/?page=2&per_page=20" \\
  -H "Authorization: Bearer YOUR_API_KEY"
```

**Success Response** (200 OK):
```json
{
  "jobs": [
    {
      "id": "abc123-def456",
      "status": "completed",
      "video_path": "/tmp/uploads/video1.mp4",
      "config": {"person_tracking": {"confidence_threshold": 0.7}},
      "selected_pipelines": ["person_tracking"],
      "created_at": "2025-10-22T10:00:00Z",
      "completed_at": "2025-10-22T10:05:23Z",
      "error_message": null,
      "result_path": "/storage/jobs/abc123-def456/results",
      "storage_path": "/storage/jobs/abc123-def456"
    },
    {
      "id": "xyz789-uvw012",
      "status": "running",
      "video_path": "/tmp/uploads/video2.mp4",
      "config": null,
      "selected_pipelines": ["face_recognition"],
      "created_at": "2025-10-22T10:10:00Z",
      "completed_at": null,
      "error_message": null,
      "result_path": null,
      "storage_path": "/storage/jobs/xyz789-uvw012"
    }
  ],
  "total": 2,
  "page": 1,
  "per_page": 10
}
```

**Error Response** (401 Unauthorized):
```json
{
  "error": {
    "code": "UNAUTHORIZED",
    "message": "Invalid or missing API key",
    "hint": "Include valid API key in Authorization header",
    "timestamp": "2025-10-22T10:30:00Z"
  }
}
```
""",
)
async def list_jobs(
    page: int = 1,
    per_page: int = 10,
    status_filter: str | None = None,
    batch_id: str | None = None,
    unbatched_only: bool = False,
    storage: StorageBackend = Depends(get_storage),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> JobListResponse:
    """List jobs with pagination and filtering (see endpoint description for details)."""
    try:
        pending_positions: dict[str, int] = {}
        if status_filter is None or status_filter == JobStatus.PENDING.value:
            pending_ids = storage.list_jobs(status_filter=JobStatus.PENDING.value)
            pending_positions = {
                pending_job_id: idx + 1
                for idx, pending_job_id in enumerate(pending_ids)
            }

        # Get job IDs from storage
        all_job_ids = storage.list_jobs(status_filter=status_filter)

        # Narrow to one submission batch (spec 008) if asked, or to jobs in no
        # batch at all. Intersecting id lists rather than pushing the filter
        # into list_jobs() keeps the status filter and the FIFO ordering it
        # already applies intact, and works identically on both storage
        # backends. `batch_id` wins if both are somehow given: asking for a
        # named batch is more specific than asking for none.
        if batch_id is not None:
            in_batch = set(storage.list_jobs_by_batch(batch_id))
            all_job_ids = [job_id for job_id in all_job_ids if job_id in in_batch]
        elif unbatched_only:
            unbatched = set(storage.list_unbatched_jobs())
            all_job_ids = [job_id for job_id in all_job_ids if job_id in unbatched]

        # Apply pagination
        total = len(all_job_ids)
        start_idx = (page - 1) * per_page
        end_idx = start_idx + per_page
        page_job_ids = all_job_ids[start_idx:end_idx]

        # Load job details for this page; be defensive so a single bad job doesn't break the whole list
        job_responses = []
        for job_id in page_job_ids:
            try:
                job = storage.load_job_metadata(job_id)
                if not job:
                    continue

                # Extract video metadata
                (
                    video_filename,
                    video_size_bytes,
                    video_duration_seconds,
                ) = extract_video_metadata(job.video_path)

                job_responses.append(
                    JobResponse(
                        id=job.job_id,
                        status=job.status.value,
                        video_path=str(job.video_path) if job.video_path else None,
                        video_filename=video_filename,
                        video_size_bytes=video_size_bytes,
                        video_duration_seconds=video_duration_seconds,
                        config=job.config,
                        selected_pipelines=job.selected_pipelines,
                        created_at=job.created_at,
                        completed_at=job.completed_at,
                        error_message=job.error_message,
                        result_path=getattr(job, "result_path", None),
                        storage_path=str(job.storage_path)
                        if job.storage_path
                        else None,
                        queue_position=pending_positions.get(job.job_id)
                        if job.status == JobStatus.PENDING
                        else None,
                        progress_percentage=job.progress_percentage,
                        batch_id=job.batch_id,
                        batch_name=job.batch_name,
                        dataset_id=job.dataset_id,
                        rerun_of=job.rerun_of,
                        **location_fields(job),
                    )
                )
            except FileNotFoundError:
                # Skip jobs that can't be loaded (shouldn't happen but be defensive)
                logger.warning(
                    f"[WARNING] Job {job_id} listed but not found when loading details; skipping"
                )
                continue
            except Exception as e:
                # Log the problematic job and continue with others. Avoid returning 500 for a single bad entry.
                logger.error(
                    f"[ERROR] Failed to load job {job_id} while listing jobs: {e}"
                )
                continue

        return JobListResponse(
            jobs=job_responses, total=total, page=page, per_page=per_page
        )

    except Exception as e:
        raise APIError(
            status_code=500,
            code="JOB_LIST_FAILED",
            message=f"Failed to list jobs: {e!s}",
            hint="Check server logs for details",
        ) from e


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def cancel_job(
    job_id: str,
    storage: StorageBackend = Depends(get_storage),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> None:
    """Cancel/delete a job.

    Args:
        job_id: Job ID to cancel
    """
    try:
        # Check if job exists
        try:
            # Ensure job exists (we don't need the object here)
            storage.load_job_metadata(job_id)
        except FileNotFoundError as e:
            raise JobNotFoundException(
                job_id=job_id,
                hint="Check job ID or use GET /api/v1/jobs to list all jobs",
            ) from e

        # TODO: Implement proper job cancellation logic
        # For now, allow deletion of any job
        storage.delete_job(job_id)

        return

    except (JobNotFoundException, APIError):
        raise
    except Exception as e:
        raise APIError(
            status_code=500,
            code="JOB_DELETE_FAILED",
            message=f"Failed to cancel job: {e!s}",
            hint="Check server logs for details",
        ) from e


@router.post(
    "/{job_id}/cancel",
    response_model=JobResponse,
    summary="Cancel Job",
    description="""
Cancel a running or pending video processing job.

Attempts to gracefully stop job execution. Jobs that are already completed, failed,
or previously cancelled return their current status (idempotent operation).

**Cancellation Behavior**:
- `pending` jobs: Removed from queue, never started
- `running` jobs: Interrupted, partial results may be available
- `completed/failed` jobs: Cannot be cancelled (returns 409 error)
- `cancelled` jobs: Returns current state (idempotent)

**curl Example**:
```bash
curl -X POST "http://localhost:18011/api/v1/jobs/abc123-def456/cancel" \\
  -H "Authorization: Bearer YOUR_API_KEY"
```

**Success Response** (200 OK - Job Cancelled):
```json
{
  "id": "abc123-def456",
  "status": "cancelled",
  "video_path": "/tmp/uploads/video.mp4",
  "config": {"person_tracking": {"confidence_threshold": 0.7}},
  "selected_pipelines": ["person_tracking"],
  "created_at": "2025-10-22T10:00:00Z",
  "completed_at": "2025-10-22T10:02:15Z",
  "error_message": "Job cancelled by user request",
  "result_path": null,
  "storage_path": "/storage/jobs/abc123-def456"
}
```

**Error Response** (404 Not Found):
```json
{
  "error": {
    "code": "JOB_NOT_FOUND",
    "message": "Job abc123-invalid not found",
    "detail": {"job_id": "abc123-invalid"},
    "hint": "Check job ID or use GET /api/v1/jobs to list all jobs",
    "timestamp": "2025-10-22T10:30:00Z"
  }
}
```

**Error Response** (409 Conflict - Already Completed):
```json
{
  "error": {
    "code": "JOB_ALREADY_COMPLETED",
    "message": "Job abc123-def456 is already completed (status: completed)",
    "detail": {"job_id": "abc123-def456", "status": "completed"},
    "hint": "Cannot cancel a job that has already finished",
    "timestamp": "2025-10-22T10:30:00Z"
  }
}
```
""",
)
async def cancel_job_endpoint(
    job_id: str,
    storage: StorageBackend = Depends(get_storage),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> JobResponse:
    """Cancel a running or pending job (see endpoint description for details)."""
    try:
        job_data = cancel_job_by_id(job_id, storage)

        video_filename, video_size_bytes, video_duration_seconds = (
            extract_video_metadata(job_data.video_path)
        )

        return JobResponse(
            id=str(job_id),
            status=JobStatus.CANCELLED.value,
            video_path=str(job_data.video_path) if job_data.video_path else None,
            video_filename=video_filename,
            video_size_bytes=video_size_bytes,
            video_duration_seconds=video_duration_seconds,
            config=job_data.config,
            selected_pipelines=job_data.selected_pipelines,
            created_at=job_data.created_at if job_data.created_at else None,
            completed_at=job_data.completed_at if job_data.completed_at else None,
            error_message=job_data.error_message,
            result_path=None,  # BatchJob doesn't have result_path
            storage_path=str(job_data.storage_path) if job_data.storage_path else None,
            progress_percentage=job_data.progress_percentage,
            batch_id=job_data.batch_id,
            batch_name=job_data.batch_name,
            dataset_id=job_data.dataset_id,
            rerun_of=job_data.rerun_of,
            **location_fields(job_data),
        )

    except (JobNotFoundException, JobAlreadyCompletedException, APIError):
        raise
    except Exception as e:
        logger.error(f"[ERROR] Failed to cancel job {job_id}: {e}", exc_info=True)
        raise APIError(
            status_code=500,
            code="JOB_CANCEL_FAILED",
            message=f"Failed to cancel job: {e!s}",
            hint="Check server logs for details",
        ) from e


def cancel_job_by_id(job_id: str, storage: StorageBackend) -> BatchJob:
    """Move one job to CANCELLED, idempotently.

    Named for the job id rather than matching `retry_job` below because the
    DELETE handler above already holds the name `cancel_job`, and its
    generated operationId is baked into published API types -- renaming that
    one to free up the name would churn every client generated from the spec.

    Shared by the single-job cancel endpoint above and spec 008's batch-cancel
    (`api/v1/batches.py`), which catches `JobAlreadyCompletedException` per job
    to record a skip reason rather than aborting the whole batch -- mirroring
    how `retry_job` below is shared with batch-retry.

    A job already in CANCELLED is returned unchanged rather than raising, so a
    repeated cancel (or a cancel-all over a batch that is already partly
    cancelled) is a no-op rather than an error.

    Raises:
        JobNotFoundException: no job with this id.
        JobAlreadyCompletedException: job already finished (completed/failed),
            so there is nothing left to cancel.
    """
    try:
        job_data = storage.load_job_metadata(job_id)
        if not job_data:
            raise FileNotFoundError()
    except FileNotFoundError as e:
        raise JobNotFoundException(
            job_id=job_id,
            hint="Check job ID or use GET /api/v1/jobs to list all jobs",
        ) from e

    current_status = job_data.status

    if current_status == JobStatus.CANCELLED:
        logger.info(f"[CANCEL] Job {job_id} already cancelled (idempotent)")
        return job_data

    if current_status in (JobStatus.COMPLETED, JobStatus.FAILED):
        raise JobAlreadyCompletedException(
            job_id=job_id,
            status=current_status.value,
        )

    logger.info(f"[CANCEL] Cancelling job {job_id} (current status: {current_status})")

    job_data.status = JobStatus.CANCELLED
    job_data.error_message = "Job cancelled by user request"
    if job_data.completed_at is None:
        job_data.completed_at = datetime.now()

    storage.save_job_metadata(job_data)
    logger.info(f"[OK] Job {job_id} cancelled successfully")
    return job_data


def retry_job(job_id: str, storage: StorageBackend) -> BatchJob:
    """Reset one job back to PENDING for retry (spec 006 semantics).

    Shared by the single-job retry endpoint below and spec 008's batch-retry
    (`api/v1/batches.py`), which catches `JobNotRetryableException` per job
    to record a skip reason rather than aborting the whole batch (FR-005).

    Raises:
        JobNotFoundException: no job with this id.
        JobNotRetryableException: job isn't in a retryable terminal state, or
            its original video is no longer available in storage.
    """
    try:
        job_data = storage.load_job_metadata(job_id)
        if not job_data:
            raise FileNotFoundError()
    except FileNotFoundError as e:
        raise JobNotFoundException(
            job_id=job_id,
            hint="Check job ID or use GET /api/v1/jobs to list all jobs",
        ) from e

    if job_data.status not in (JobStatus.FAILED, JobStatus.CANCELLED):
        raise JobNotRetryableException(
            job_id=job_id,
            reason=f"job is in '{job_data.status.value}' state, not a retryable "
            "terminal state (failed/cancelled)",
            status=job_data.status.value,
        )

    if job_data.video_path is None or not job_data.video_path.exists():
        raise JobNotRetryableException(
            job_id=job_id,
            reason="the job's original video file is no longer available in storage",
        )

    logger.info(f"[RETRY] Retrying job {job_id} (previous status: {job_data.status})")

    # A retry reruns the same job in its own video folder. What's there is the
    # failed attempt's partial output, never another run's results.
    if run_folder_of(job_data) is not None:
        for leftover in Path(str(job_data.output_dir)).iterdir():
            if leftover.is_file():
                leftover.unlink(missing_ok=True)
            else:
                shutil.rmtree(leftover, ignore_errors=True)

    job_data.status = JobStatus.PENDING
    job_data.retry_count += 1
    job_data.error_message = None
    job_data.started_at = None
    job_data.completed_at = None
    job_data.progress_percentage = 0.0
    job_data.pipeline_results = {}

    storage.save_job_metadata(job_data)
    return job_data


@router.post(
    "/{job_id}/retry",
    response_model=JobResponse,
    summary="Retry Job",
    description="""
Retry a job that is in a failed or cancelled terminal state (spec 006 FR-004).

Reuses the job's originally stored video file and configuration — no re-upload needed.
Resets the job to `pending`; the server's background job processor picks it up on its
next poll cycle, same as a freshly submitted job.

**Retry Behavior**:
- `failed`/`cancelled` jobs: reset to `pending`, retry_count incremented, reprocessed
- `pending`/`running` jobs: rejected (409) — not yet in a retryable terminal state
- `completed` jobs: rejected (409) — nothing to retry
- Job whose original video file no longer exists in storage: rejected (409)

**curl Example**:
```bash
curl -X POST "http://localhost:18011/api/v1/jobs/abc123-def456/retry" \\
  -H "Authorization: Bearer YOUR_API_KEY"
```
""",
)
async def retry_job_endpoint(
    job_id: str,
    storage: StorageBackend = Depends(get_storage),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> JobResponse:
    """Retry a failed or cancelled job using its stored video and config."""
    try:
        job_data = retry_job(job_id, storage)

        video_filename, video_size_bytes, video_duration_seconds = (
            extract_video_metadata(job_data.video_path)
        )

        return JobResponse(
            id=str(job_id),
            status=JobStatus.PENDING.value,
            video_path=str(job_data.video_path) if job_data.video_path else None,
            video_filename=video_filename,
            video_size_bytes=video_size_bytes,
            video_duration_seconds=video_duration_seconds,
            config=job_data.config,
            selected_pipelines=job_data.selected_pipelines,
            created_at=job_data.created_at if job_data.created_at else None,
            completed_at=None,
            error_message=None,
            result_path=None,
            storage_path=str(job_data.storage_path) if job_data.storage_path else None,
            progress_percentage=job_data.progress_percentage,
            batch_id=job_data.batch_id,
            batch_name=job_data.batch_name,
            dataset_id=job_data.dataset_id,
            rerun_of=job_data.rerun_of,
            **location_fields(job_data),
        )

    except (JobNotFoundException, JobNotRetryableException, APIError):
        raise
    except Exception as e:
        logger.error(f"[ERROR] Failed to retry job {job_id}: {e}", exc_info=True)
        raise APIError(
            status_code=500,
            code="JOB_RETRY_FAILED",
            message=f"Failed to retry job: {e!s}",
            hint="Check server logs for details",
        ) from e


class RerunRequest(BaseModel):
    """Body for running a job (or batch) again. Omitted fields keep the
    original's; given ones replace it (spec 019's "Edit and run again")."""

    selected_pipelines: list[str] | None = None
    config: dict[str, Any] | None = None
    name: str | None = Field(
        None,
        description="The new run's name, as given; omitted, the original's "
        'with " (rerun)"',
    )


class RerunNotPossibleException(APIError):
    def __init__(self, job_id: str, code: str, reason: str, hint: str):
        super().__init__(
            status_code=409,
            code=code,
            message=f"Cannot run job {job_id} again: {reason}",
            hint=hint,
        )


def create_rerun(
    original: BatchJob,
    storage: StorageBackend,
    request: RerunRequest | None = None,
    batch_id: str | None = None,
    batch_name: str | None = None,
    video: Path | None = None,
) -> BatchJob:
    """A new pending job that runs `original` again, linked by `rerun_of`.

    `video` is where the original's video is now, when it has moved (spec 022).

    The original is not changed. A video stored in the original's folder (an
    upload) is hard-linked, or copied where linking fails, into the new job's
    folder so deleting either job can't break the other; one outside it (a
    server-folder ingest) is used in place, as ingest does.
    """
    finished = (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)
    if original.status not in finished:
        raise RerunNotPossibleException(
            original.job_id,
            "JOB_NOT_FINISHED",
            f"it is {original.status.value}",
            "Wait for it to finish, or cancel it first.",
        )
    if video is None:
        video = Path(original.video_path) if original.video_path else None
    if video is None or not video.is_file():
        raise RerunNotPossibleException(
            original.job_id,
            "RERUN_VIDEO_MISSING",
            rerun_video_missing(video),
            "Choose the folder it is in now, or choose the video again.",
        )

    request = request or RerunRequest()
    pipelines = (
        request.selected_pipelines
        if request.selected_pipelines is not None
        else original.selected_pipelines
    )
    config = request.config if request.config is not None else original.config
    validate_pipeline_selection(pipelines, config)

    return job_from_stored_video(
        original,
        storage,
        pipelines,
        config,
        batch_id=batch_id or str(uuid.uuid4()),
        batch_name=request.name or batch_name or original.batch_name,
        dataset_id=original.dataset_id,
        rerun_of=original.job_id,
        video=video,
        named=bool(request.name),
    )


def job_from_stored_video(
    original: BatchJob,
    storage: StorageBackend,
    pipelines: list[str] | None,
    config: dict[str, Any] | None,
    *,
    batch_id: str,
    batch_name: str | None,
    dataset_id: str | None,
    rerun_of: str | None = None,
    video: Path | None = None,
    named: bool = False,
) -> BatchJob:
    """A new pending job on the video `original` has stored, with these settings.

    A rerun's run is "<name> (rerun)" unless the user `named` it.

    A video stored in the original's folder (an upload) is hard-linked, or
    copied where linking fails, into the new job's folder so deleting either
    job can't break the other; one outside it (a server-folder ingest) is used
    in place, as ingest does. The caller checks the video exists.
    """
    video = video or Path(str(original.video_path))
    job = BatchJob(
        config=config or {},
        status=JobStatus.PENDING,
        selected_pipelines=pipelines,
        batch_id=batch_id,
        batch_name=batch_name,
        dataset_id=dataset_id,
        rerun_of=rerun_of,
    )
    original_folder = Path(original.storage_path) if original.storage_path else None
    stored_copy = original_folder is not None and video.resolve().is_relative_to(
        original_folder.resolve()
    )
    name = run_name(batch_name=batch_name, video=video)
    if rerun_of and not named and not name.endswith("(rerun)"):
        name = f"{name} (rerun)"
    run = RunFolder.for_batch(
        batch_id,
        lambda: RunFolder.create(
            name, batch_id=batch_id, pipelines=pipelines, config=config
        ),
    )
    run.add_video(job, video, uploaded_name=video.name if stored_copy else None)

    provider = get_storage_provider()
    provider.create_job_dir(job.job_id)
    job.storage_path = provider.get_absolute_path(job.job_id, "")
    if stored_copy:
        target = Path(job.storage_path) / video.name
        try:
            os.link(video, target)
        except OSError:
            shutil.copy2(video, target)
        job.video_path = target
    else:
        job.video_path = video
    storage.save_job_metadata(job)
    return job


@router.post(
    "/{job_id}/rerun",
    response_model=JobResponse,
    status_code=201,
    summary="Run a job again",
    description="""
Creates a new job with the same video, pipelines and settings as a finished job
(completed, failed or cancelled), linked to it by `rerun_of`. The original and
its results are not changed. Pass `selected_pipelines` and/or `config` to change
them for the new job ("Edit and run again"). Unlike `/retry`, which resets a
failed job in place, both runs are kept so they can be compared.

409 `JOB_NOT_FINISHED` while the job is running; 409 `RERUN_VIDEO_MISSING` when
its video is no longer stored.
""",
)
async def rerun_job_endpoint(
    job_id: str,
    request: RerunRequest | None = None,
    storage: StorageBackend = Depends(get_storage),
    db: Session = Depends(get_db),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> JobResponse:
    """Run a finished job again as a new, linked job."""
    original = storage.load_job_metadata(job_id)
    if original is None:
        raise JobNotFoundException(
            job_id=job_id,
            hint="Check job ID or use GET /api/v1/jobs to list all jobs",
        )
    job = create_rerun(original, storage, request)
    record_run_settings(db, user, job)
    video_filename, video_size_bytes, video_duration_seconds = extract_video_metadata(
        job.video_path
    )
    return JobResponse(
        id=job.job_id,
        status=job.status.value,
        video_path=str(job.video_path),
        video_filename=video_filename,
        video_size_bytes=video_size_bytes,
        video_duration_seconds=video_duration_seconds,
        config=job.config,
        selected_pipelines=job.selected_pipelines,
        created_at=job.created_at,
        storage_path=str(job.storage_path),
        batch_id=job.batch_id,
        batch_name=job.batch_name,
        dataset_id=job.dataset_id,
        rerun_of=job.rerun_of,
        **location_fields(job),
        warnings=deprecation_warnings(job.selected_pipelines),
    )


@router.get(
    "/{job_id}/results",
    response_model=JobResultsResponse,
    summary="Get Job Results",
    description="""
Retrieve detailed results for a completed video processing job.

Returns pipeline-specific outputs, annotation counts, processing times, and download URLs
for generated files. Only available after job completes successfully.

**Result Files**: each pipeline writes files to the job folder (e.g.
`<video>_person_tracking.json`, `<video>_speech_recognition.vtt`). `download_url` downloads a
pipeline's main file and `files` lists every file it wrote. Both are relative to the server.
`GET /api/v1/jobs/{job_id}/artifacts` downloads everything as one ZIP.

**curl Example**:
```bash
curl -X GET "http://localhost:18011/api/v1/jobs/abc123-def456/results" \\
  -H "Authorization: Bearer YOUR_API_KEY"
```

**Success Response** (200 OK):
```json
{
  "job_id": "abc123-def456",
  "status": "completed",
  "pipeline_results": {
    "person_tracking": {
      "pipeline_name": "person_tracking",
      "status": "completed",
      "start_time": "2025-10-22T10:00:05Z",
      "end_time": "2025-10-22T10:03:12Z",
      "processing_time": 187.3,
      "annotation_count": 1245,
      "output_file": "database:/annotations/abc123-def456/person_tracking",
      "download_url": "/api/v1/jobs/abc123-def456/results/files/person_tracking",
      "files": [
        {
          "name": "clip_person_tracking.json",
          "download_url": "/api/v1/jobs/abc123-def456/results/files/person_tracking?name=clip_person_tracking.json"
        },
        {
          "name": "clip_person_tracks.json",
          "download_url": "/api/v1/jobs/abc123-def456/results/files/person_tracking?name=clip_person_tracks.json"
        }
      ],
      "error_message": null
    },
    "speech_recognition": {
      "pipeline_name": "speech_recognition",
      "status": "failed",
      "start_time": "2025-10-22T10:03:15Z",
      "end_time": "2025-10-22T10:03:20Z",
      "processing_time": null,
      "annotation_count": null,
      "output_file": null,
      "download_url": null,
      "files": [],
      "error_message": "No audio could be extracted from clip.mp4: ..."
    }
  },
  "created_at": "2025-10-22T10:00:00Z",
  "completed_at": "2025-10-22T10:05:23Z",
  "result_path": "/storage/jobs/abc123-def456/results"
}
```

**Error Response** (404 Not Found):
```json
{
  "error": {
    "code": "JOB_NOT_FOUND",
    "message": "Job abc123-invalid not found",
    "detail": {"job_id": "abc123-invalid"},
    "hint": "Check job ID or use GET /api/v1/jobs to list all jobs",
    "timestamp": "2025-10-22T10:30:00Z"
  }
}
```

**Note**: For jobs still in progress, use GET /jobs/{job_id} to check status first.
""",
)
async def get_job_results(
    job_id: str,
    storage: StorageBackend = Depends(get_storage),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> JobResultsResponse:
    """Get detailed results for a completed job (see endpoint description for details)."""
    try:
        # Load job from database
        job = storage.load_job_metadata(job_id)

        # Check if job exists
        if not job:
            raise JobNotFoundException(
                job_id=job_id,
                hint="Check job ID or use GET /api/v1/jobs to list all jobs",
            )

        # Convert pipeline results to response format
        pipeline_results = {}
        for name, result in job.pipeline_results.items():
            pipeline_results[name] = PipelineResultResponse(
                pipeline_name=result.pipeline_name,
                status=result.status.value,
                start_time=result.start_time,
                end_time=result.end_time,
                processing_time=result.processing_time,
                annotation_count=result.annotation_count,
                output_file=str(result.output_file) if result.output_file else None,
                error_message=result.error_message,
                provenance=result.provenance,
            )

        # Relative URLs: the client prepends the server origin. Advertised only
        # for files that exist, so a listed URL always downloads.
        for name, result in pipeline_results.items():
            url = f"/api/v1/jobs/{job.job_id}/results/files/{name}"
            files = pipeline_result_files(job, name)
            if files:
                result.download_url = url
                result.files = [
                    ResultFileResponse(name=f.name, download_url=f"{url}?name={f.name}")
                    for f in files
                ]

        return JobResultsResponse(
            job_id=job.job_id,
            status=job.status.value,
            pipeline_results=pipeline_results,
            created_at=job.created_at,
            completed_at=job.completed_at,
            result_path=getattr(job, "result_path", None),
            error_message=job.error_message,  # Include job-level error for failed jobs
        )

    except (JobNotFoundException, APIError):
        raise
    except FileNotFoundError as e:
        raise JobNotFoundException(
            job_id=job_id,
            hint="Check job ID or use GET /api/v1/jobs to list all jobs",
        ) from e
    except Exception as e:
        raise APIError(
            status_code=500,
            code="JOB_RESULTS_FAILED",
            message=f"Failed to get job results: {e!s}",
            hint="Check server logs for details",
        ) from e


@router.get(
    "/{job_id}/video",
    summary="Stream a job's video",
    description="The video a job ran on, with range requests so a browser can seek "
    "(spec 021). 404 VIDEO_NOT_STORED when it is no longer on the server.",
)
async def get_job_video(
    job_id: str,
    storage: StorageBackend = Depends(get_storage),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> Any:
    job = storage.load_job_metadata(job_id)
    if job is None:
        raise JobNotFoundException(
            job_id=job_id,
            hint="Check job ID or use GET /api/v1/jobs to list all jobs",
        )
    video = Path(job.video_path) if job.video_path else None
    if video is None or not video.is_file():
        raise APIError(
            status_code=404,
            code="VIDEO_NOT_STORED",
            message=f"Job {job_id}'s video is no longer on the server",
        )
    media_type = mimetypes.guess_type(video.name)[0] or "application/octet-stream"
    return FileResponse(path=str(video), media_type=media_type, filename=video.name)


@router.get("/{job_id}/results/files/{pipeline_name}")
async def download_result_file(
    job_id: str,
    pipeline_name: str,
    name: str | None = None,
    storage: StorageBackend = Depends(get_storage),
    user: dict[str, Any] | None = Depends(validate_api_key),
) -> Any:
    """Download a file a pipeline wrote for a job.

    Args:
        job_id: Job ID
        pipeline_name: Name of pipeline to download results for
        name: Which of the pipeline's files (as listed in `files` by
            GET /jobs/{job_id}/results); default its main output

    Returns:
        File download response
    """
    try:
        # Load job from database
        job = storage.load_job_metadata(job_id)

        if not job:
            raise JobNotFoundException(
                job_id=job_id,
                hint="Check job ID or use GET /api/v1/jobs to list all jobs",
            )

        # Check if pipeline result exists
        if pipeline_name not in job.pipeline_results:
            raise InvalidRequestException(
                message=f"Pipeline '{pipeline_name}' results not found for job {job_id}",
                hint=f"Check pipeline name or use GET /api/v1/jobs/{job_id}/results to see available results",
            )

        files = pipeline_result_files(job, pipeline_name)
        if name is not None:
            files = [f for f in files if f.name == name]
        if not files:
            raise APIError(
                status_code=404,
                code="OUTPUT_FILE_MISSING",
                message=(
                    f"No output file{f' named {name!r}' if name else ''} for "
                    f"pipeline '{pipeline_name}' in job {job_id}"
                ),
                hint=(
                    f"GET /api/v1/jobs/{job_id}/results lists each pipeline's "
                    f"files; GET /api/v1/jobs/{job_id}/artifacts downloads them all"
                ),
            )

        return FileResponse(
            path=str(files[0]),
            filename=files[0].name,
            media_type="application/octet-stream",
        )

    except (JobNotFoundException, InvalidRequestException, APIError):
        raise
    except FileNotFoundError as e:
        raise JobNotFoundException(
            job_id=job_id,
            hint="Check job ID or use GET /api/v1/jobs to list all jobs",
        ) from e
    except Exception as e:
        raise APIError(
            status_code=500,
            code="DOWNLOAD_FAILED",
            message=f"Failed to download result file: {e!s}",
            hint="Check server logs for details",
        ) from e
