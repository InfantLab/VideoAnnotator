"""SQLite-based storage backend for VideoAnnotator.

This backend provides persistent storage using SQLite, perfect for individual researchers
who need zero-configuration local installations. The database file is created automatically
in the current directory and contains all job data, annotations, and processing results.

Key features:
- Zero configuration: Database auto-created on first use
- Single file: Easy backup, sharing, and archiving
- Cross-platform: Works identically on Windows, Mac, Linux
- Research-friendly: Database lives with video files in project directory
"""

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import desc, func
from sqlalchemy.exc import SQLAlchemyError

from .base import JobSummary, PipelineSummary, StorageBackend
from .models import (
    CURRENT_SCHEMA_VERSION,
    Annotation,
    Job,
    PipelineResult,
    SchemaVersion,
    create_database_engine,
    create_session_factory,
    initialize_database,
)
from .models import BatchReport as BatchReportModel

if TYPE_CHECKING:
    from videoannotator.batch.types import BatchJob, BatchReport


class SQLiteStorageBackend(StorageBackend):
    """SQLite-based storage backend for local research installations.

    This backend creates and manages a local SQLite database file that
    contains all job data, processing results, and annotations. Perfect
    for individual researchers who want zero-configuration operation.
    """

    def __init__(self, database_path: Path | None = None, echo: bool = False):
        """Initialize SQLite storage backend.

        Args:
            database_path: Path to SQLite database file.
                          Defaults to the configured database (database_location).
            echo: Whether to log SQL queries (useful for debugging)
        """
        if database_path is None:
            from videoannotator.database_location import (
                database_path as configured_path,
            )

            database_path = configured_path()

        self.database_path = Path(database_path)
        # Ensure parent directory exists (common in tests using TemporaryDirectory)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_url = f"sqlite:///{self.database_path}"

        # Create database engine
        self.engine = create_database_engine(self.database_url, echo=echo)

        # Under videoannotator.database, so these reach logs/ and stay out of
        # the terminal (logging_config).
        self.logger = logging.getLogger("videoannotator.database.sqlite")

        # Log database creation for first-time users
        database_exists = self.database_path.exists()
        if not database_exists:
            self.logger.info(
                f"[DATABASE] Creating new VideoAnnotator database: {self.database_path}"
            )
        else:
            self.logger.info(
                f"[DATABASE] Using existing database: {self.database_path}"
            )

        # Create session factory
        self.SessionLocal = create_session_factory(self.engine)

        # Initialize database (create tables if they don't exist)
        self._initialize_database()

    def close(self) -> None:
        """Dispose the SQLAlchemy engine, releasing all file handles.

        Must be called before the database file is deleted (required on Windows).
        """
        self.engine.dispose()

    def _initialize_database(self):
        """Initialize database schema and handle migrations."""
        try:
            # Create all tables
            initialize_database(self.engine)

            # 008: add batch_id/dataset_id to an already-existing jobs table --
            # create_all() above only creates missing tables, not missing
            # columns on ones that already exist.
            self._ensure_batch_columns()

            # Check/update schema version
            with self.SessionLocal() as session:
                schema_version = session.query(SchemaVersion).first()

                if not schema_version:
                    # First time setup
                    version_record = SchemaVersion(
                        version=CURRENT_SCHEMA_VERSION,
                        description="Initial database schema for VideoAnnotator v1.2.0",
                    )
                    session.add(version_record)
                    session.commit()
                    self.logger.info(
                        f"[DATABASE] Initialized schema version {CURRENT_SCHEMA_VERSION}"
                    )

                elif schema_version.version < CURRENT_SCHEMA_VERSION:
                    # Future: Handle schema migrations
                    self.logger.warning(
                        f"[DATABASE] Schema version {schema_version.version} < {CURRENT_SCHEMA_VERSION} - migrations needed"
                    )

        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to initialize database: {e}")
            raise

    def _ensure_batch_columns(self) -> None:
        """Add columns newer than an existing database: jobs.batch_id/
        batch_name/dataset_id (spec 008), pipeline_results.provenance (017)."""
        from sqlalchemy import text

        with self.engine.connect() as conn:
            result = conn.execute(text("PRAGMA table_info('jobs')"))
            existing_cols = {row[1] for row in result}
            for column, ddl in (
                ("batch_id", "VARCHAR"),
                ("batch_name", "VARCHAR"),
                ("dataset_id", "VARCHAR"),
                ("rerun_of", "VARCHAR"),
            ):
                if column in existing_cols:
                    continue
                self.logger.info(f"[MIGRATION] Adding jobs.{column} column")
                conn.execute(text(f"ALTER TABLE jobs ADD COLUMN {column} {ddl}"))
            # spec 017
            result = conn.execute(text("PRAGMA table_info('pipeline_results')"))
            if "provenance" not in {row[1] for row in result}:
                self.logger.info(
                    "[MIGRATION] Adding pipeline_results.provenance column"
                )
                conn.execute(
                    text("ALTER TABLE pipeline_results ADD COLUMN provenance JSON")
                )
            conn.execute(
                text("CREATE INDEX IF NOT EXISTS ix_jobs_batch_id ON jobs (batch_id)")
            )
            # Without these each job's load scans the whole table: 0.4 s a job
            # on a large database, three minutes to export a 390-video run
            # (UAT #74).
            for table in ("pipeline_results", "annotations"):
                conn.execute(
                    text(
                        f"CREATE INDEX IF NOT EXISTS ix_{table}_job_id "
                        f"ON {table} (job_id)"
                    )
                )
            # jobs_signature() runs on every Videos request; these let it read
            # small indexes, not every job's settings (UAT #73).
            for table, column in (
                ("jobs", "status"),
                ("jobs", "created_at"),
                ("jobs", "started_at"),
                ("jobs", "completed_at"),
                ("pipeline_results", "status"),
            ):
                conn.execute(
                    text(
                        f"CREATE INDEX IF NOT EXISTS ix_{table}_{column} "
                        f"ON {table} ({column})"
                    )
                )
            conn.commit()

    def _batch_job_to_db_job(self, batch_job: "BatchJob") -> Job:
        """Convert BatchJob to database Job model."""
        return Job(
            id=batch_job.job_id,
            video_path=str(batch_job.video_path) if batch_job.video_path else None,
            output_dir=str(batch_job.output_dir) if batch_job.output_dir else None,
            config=batch_job.config,
            status=batch_job.status.value,
            selected_pipelines=batch_job.selected_pipelines,
            created_at=batch_job.created_at,
            started_at=batch_job.started_at,
            completed_at=batch_job.completed_at,
            retry_count=batch_job.retry_count,
            error_message=batch_job.error_message,
            storage_path=str(batch_job.storage_path)
            if batch_job.storage_path
            else None,  # v1.3.0: Persistent job storage
            progress_percentage=round(batch_job.progress_percentage),
            batch_id=batch_job.batch_id,
            batch_name=batch_job.batch_name,
            dataset_id=batch_job.dataset_id,
            rerun_of=batch_job.rerun_of,
        )

    def _db_job_to_batch_job(self, db_job: Job) -> "BatchJob":
        """Convert database Job model to BatchJob."""
        from videoannotator.batch.types import BatchJob, JobStatus
        from videoannotator.batch.types import PipelineResult as BatchPipelineResult

        batch_job = BatchJob(
            job_id=db_job.id,
            video_path=Path(db_job.video_path) if db_job.video_path else None,
            output_dir=Path(db_job.output_dir) if db_job.output_dir else None,
            config=db_job.config or {},
            status=JobStatus(db_job.status),
            created_at=db_job.created_at,
            started_at=db_job.started_at,
            completed_at=db_job.completed_at,
            retry_count=db_job.retry_count,
            error_message=db_job.error_message,
            selected_pipelines=db_job.selected_pipelines,
            storage_path=Path(db_job.storage_path)
            if db_job.storage_path
            else None,  # v1.3.0: Persistent job storage
            progress_percentage=float(db_job.progress_percentage or 0),
            batch_id=db_job.batch_id,
            batch_name=db_job.batch_name,
            dataset_id=db_job.dataset_id,
            rerun_of=db_job.rerun_of,
        )

        # Load pipeline results
        for result in db_job.pipeline_results:
            pipeline_result = BatchPipelineResult(
                pipeline_name=result.pipeline_name,
                status=JobStatus(result.status),
                start_time=result.start_time,
                end_time=result.end_time,
                processing_time=result.processing_time / 1000.0
                if result.processing_time
                else None,  # Convert ms to seconds
                annotation_count=result.annotation_count,
                output_file=Path(result.output_file) if result.output_file else None,
                error_message=result.error_message,
                provenance=result.provenance,
            )
            batch_job.pipeline_results[result.pipeline_name] = pipeline_result

        return batch_job

    def save_job_metadata(self, job: "BatchJob") -> None:
        """Save job metadata to database."""
        try:
            with self.SessionLocal() as session:
                # Check if job exists
                existing = session.query(Job).filter_by(id=job.job_id).first()

                if existing:
                    # Update existing job
                    existing.status = job.status.value
                    existing.started_at = job.started_at
                    existing.completed_at = job.completed_at
                    existing.retry_count = job.retry_count
                    existing.error_message = job.error_message
                    existing.selected_pipelines = job.selected_pipelines
                    existing.config = job.config
                    existing.progress_percentage = round(job.progress_percentage)
                    existing.batch_id = job.batch_id
                    existing.dataset_id = job.dataset_id
                    existing.rerun_of = job.rerun_of
                    # v1.3.0: Update storage_path if present
                    if job.storage_path:
                        existing.storage_path = str(job.storage_path)

                    # Update pipeline results
                    # Delete old results and create new ones (simpler than complex updates)
                    session.query(PipelineResult).filter_by(job_id=job.job_id).delete()

                    for _name, result in job.pipeline_results.items():
                        db_result = PipelineResult(
                            job_id=job.job_id,
                            pipeline_name=result.pipeline_name,
                            status=result.status.value,
                            start_time=result.start_time,
                            end_time=result.end_time,
                            processing_time=int(result.processing_time * 1000)
                            if result.processing_time
                            else None,  # Convert to ms
                            annotation_count=result.annotation_count,
                            output_file=str(result.output_file)
                            if result.output_file
                            else None,
                            error_message=result.error_message,
                            provenance=result.provenance,
                        )
                        session.add(db_result)

                    self.logger.debug(f"[DATABASE] Updated job {job.job_id}")
                else:
                    # Create new job
                    db_job = self._batch_job_to_db_job(job)
                    session.add(db_job)

                    # Add pipeline results
                    for _name, result in job.pipeline_results.items():
                        db_result = PipelineResult(
                            job_id=job.job_id,
                            pipeline_name=result.pipeline_name,
                            status=result.status.value,
                            start_time=result.start_time,
                            end_time=result.end_time,
                            processing_time=int(result.processing_time * 1000)
                            if result.processing_time
                            else None,
                            annotation_count=result.annotation_count,
                            output_file=str(result.output_file)
                            if result.output_file
                            else None,
                            error_message=result.error_message,
                            provenance=result.provenance,
                        )
                        session.add(db_result)

                    self.logger.debug(f"[DATABASE] Created job {job.job_id}")

                session.commit()

        except SQLAlchemyError as e:
            self.logger.error(
                f"[ERROR] Failed to save job metadata for {job.job_id}: {e}"
            )
            raise

    def load_job_metadata(self, job_id: str) -> "BatchJob":
        """Load job metadata from database."""
        try:
            with self.SessionLocal() as session:
                db_job = session.query(Job).filter_by(id=job_id).first()
                if not db_job:
                    raise FileNotFoundError(f"Job {job_id} not found in database")

                return self._db_job_to_batch_job(db_job)

        except SQLAlchemyError as e:
            self.logger.error(
                f"[ERROR] Failed to load job metadata for {job_id}: {e}", exc_info=True
            )
            raise

    def save_annotations(
        self, job_id: str, pipeline: str, annotations: list[dict[str, Any]]
    ) -> str:
        """Save pipeline annotations to database."""
        try:
            with self.SessionLocal() as session:
                # Delete existing annotations for this job+pipeline combination
                session.query(Annotation).filter_by(
                    job_id=job_id, pipeline=pipeline
                ).delete()

                # Save new annotations
                for annotation_data in annotations:
                    db_annotation = Annotation(
                        job_id=job_id,
                        pipeline=pipeline,
                        data=annotation_data,
                        created_at=datetime.now(UTC).replace(tzinfo=None),
                    )
                    session.add(db_annotation)

                session.commit()

                self.logger.debug(
                    f"[DATABASE] Saved {len(annotations)} annotations for {job_id}/{pipeline}"
                )
                return f"database://annotations/{job_id}/{pipeline}"

        except SQLAlchemyError as e:
            self.logger.error(
                f"[ERROR] Failed to save annotations for {job_id}/{pipeline}: {e}"
            )
            raise

    def load_annotations(self, job_id: str, pipeline: str) -> list[dict[str, Any]]:
        """Load pipeline annotations from database."""
        try:
            with self.SessionLocal() as session:
                db_annotations = (
                    session.query(Annotation)
                    .filter_by(job_id=job_id, pipeline=pipeline)
                    .all()
                )

                if not db_annotations:
                    raise FileNotFoundError(
                        f"Annotations not found for {job_id}/{pipeline}"
                    )

                return [ann.data for ann in db_annotations]

        except SQLAlchemyError as e:
            self.logger.error(
                f"[ERROR] Failed to load annotations for {job_id}/{pipeline}: {e}"
            )
            raise

    def annotation_exists(self, job_id: str, pipeline: str) -> bool:
        """Check if annotations exist for job and pipeline."""
        try:
            with self.SessionLocal() as session:
                count = (
                    session.query(Annotation)
                    .filter_by(job_id=job_id, pipeline=pipeline)
                    .count()
                )
                return count > 0

        except SQLAlchemyError as e:
            self.logger.error(
                f"[ERROR] Failed to check annotations for {job_id}/{pipeline}: {e}"
            )
            return False

    def list_jobs(self, status_filter: str | None = None) -> list[str]:
        """List all job IDs, optionally filtered by status."""
        try:
            with self.SessionLocal() as session:
                query = session.query(Job.id)

                if status_filter:
                    query = query.filter(Job.status == status_filter)

                # FIFO ordering by creation time (oldest first) to match worker dequeue order
                return [row[0] for row in query.order_by(Job.created_at.asc()).all()]

        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to list jobs: {e}")
            return []

    def has_video_path(self, video_path: str) -> bool:
        try:
            with self.SessionLocal() as session:
                return (
                    session.query(Job.id).filter(Job.video_path == video_path).first()
                    is not None
                )
        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to look up video {video_path}: {e}")
            return False

    def job_summaries(self) -> list[JobSummary]:
        """Every job, oldest first: one query for jobs, one for their pipelines."""
        try:
            with self.SessionLocal() as session:
                sha = func.json_extract(PipelineResult.provenance, "$.input.sha256")
                pipelines: dict[str, dict[str, PipelineSummary]] = {}
                for job_id, name, status, error, sha256 in session.query(
                    PipelineResult.job_id,
                    PipelineResult.pipeline_name,
                    PipelineResult.status,
                    PipelineResult.error_message,
                    sha,
                ):
                    pipelines.setdefault(job_id, {})[name] = PipelineSummary(
                        status, error, sha256 if isinstance(sha256, str) else None
                    )
                rows = session.query(
                    Job.id,
                    Job.video_path,
                    Job.status,
                    Job.created_at,
                    Job.completed_at,
                    Job.batch_id,
                    Job.batch_name,
                    Job.dataset_id,
                    Job.rerun_of,
                    Job.storage_path,
                    Job.output_dir,
                    Job.selected_pipelines,
                    Job.config,
                    Job.started_at,
                    Job.error_message,
                ).order_by(Job.created_at.asc())
                return [
                    JobSummary(
                        job_id=row.id,
                        video_path=row.video_path,
                        status=row.status,
                        created_at=row.created_at,
                        completed_at=row.completed_at,
                        batch_id=row.batch_id,
                        batch_name=row.batch_name,
                        dataset_id=row.dataset_id,
                        rerun_of=row.rerun_of,
                        storage_path=row.storage_path,
                        output_dir=row.output_dir,
                        selected_pipelines=row.selected_pipelines,
                        config=row.config,
                        started_at=row.started_at,
                        pipelines=pipelines.get(row.id, {}),
                        error=row.error_message,
                    )
                    for row in rows
                ]
        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to summarise jobs: {e}")
            return []

    def jobs_signature(self) -> tuple[Any, ...]:
        try:
            with self.SessionLocal() as session:
                # One aggregate per query: SQLite reads a max() from its
                # index only when it is alone.
                times = (
                    session.query(func.count()).select_from(Job).scalar(),
                    session.query(func.max(Job.created_at)).scalar(),
                    session.query(func.max(Job.started_at)).scalar(),
                    session.query(func.max(Job.completed_at)).scalar(),
                )
                statuses = session.query(Job.status, func.count()).group_by(Job.status)
                results = session.query(PipelineResult.status, func.count()).group_by(
                    PipelineResult.status
                )
                return (
                    tuple(times),
                    tuple(sorted(statuses)),
                    tuple(sorted(results)),
                )
        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to read the jobs' signature: {e}")
            return (object(),)

    def list_reruns(self, job_id: str) -> list[str]:
        """Jobs that run `job_id` again, oldest first (spec 019)."""
        try:
            with self.SessionLocal() as session:
                query = session.query(Job.id).filter(Job.rerun_of == job_id)
                return [row[0] for row in query.order_by(Job.created_at.asc()).all()]
        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to list reruns of {job_id}: {e}")
            return []

    def list_jobs_by_batch(self, batch_id: str) -> list[str]:
        """List job IDs sharing a given batch identifier (spec 008)."""
        try:
            with self.SessionLocal() as session:
                query = session.query(Job.id).filter(Job.batch_id == batch_id)
                return [row[0] for row in query.order_by(Job.created_at.asc()).all()]
        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to list jobs for batch {batch_id}: {e}")
            return []

    def list_jobs_by_dataset(self, dataset_id: str) -> list[str]:
        """Job IDs run from a saved dataset, oldest first (spec 025)."""
        try:
            with self.SessionLocal() as session:
                query = session.query(Job.id).filter(Job.dataset_id == dataset_id)
                return [row[0] for row in query.order_by(Job.created_at.asc()).all()]
        except SQLAlchemyError as e:
            self.logger.error(
                f"[ERROR] Failed to list jobs for dataset {dataset_id}: {e}"
            )
            return []

    def list_unbatched_jobs(self) -> list[str]:
        """List job IDs carrying no batch identifier."""
        try:
            with self.SessionLocal() as session:
                query = session.query(Job.id).filter(Job.batch_id.is_(None))
                return [row[0] for row in query.order_by(Job.created_at.asc()).all()]
        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to list unbatched jobs: {e}")
            return []

    def list_batches(self) -> list[str]:
        """List distinct batch identifiers, most recently submitted first."""
        try:
            with self.SessionLocal() as session:
                rows = (
                    session.query(
                        Job.batch_id, func.max(Job.created_at).label("newest")
                    )
                    .filter(Job.batch_id.isnot(None))
                    .group_by(Job.batch_id)
                    .order_by(desc("newest"))
                    .all()
                )
                return [row[0] for row in rows]
        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to list batches: {e}")
            return []

    def delete_job(self, job_id: str) -> bool:
        """Delete all data for a job including persistent storage.

        Returns:
            True if the job existed and was deleted, False if it was not found.
        """
        import shutil

        from ..storage.config import get_job_storage_path

        try:
            with self.SessionLocal() as session:
                db_job = session.query(Job).filter_by(id=job_id).first()
                recorded = db_job.storage_path if db_job else None
                output_dir = db_job.output_dir if db_job else None
                # Foreign key constraints will cascade delete annotations and pipeline_results
                deleted_count = session.query(Job).filter_by(id=job_id).delete()

                if deleted_count == 0:
                    self.logger.warning(
                        f"[WARNING] Job {job_id} not found for deletion"
                    )
                else:
                    self.logger.debug(f"[DATABASE] Deleted job {job_id}")

                session.commit()

            # Delete persistent storage directory (video files, outputs)
            try:
                # The folder the job recorded: jobs made before v1.6.0 live
                # under ./storage/jobs, not today's storage root. Only a
                # folder named after the job is ever removed.
                storage_path = get_job_storage_path(job_id)
                if recorded and Path(recorded).name == job_id:
                    storage_path = Path(recorded)
                if storage_path.exists():
                    shutil.rmtree(storage_path)
                    self.logger.debug(
                        f"[CLEANUP] Deleted storage directory: {storage_path}"
                    )
            except Exception as storage_error:
                # Log but don't fail the whole operation if storage cleanup fails
                self.logger.warning(
                    f"[WARNING] Failed to delete storage for job {job_id}: {storage_error}"
                )

            # Its results folder too (spec 022) -- only ever inside the results
            # root, and never the video it was made from.
            if output_dir:
                from types import SimpleNamespace

                from ..results_folder import remove_job_results

                try:
                    remove_job_results(
                        SimpleNamespace(job_id=job_id, output_dir=Path(output_dir))
                    )
                except Exception as results_error:
                    self.logger.warning(
                        f"[WARNING] Failed to delete results for job {job_id}: "
                        f"{results_error}"
                    )

            return deleted_count > 0

        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to delete job {job_id}: {e}")
            raise

    def get_stats(self) -> dict[str, Any]:
        """Get storage statistics."""
        try:
            with self.SessionLocal() as session:
                # Job statistics
                total_jobs = session.query(Job).count()
                pending_jobs = session.query(Job).filter_by(status="pending").count()
                running_jobs = session.query(Job).filter_by(status="running").count()
                completed_jobs = (
                    session.query(Job).filter_by(status="completed").count()
                )
                failed_jobs = session.query(Job).filter_by(status="failed").count()
                cancelled_jobs = (
                    session.query(Job).filter_by(status="cancelled").count()
                )

                # Annotation statistics
                total_annotations = session.query(Annotation).count()

                # Pipeline statistics
                pipeline_results_count = session.query(PipelineResult).count()

                # Database file statistics
                database_size_mb: int | float = 0
                if self.database_path.exists():
                    database_size_mb = round(
                        self.database_path.stat().st_size / (1024 * 1024), 2
                    )

                return {
                    "backend": "sqlite",
                    "database_path": str(self.database_path),
                    "database_url": self.database_url,
                    "database_size_mb": database_size_mb,
                    "total_jobs": total_jobs,
                    "pending_jobs": pending_jobs,
                    "running_jobs": running_jobs,
                    "completed_jobs": completed_jobs,
                    "failed_jobs": failed_jobs,
                    "cancelled_jobs": cancelled_jobs,
                    "total_annotations": total_annotations,
                    "pipeline_results_count": pipeline_results_count,
                    "schema_version": CURRENT_SCHEMA_VERSION,
                }

        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to get database stats: {e}")
            # Return basic stats even if database query fails
            return {
                "backend": "sqlite",
                "database_path": str(self.database_path),
                "database_url": self.database_url,
                "error": str(e),
            }

    def save_report(self, report: "BatchReport") -> None:
        """Save batch report to database."""
        try:
            with self.SessionLocal() as session:
                # Convert BatchReport to database model
                db_report = BatchReportModel(
                    id=report.batch_id,
                    start_time=report.start_time,
                    end_time=report.end_time,
                    total_jobs=report.total_jobs,
                    completed_jobs=report.completed_jobs,
                    failed_jobs=report.failed_jobs,
                    cancelled_jobs=report.cancelled_jobs,
                    total_processing_time=int(report.total_processing_time * 1000)
                    if report.total_processing_time
                    else 0,
                    report_data=report.to_dict(),  # Store full report as JSON
                )

                # Use merge to handle both insert and update
                session.merge(db_report)
                session.commit()

                self.logger.debug(f"[DATABASE] Saved batch report {report.batch_id}")

        except SQLAlchemyError as e:
            self.logger.error(
                f"[ERROR] Failed to save batch report {report.batch_id}: {e}"
            )
            raise

    def load_report(self, batch_id: str) -> "BatchReport":
        """Load batch report from database."""
        try:
            with self.SessionLocal() as session:
                db_report = (
                    session.query(BatchReportModel).filter_by(id=batch_id).first()
                )

                if not db_report:
                    raise FileNotFoundError(f"Batch report {batch_id} not found")

                # Reconstruct BatchReport from stored JSON data
                from videoannotator.batch.types import BatchReport

                return BatchReport.from_dict(db_report.report_data)

        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to load batch report {batch_id}: {e}")
            raise

    def list_reports(self) -> list["BatchReport"]:
        """List all batch report IDs."""

        # Load the actual reports because list_reports in base.py returns list[BatchReport]
        try:
            with self.SessionLocal() as session:
                reports = (
                    session.query(BatchReportModel)
                    .order_by(BatchReportModel.start_time.desc())
                    .all()
                )
                result = []
                for report in reports:
                    loaded = self.load_report(report.id)
                    if loaded:
                        result.append(loaded)
                return result

        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to list batch reports: {e}")
            return []

    def cleanup_old_files(self, max_age_days: int) -> tuple[int, int]:
        """Clean up old jobs and reports.

        Args:
            max_age_days: Maximum age in days for jobs/reports to keep

        Returns:
            Tuple of (deleted_jobs, deleted_reports)
        """
        try:
            cutoff_date = datetime.now(UTC).replace(tzinfo=None) - timedelta(
                days=max_age_days
            )

            with self.SessionLocal() as session:
                # Delete old completed/failed jobs
                old_jobs = (
                    session.query(Job)
                    .filter(
                        Job.completed_at < cutoff_date,
                        Job.status.in_(["completed", "failed", "cancelled"]),
                    )
                    .all()
                )

                deleted_jobs = len(old_jobs)
                for job in old_jobs:
                    session.delete(job)

                # Delete old reports
                old_reports = (
                    session.query(BatchReportModel)
                    .filter(BatchReportModel.end_time < cutoff_date)
                    .all()
                )

                deleted_reports = len(old_reports)
                for report in old_reports:
                    session.delete(report)

                session.commit()

                self.logger.info(
                    f"[DATABASE] Cleaned up {deleted_jobs} old jobs and {deleted_reports} old reports"
                )
                return (deleted_jobs, deleted_reports)

        except SQLAlchemyError as e:
            self.logger.error(f"[ERROR] Failed to cleanup old files: {e}")
            return (0, 0)
