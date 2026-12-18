"""Batch failure recovery: when a job is retried, after how long, and what it keeps.

One file for `FailureRecovery` (the former `tests/integration/test_recovery_real.py`
merged in, spec 032 FR-026).
"""

from pathlib import Path

import pytest

from videoannotator.batch.recovery import FailureRecovery, RetryStrategy
from videoannotator.batch.types import BatchJob, JobStatus, PipelineResult


def _job(retry_count: int = 0, **kwargs) -> BatchJob:
    return BatchJob(video_path=Path("video1.mp4"), retry_count=retry_count, **kwargs)


def test_defaults():
    recovery = FailureRecovery()
    assert recovery.max_retries == 3
    assert recovery.base_delay == 1.0
    assert recovery.max_delay == 300.0
    assert recovery.strategy == RetryStrategy.EXPONENTIAL_BACKOFF
    assert recovery.retry_stats == {}
    assert recovery.error_patterns == {}


def test_a_job_is_retried_until_its_limit():
    recovery = FailureRecovery(max_retries=3)
    job = _job()
    for _ in range(3):
        assert recovery.should_retry(job, ConnectionError("Network timeout"))
        job.retry_count += 1
    assert recovery.should_retry(job, ConnectionError("Network timeout")) is False


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("Network issue"),
        TimeoutError("Operation timeout"),
        RuntimeError("CUDA error"),
        MemoryError("Out of memory"),
        # A missing file or a lock may be a network mount or another process.
        FileNotFoundError("Video file not found"),
        PermissionError("Access denied"),
        ValueError("Invalid value"),
    ],
)
def test_transient_errors_are_retried(error):
    assert FailureRecovery().should_retry(_job(), error) is True


@pytest.mark.parametrize(
    "message",
    [
        "Invalid video format",
        "Codec not supported: hevc",
        "invalid configuration for face_analysis",
        "Malformed input",
    ],
)
def test_permanent_errors_are_not_retried(message):
    recovery = FailureRecovery()
    assert recovery.should_retry(_job(), ValueError(message)) is False
    assert recovery.error_patterns == {}


def test_retried_errors_are_counted_by_type():
    recovery = FailureRecovery()
    errors = [
        ConnectionError("Network error"),
        MemoryError("OOM error"),
        ConnectionError("Another network error"),
        ValueError("Invalid input"),
        ConnectionError("Yet another network error"),
    ]
    for error in errors:
        recovery.should_retry(_job(), error)
    assert recovery.error_patterns == {
        "ConnectionError": 3,
        "MemoryError": 1,
        "ValueError": 1,
    }


@pytest.mark.parametrize(
    ("strategy", "delays"),
    [
        (RetryStrategy.NONE, [0.0, 0.0, 0.0]),
        (RetryStrategy.FIXED_DELAY, [2.0, 2.0, 2.0]),
        (RetryStrategy.LINEAR_BACKOFF, [2.0, 4.0, 6.0]),
        (RetryStrategy.EXPONENTIAL_BACKOFF, [2.0, 4.0, 8.0]),
    ],
)
def test_delay_by_strategy(strategy, delays):
    recovery = FailureRecovery(strategy=strategy, base_delay=2.0)
    assert [recovery.calculate_retry_delay(_job(n)) for n in range(3)] == delays


@pytest.mark.parametrize(
    "strategy",
    [
        RetryStrategy.FIXED_DELAY,
        RetryStrategy.LINEAR_BACKOFF,
        RetryStrategy.EXPONENTIAL_BACKOFF,
    ],
)
def test_delay_is_capped(strategy):
    recovery = FailureRecovery(strategy=strategy, base_delay=100.0, max_delay=50.0)
    assert recovery.calculate_retry_delay(_job(5)) == 50.0


def test_prepare_retry_counts_and_keeps_the_latest_error():
    recovery = FailureRecovery()
    job = _job(status=JobStatus.FAILED, error_message="Original error")
    recovery.prepare_retry(job, Exception("First error"))
    updated = recovery.prepare_retry(job, Exception("Second error"))
    assert updated is job
    assert job.retry_count == 2
    assert job.status == JobStatus.RETRYING
    assert job.error_message == "Second error"
    assert recovery.retry_stats == {job.job_id: 2}


def test_prepare_retry_keeps_what_defines_the_job():
    job = _job(output_dir=Path("output"), config={"test": "config"})
    before = (job.job_id, job.video_path, job.output_dir, dict(job.config))
    FailureRecovery().prepare_retry(job, Exception("Test error"))
    assert (job.job_id, job.video_path, job.output_dir, job.config) == before


def _with_a_finished_pipeline() -> BatchJob:
    job = _job()
    job.pipeline_results["scene_detection"] = PipelineResult(
        pipeline_name="scene_detection", status=JobStatus.COMPLETED
    )
    return job


@pytest.mark.parametrize(
    "message", ["CUDA out of memory", "Output corrupted", "invalid state"]
)
def test_a_retry_after_memory_or_corruption_starts_clean(message):
    job = _with_a_finished_pipeline()
    FailureRecovery().prepare_retry(job, RuntimeError(message))
    assert job.pipeline_results == {}


def test_a_retry_after_other_errors_keeps_finished_pipelines():
    job = _with_a_finished_pipeline()
    FailureRecovery().prepare_retry(job, ConnectionError("Network timeout"))
    assert list(job.pipeline_results) == ["scene_detection"]


def test_retries_in_the_orchestrators_order():
    """The orchestrator asks, prepares, then asks for the delay: the first retry
    waits the base delay."""
    recovery = FailureRecovery(base_delay=1.0, max_delay=60.0)
    job = _job()
    for i, error in enumerate(
        [ConnectionError("Network timeout"), RuntimeError("CUDA error"), OSError("x")]
    ):
        assert recovery.should_retry(job, error)
        recovery.prepare_retry(job, error)
        assert recovery.calculate_retry_delay(job) == 2.0**i
    assert job.retry_count == 3
    assert recovery.should_retry(job, Exception("Final error")) is False


def test_one_pipeline_failing_leaves_the_others_running():
    job = _with_a_finished_pipeline()
    go_on = FailureRecovery().handle_partial_failure(
        job, "face_analysis", Exception("Face detection model not available")
    )
    assert go_on is True
    assert job.pipeline_results["scene_detection"].status == JobStatus.COMPLETED
    failed = job.pipeline_results["face_analysis"]
    assert failed.pipeline_name == "face_analysis"
    assert failed.status == JobStatus.FAILED
    assert failed.error_message == "Face detection model not available"


@pytest.mark.parametrize(
    "error",
    [
        MemoryError("x"),
        SystemError("x"),
        OSError("x"),
        RuntimeError("CUDA out of memory"),
        RuntimeError("disk full"),
    ],
)
def test_a_catastrophic_failure_stops_the_job(error):
    job = _job()
    assert FailureRecovery().handle_partial_failure(job, "audio", error) is False
    assert job.pipeline_results["audio"].status == JobStatus.FAILED


def test_a_checkpoint_round_trips(tmp_path):
    recovery = FailureRecovery()
    jobs = [_job(), _job(config={"a": 1})]
    recovery.should_retry(jobs[0], ConnectionError("x"))
    recovery.prepare_retry(jobs[0], ConnectionError("x"))
    path = tmp_path / "checkpoint.json"
    recovery.create_checkpoint(jobs, str(path))

    restored = FailureRecovery()
    loaded = restored.load_checkpoint(str(path))
    assert loaded is not None
    assert [j.job_id for j in loaded] == [j.job_id for j in jobs]
    assert loaded[0].retry_count == 1
    assert loaded[1].config == {"a": 1}
    assert restored.retry_stats == {jobs[0].job_id: 1}
    assert restored.error_patterns == {"ConnectionError": 1}


def test_a_missing_or_broken_checkpoint_loads_nothing(tmp_path):
    recovery = FailureRecovery()
    assert recovery.load_checkpoint(str(tmp_path / "none.json")) is None
    broken = tmp_path / "broken.json"
    broken.write_text("{not json")
    assert recovery.load_checkpoint(str(broken)) is None


def test_recovery_report():
    recovery = FailureRecovery(max_retries=5, strategy=RetryStrategy.LINEAR_BACKOFF)
    a, b = _job(), _job()
    for job in (a, a, b):
        recovery.should_retry(job, TimeoutError("x"))
        recovery.prepare_retry(job, TimeoutError("x"))
    report = recovery.get_recovery_report()
    assert report["retry_statistics"] == {
        "total_retries": 3,
        "jobs_with_retries": 2,
        "max_retries_allowed": 5,
        "retry_strategy": "linear_backoff",
        "retry_details": {a.job_id: 2, b.job_id: 1},
    }
    assert report["error_patterns"] == {"TimeoutError": 3}
    assert report["recovery_config"]["strategy"] == "linear_backoff"
