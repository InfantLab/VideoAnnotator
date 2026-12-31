"""In-app extras-group install: command selection, execution, and state.

Backs the self-service install endpoints in `api/v1/pipelines.py`
(specs/005-pipeline-extras-install). Deliberately a background thread
spawned at request time rather than a polled queue -- installs are rare,
human-triggered, one-at-a-time-per-extras-group actions, not the
many-concurrent-video-jobs case `api/background_tasks.py` was built for
(research.md §2).
"""

import importlib
import importlib.machinery
import importlib.metadata
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from sqlalchemy.exc import OperationalError

from ..database import database as _db_module
from ..database.models import ExtrasInstallJob, ExtrasInstallJobStatus
from ..registry import pipeline_loader
from ..utils.logging_config import console

LOGGER = logging.getLogger("videoannotator.api.extras_install")

_DISTRIBUTION_NAME = "videoannotator"

# Installs write gigabytes, which can hold up every database write for longer
# than its own 30 s timeout; an install's outcome is worth waiting for.
RECORD_FOR_S = 15 * 60
RECORD_RETRY_S = 5.0

# --- Dedup tracking (FR-010): at most one in-flight install per extra_name ---
_lock = threading.Lock()
_in_flight: dict[str, str] = {}  # extra_name -> job_id

# --- Restart-required signal (in-process only, see research.md §4) ---
_restart_required = False

# --- Activation outcome per completed install (spec 011 FR-005/FR-006) ---
# In-process like the flag above: after a restart every install is active, so
# an outcome recorded by a previous process has nothing left to say.
_activation: dict[str, dict[str, Any]] = {}  # job_id -> outcome
# Extras groups installed in this process whose activation needs a restart.
_restart_pending_extras: set[str] = set()

# --- Restoring installed groups in a new container (spec 024, research R7) ---
# A container's Python environment is replaced whenever the container is
# recreated (every update, every change of shared folders); completed installs
# are remembered in the database and installed again at start.
_restoring: set[str] = set()
_restore_failed: dict[str, str] = {}  # extra_name -> why
RESTORE_NOTE = (
    "Restoring pipelines installed before VideoAnnotator was updated or restarted."
)
# Starts the note on an install a restart cut off.
INTERRUPTED_NOTE = "[interrupted]"


def restart_required() -> bool:
    """Whether any install completed since this process started needs a
    restart to take effect (activation `restart_required`)."""
    return _restart_required


def restart_pending(extra_name: str) -> bool:
    """Whether `extra_name` was installed in this process but only takes
    effect after a restart."""
    return extra_name in _restart_pending_extras


def in_flight_job_for(extra_name: str) -> str | None:
    """Job id of the pending/running install of `extra_name`, if any."""
    with _lock:
        return _in_flight.get(extra_name)


def activation_for(job_id: str) -> dict[str, Any] | None:
    """`{"activation", "conflicting_distributions"}` for a job completed in
    this process, else None."""
    return _activation.get(job_id)


def _mark_restart_required() -> None:
    global _restart_required
    _restart_required = True


def in_flight_job_ids() -> list[str]:
    """Job ids of installs currently pending/running (spec 011: a restart
    must not interrupt one)."""
    with _lock:
        return list(_in_flight.values())


class ImportDeferredError(ImportError):
    """An optional import skipped because an extras install is running."""


def defer_import_during_install(module_name: str) -> None:
    """Raise `ImportDeferredError` if importing `module_name` now could cache a
    half-written package: an install is running and the module isn't loaded
    yet. For opportunistic probes (e.g. health checks' GPU info) that
    would otherwise import torch every poll, mid-install (see
    `purge_namespace_stubs`)."""
    if module_name not in sys.modules and in_flight_job_ids():
        raise ImportDeferredError(
            f"{module_name} not checked while an extras install is running"
        )


def try_begin_install(extra_name: str, job_id: str) -> str | None:
    """Register `job_id` as the in-flight install for `extra_name`.

    Returns the *existing* in-flight job_id if one is already
    pending/running for this extra_name (caller should return that job
    instead of starting a new one) -- otherwise registers `job_id` and
    returns None.
    """
    with _lock:
        existing = _in_flight.get(extra_name)
        if existing is not None:
            return existing
        _in_flight[extra_name] = job_id
        return None


def _end_install(extra_name: str) -> None:
    with _lock:
        _in_flight.pop(extra_name, None)


def extra_requirements(extra_name: str) -> list[str]:
    """The requirement strings the `extra_name` extras group adds, read from
    this package's installed metadata. A group that includes other groups
    (`all = ["videoannotator[face,audio,...]"]`) is expanded into theirs."""
    try:
        dist = importlib.metadata.distribution(_DISTRIBUTION_NAME)
    except importlib.metadata.PackageNotFoundError:
        return []

    requirements: list[str] = []
    seen_groups: set[str] = set()

    def collect(group: str) -> None:
        if group in seen_groups:
            return
        seen_groups.add(group)
        for req_str in dist.requires or []:
            req = Requirement(req_str)
            # Evaluated against this interpreter, so platform-specific
            # requirements are already resolved; the marker can then go.
            if not (req.marker and req.marker.evaluate({"extra": group})):
                continue
            if canonicalize_name(req.name) == _DISTRIBUTION_NAME:
                for sub_group in sorted(req.extras):
                    collect(sub_group)
                continue
            req.marker = None
            if str(req) not in requirements:
                requirements.append(str(req))

    collect(extra_name)
    return requirements


def resolve_install_command(extra_name: str) -> tuple[list[str], Path | None]:
    """Return `(command, cwd)` to run to install `extra_name`.

    Installs only the group's own requirements into the running interpreter's
    environment (spec 011 FR-005a): `uv pip install --python <sys.executable>`
    when uv is on PATH, else `python -m pip install`. Both leave already
    satisfied packages alone, so an install normally only *adds*
    distributions and can activate without a restart.

    This replaced `uv sync --extra <name> --inexact`, which re-synced the
    whole environment to `uv.lock` while the server was running: it rewrote
    packages the server had already imported (on Windows, failing outright on
    a loaded `.pyd`), targeted `<root>/.venv` rather than the running
    environment, and reinstalled videoannotator itself (the locked
    `videoannotator.exe` on Windows).

    `[tool.uv.sources]` isn't consulted this way, so when the locked versions
    include a local build (`torch==2.11.0+cu126` on Linux, from the
    project's CUDA index) that index is added for the install
    (`_project_indexes`). Without it the install looked only on PyPI, whose
    Linux torch 2.11 is a CUDA 13 build that conflicts with the rest of the
    lock, and every torch-using group failed to resolve on Linux.

    In a source checkout, the group's `uv.lock` versions are passed as
    constraints (`_lock_constraints`), so an install gets what CI tested
    rather than the newest release in range -- e.g. `openface-test` >0.1.13
    pins `Pillow==9.4.0`, which has no Python 3.12 wheel and fails to build.

    Falls back to the version-pinned `videoannotator[<extra>]==<version>` if
    the group's requirements can't be read from metadata. `cwd` is always
    None; kept in the signature for callers.
    """
    requirements = extra_requirements(extra_name)
    if not requirements:
        version = importlib.metadata.version(_DISTRIBUTION_NAME)
        requirements = [f"{_DISTRIBUTION_NAME}[{extra_name}]=={version}"]

    constraints = _lock_constraints(extra_name)
    constraint_args = ["--constraint", str(constraints)] if constraints else []
    indexes = []
    if (
        constraints
        and constraints.is_file()
        and _LOCAL_VERSION.search(constraints.read_text())
    ):
        indexes = _project_indexes()
    index_args = [arg for url in indexes for arg in ("--extra-index-url", url)]

    if shutil.which("uv"):
        # uv otherwise takes each package from the first index that has it,
        # which can lack the pinned version; the pins decide here.
        strategy = ["--index-strategy", "unsafe-best-match"] if indexes else []
        return (
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                *index_args,
                *strategy,
                *constraint_args,
                *requirements,
            ],
            None,
        )
    return (
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            *index_args,
            *constraint_args,
            *requirements,
        ],
        None,
    )


def _source_checkout_root() -> Path | None:
    """The project root when running from a source checkout (which has a
    `uv.lock`), else None -- a wheel install has no lockfile to honour.

    `VIDEOANNOTATOR_PROJECT_ROOT` names it for an environment built from the
    lock but not run from the checkout: the Docker image, whose package is in
    `/app/.venv` while its lock is in `/app`. Without it, the image installed
    a group unconstrained, which upgraded `click` and `idna` (newer releases
    in range) that the server had loaded, so every install wanted a restart
    (CI's extras-restore-e2e, failing from 2026-11-16)."""
    named = os.environ.get("VIDEOANNOTATOR_PROJECT_ROOT", "").strip()
    candidates = [Path(named)] if named else []
    candidates.append(Path(__file__).resolve().parents[3])
    for root in candidates:
        if (root / "uv.lock").is_file() and (root / "pyproject.toml").is_file():
            return root
    return None


def _lock_constraints(extra_name: str) -> Path | None:
    """Write `extra_name`'s locked versions (`uv export`) to a constraints
    file and return its path, or None when there's no lockfile, no uv, or
    the export fails (the install then proceeds unconstrained, as before)."""
    root = _source_checkout_root()
    if root is None or not shutil.which("uv"):
        return None
    try:
        result = subprocess.run(
            [
                "uv",
                "export",
                "--frozen",
                "--no-hashes",
                "--no-emit-project",
                "--no-header",
                "--extra",
                extra_name,
                "--project",
                str(root),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.warning("Could not export locked versions for %r: %s", extra_name, exc)
        return None
    if result.returncode != 0:
        LOGGER.warning(
            "Could not export locked versions for %r: %s",
            extra_name,
            result.stderr.strip(),
        )
        return None
    path = Path(tempfile.gettempdir()) / f"videoannotator-{extra_name}-constraints.txt"
    locked = (
        result.stdout if _project_indexes() else _strip_local_versions(result.stdout)
    )
    path.write_text(locked)
    return path


def _project_indexes() -> list[str]:
    """URLs of the package indexes `pyproject.toml` names (`[[tool.uv.index]]`),
    where the lock's local builds (`+cu126`) come from. Empty outside a source
    checkout or if pyproject can't be read."""
    root = _source_checkout_root()
    if root is None:
        return []
    try:
        with (root / "pyproject.toml").open("rb") as f:
            indexes = tomllib.load(f).get("tool", {}).get("uv", {}).get("index", [])
    except (OSError, tomllib.TOMLDecodeError) as exc:
        LOGGER.warning("Could not read package indexes from pyproject.toml: %s", exc)
        return []
    return [i["url"] for i in indexes if isinstance(i, dict) and i.get("url")]


_LOCAL_VERSION = re.compile(r"^(\S+==[^\s;+]+)\+[^\s;]+", re.MULTILINE)


def _strip_local_versions(constraints: str) -> str:
    """`torch==2.11.0+cu126` -> `torch==2.11.0`, for when the index those
    builds come from isn't known: PyPI never publishes local versions, so the
    labelled pin could never be met."""
    return _LOCAL_VERSION.sub(r"\1", constraints)


def _installed_distributions() -> tuple[dict[str, str], dict[str, set[str]]]:
    """Snapshot `{distribution: version}` and `{distribution: top-level
    modules}` for the running environment."""
    importlib.invalidate_caches()
    versions = {}
    for dist in importlib.metadata.distributions():
        name = dist.name
        if name:
            versions[canonicalize_name(name)] = dist.version
    modules: dict[str, set[str]] = {}
    for module, dist_names in importlib.metadata.packages_distributions().items():
        for dist_name in dist_names:
            modules.setdefault(canonicalize_name(dist_name), set()).add(module)
    return versions, modules


def decide_activation(
    before: dict[str, str],
    after: dict[str, str],
    modules: dict[str, set[str]],
    loaded: set[str] | None = None,
) -> dict[str, Any]:
    """FR-005: `restart_required` iff a distribution whose version changed
    (or that was removed) has a top-level module already imported in this
    process; otherwise `live`. Newly added distributions can't be loaded
    yet, so they never force a restart."""
    loaded = set(sys.modules) if loaded is None else loaded
    conflicts = []
    for name, old_version in sorted(before.items()):
        new_version = after.get(name)
        if new_version == old_version:
            continue
        # A module name matching the distribution name covers packages whose
        # metadata lists no top-level modules.
        dist_modules = modules.get(name, set()) | {name.replace("-", "_")}
        if dist_modules & loaded:
            conflicts.append(
                {"name": name, "old_version": old_version, "new_version": new_version}
            )
    return {
        "activation": "restart_required" if conflicts else "live",
        "conflicting_distributions": conflicts,
    }


def purge_namespace_stubs(modules: dict[str, Any] | None = None) -> list[str]:
    """Drop `sys.modules` entries that were imported as an empty namespace
    package but are now a regular package on disk, plus their submodules.

    An `import torch` that lands mid-install -- after the `torch/` directory
    exists but before `torch/__init__.py` is written (the health endpoint's
    GPU probe, polled every ~30s, does this) -- caches a namespace module
    with no attributes. `invalidate_caches()` doesn't touch `sys.modules`,
    so every later import gets that stub (`module 'torch' has no attribute
    'save'`) until restart. Genuine namespace packages (`google`, `nvidia`)
    still resolve to a namespace spec and are left alone -- purging those
    would duplicate submodules other packages already hold.
    """
    modules = sys.modules if modules is None else modules
    stubs = []
    for name, module in list(modules.items()):
        if "." in name or module is None:
            continue
        if getattr(module, "__file__", None) is not None:
            continue
        if not hasattr(module, "__path__"):
            continue
        spec = importlib.machinery.PathFinder.find_spec(name)
        if spec is not None and spec.origin not in (None, "namespace"):
            stubs.append(name)
    purged = []
    for name in stubs:
        for mod_name in list(modules):
            if mod_name == name or mod_name.startswith(name + "."):
                del modules[mod_name]
                purged.append(mod_name)
    return purged


def _activate_live() -> None:
    """Make packages installed while running visible to this process: fresh
    import finders, no half-installed namespace stubs, and availability
    recomputed rather than memoised."""
    importlib.invalidate_caches()
    purged = purge_namespace_stubs()
    if purged:
        LOGGER.info("Dropped modules imported mid-install: %s", purged)
    pipeline_loader._is_distribution_installed.cache_clear()
    pipeline_loader._packages_for_extra.cache_clear()
    pipeline_loader.clear_import_errors()


def remembered_groups() -> list[str]:
    """Extras groups the researcher added: a completed install, or a last one cut
    off by a restart.

    Up to 1.7.1 a finished install could be recorded as cut off (see `_record`).
    A restore that was itself cut off isn't tried again, in case it is what
    stops the server.
    """
    db = _db_module.SessionLocal()
    try:
        rows = (
            db.query(
                ExtrasInstallJob.extra_name,
                ExtrasInstallJob.status,
                ExtrasInstallJob.command_output,
            )
            .order_by(ExtrasInstallJob.created_at)
            .all()
        )
    finally:
        db.close()
    remembered = {
        name for name, status, _ in rows if status == ExtrasInstallJobStatus.COMPLETED
    }
    last = {name: (status, output or "") for name, status, output in rows}
    remembered.update(
        name
        for name, (status, output) in last.items()
        if status == ExtrasInstallJobStatus.FAILED
        and INTERRUPTED_NOTE in output
        and RESTORE_NOTE not in output
    )
    return sorted(remembered)


def group_importable(extra_name: str) -> bool:
    """Whether every package of `extra_name` is installed in this environment."""
    return pipeline_loader.extras_available([extra_name])


def restoring(extra_name: str) -> bool:
    """Whether `extra_name` (or every group, `all`) is being restored."""
    return extra_name in _restoring or "all" in _restoring


def restore_failure(extra_name: str) -> str | None:
    """Why restoring `extra_name` failed in this process, if it did."""
    return _restore_failed.get(extra_name) or _restore_failed.get("all")


def restore_missing_groups() -> list[str]:
    """Install again each remembered group whose packages are missing.

    In the background, through the same installer as a researcher's install,
    from uv's download cache when the cache volume kept it. Returns the groups
    being restored; never raises, so it can't stop the server starting.
    """
    try:
        missing = [g for g in remembered_groups() if not group_importable(g)]
    except Exception as e:
        LOGGER.error("Could not check which pipelines to restore: %s", e)
        return []
    restored = []
    for extra_name in missing:
        db = _db_module.SessionLocal()
        try:
            job = ExtrasInstallJob(
                extra_name=extra_name,
                status=ExtrasInstallJobStatus.PENDING,
                command_output=RESTORE_NOTE,
            )
            db.add(job)
            db.commit()
            job_id = str(job.id)
        finally:
            db.close()
        if try_begin_install(extra_name, job_id) is not None:
            continue
        _restoring.add(extra_name)
        LOGGER.info("Restoring the %r pipelines installed earlier", extra_name)
        start_install(job_id, extra_name)
        restored.append(extra_name)
    return restored


def _settle_restore(extra_name: str, status: str, output: str | None) -> None:
    if status == ExtrasInstallJobStatus.COMPLETED:
        _restore_failed.pop(extra_name, None)
    elif extra_name in _restoring:
        lines = [line for line in (output or "").splitlines() if line.strip()]
        _restore_failed[extra_name] = lines[-1] if lines else "the install failed"
    _restoring.discard(extra_name)


def _record(job_id: str, **values: Any) -> bool:
    """Write `values` to the install's row, trying again while the database is
    busy. False when there is no such row.

    An outcome that was never written left a finished install "running", then
    "failed" after a restart, and so not restored after an update.
    """
    deadline = time.monotonic() + RECORD_FOR_S
    while True:
        db = _db_module.SessionLocal()
        try:
            found = (
                db.query(ExtrasInstallJob)
                .filter(ExtrasInstallJob.id == job_id)
                .update(values, synchronize_session=False)
            )
            db.commit()
            return bool(found)
        except OperationalError as exc:
            db.rollback()
            if time.monotonic() >= deadline:
                raise
            LOGGER.warning(
                "Database busy recording install %s, trying again: %s", job_id, exc.orig
            )
        finally:
            db.close()
        time.sleep(RECORD_RETRY_S)


def run_install(job_id: str, extra_name: str) -> None:
    """Run the install for `extra_name` and update the `ExtrasInstallJob`
    row identified by `job_id` as it progresses.

    Intended to run on a background `threading.Thread`, not the request
    thread that triggered it (FR-004 -- the endpoint must not block on
    this). Writes through `_record`, in sessions of its own, since it does not
    run within a request.

    Looks up `SessionLocal` on the `database` module fresh at call time
    (rather than importing the name once at module load) so it stays
    correct if a test fixture swaps in a different engine/session factory
    after this module was first imported.
    """
    try:
        if not _record(
            job_id, status=ExtrasInstallJobStatus.RUNNING, started_at=datetime.now()
        ):
            LOGGER.error("run_install: job %s vanished before it could start", job_id)
            return

        command, cwd = resolve_install_command(extra_name)
        LOGGER.info("Installing extras group %r: %s", extra_name, " ".join(command))
        console().info(
            f"Installing the {extra_name} pipelines (can take a few minutes)..."
        )
        before, modules_before = _installed_distributions()
        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                capture_output=True,
                text=True,
                check=False,
            )
            output = (result.stdout or "") + (result.stderr or "")
            status = (
                ExtrasInstallJobStatus.COMPLETED
                if result.returncode == 0
                else ExtrasInstallJobStatus.FAILED
            )
        except OSError as exc:
            output = f"Failed to launch install command: {exc}"
            status = ExtrasInstallJobStatus.FAILED

        # Settle activation before the job reads as `completed`: a client
        # re-fetches the pipeline list as soon as it sees `completed`, and
        # must get the post-install availability, not the memoised one.
        if status == ExtrasInstallJobStatus.COMPLETED:
            after, modules_after = _installed_distributions()
            # Removed distributions only appear in the "before" module map.
            modules = {**modules_after, **modules_before}
            outcome = decide_activation(before, after, modules)
            if outcome["activation"] == "restart_required":
                LOGGER.info(
                    "Install of %r changed already-imported distributions, restart "
                    "required: %s",
                    extra_name,
                    outcome["conflicting_distributions"],
                )
                console().info(
                    f"Installed the {extra_name} pipelines. Restart VideoAnnotator to "
                    "use them (the viewer has a Restart now button)."
                )
                _mark_restart_required()
                _restart_pending_extras.add(extra_name)
            else:
                _activate_live()
                LOGGER.info("Install of %r activated without a restart", extra_name)
                console().info(f"Installed the {extra_name} pipelines; ready to use.")
            _activation[job_id] = outcome
        else:
            console().error(
                f"Couldn't install the {extra_name} pipelines; the Pipelines page in "
                "the viewer shows the installer's output."
            )

        _record(
            job_id, status=status, command_output=output, finished_at=datetime.now()
        )
        _settle_restore(extra_name, status, output)
    finally:
        _end_install(extra_name)
        _restoring.discard(extra_name)


def start_install(job_id: str, extra_name: str) -> None:
    """Spawn `run_install` on a background thread."""
    thread = threading.Thread(
        target=run_install,
        args=(job_id, extra_name),
        name=f"extras-install-{extra_name}",
        daemon=True,
    )
    thread.start()
