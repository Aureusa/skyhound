"""Background jobs for long work (batch cutouts, target cutouts, PSF batches), tracked
through a status file.

A job is a directory ``<out_dir>/jobs/<job id>/`` with ``spec.json`` (what to do),
``status.json`` (updated by the worker) and ``log.txt``. The worker is
``skyhound run-job <job dir>``, started by a launcher:

- ``local`` (default): a detached subprocess on this machine.
- ``slurm``: submitted with ``sbatch``; extra arguments (partition, time, ...) come from
  ``SKYHOUND_SLURM_ARGS``, e.g. ``"-p cpu-short -t 02:00:00 -c 4 --mem 4G"``.
  Use this on HPC clusters, where login nodes must not run long jobs.

Choose with ``launcher=`` or ``SKYHOUND_LAUNCHER``.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shlex
import signal
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from skyhound.core.batch import BatchSpec, run_batch_cutouts
from skyhound.core.errors import InvalidQueryError, short_message
from skyhound.core.output import output_dir
from skyhound.core.psf_batch import PSFBatchSpec, run_psf_batch
from skyhound.core.target import TargetSpec, run_target_cutouts

LAUNCHER_ENV = "SKYHOUND_LAUNCHER"
SLURM_ARGS_ENV = "SKYHOUND_SLURM_ARGS"
LAUNCHERS = ("local", "slurm")
KINDS = ("batch-cutouts", "target-cutouts", "psf-batch")
FINAL_STATES = ("done", "failed", "cancelled")


NODE_LOCAL_DIRS = ("/tmp", "/var/tmp", "/dev/shm")


def _node_local(path: Path) -> bool:
    """Is ``path`` on storage that only this machine sees (so a Slurm job elsewhere cannot)?"""
    roots = [*NODE_LOCAL_DIRS, os.environ.get("TMPDIR", "")]
    resolved = str(path.resolve())
    return any(r and (resolved == r or resolved.startswith(r.rstrip("/") + "/")) for r in roots)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def jobs_dir(out_dir: str | Path | None = None) -> Path:
    return output_dir(out_dir) / "jobs"


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def _update_status(job_dir: Path, /, **fields: Any) -> dict[str, Any]:
    path = job_dir / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {}
    status.update(fields, updated_utc=_now())
    _write_json(path, status)
    return status


def start_job(
    kind: str,
    spec: dict[str, Any],
    *,
    launcher: str | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Create a job directory and launch the worker. Returns the initial status."""
    if kind not in KINDS:
        raise InvalidQueryError(f"Unknown job kind {kind!r}; known: {', '.join(KINDS)}.")
    launcher = (launcher or os.environ.get(LAUNCHER_ENV) or "local").lower()
    if launcher not in LAUNCHERS:
        raise InvalidQueryError(f"Unknown launcher {launcher!r}; use one of {LAUNCHERS}.")
    spec = dict(spec)
    # Resolve the output directory now, so the worker writes to the same place even if
    # it starts in another working directory (e.g. under Slurm).
    spec.setdefault("out_dir", None)
    spec["out_dir"] = str(output_dir(spec["out_dir"] or out_dir).resolve())
    if launcher == "slurm" and _node_local(Path(spec["out_dir"])):
        raise InvalidQueryError(
            f"out_dir {spec['out_dir']} is node-local storage; a Slurm job runs on another "
            "node and its results would be lost there. Leave out_dir unset (results go to "
            f"{output_dir(None)}) or use a shared filesystem path."
        )
    if kind == "batch-cutouts":
        BatchSpec(**spec)  # validate the fields before launching
    elif kind == "psf-batch":
        PSFBatchSpec(**spec)
    else:
        TargetSpec(**spec)

    job_id = f"{kind}-{datetime.now(UTC):%Y%m%dT%H%M%S}-{secrets.token_hex(2)}"
    job_dir = jobs_dir(out_dir) / job_id
    job_dir.mkdir(parents=True)
    _write_json(job_dir / "spec.json", {"kind": kind, "spec": spec})
    status = _update_status(
        job_dir,
        job_id=job_id,
        kind=kind,
        state="queued",
        launcher=launcher,
        created_utc=_now(),
        job_dir=str(job_dir),
    )

    cmd = [sys.executable, "-m", "skyhound.cli", "run-job", str(job_dir)]
    log = job_dir / "log.txt"
    if launcher == "local":
        with open(log, "ab") as fh:
            proc = subprocess.Popen(
                cmd,
                stdout=fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        return _update_status(job_dir, pid=proc.pid)

    extra = shlex.split(os.environ.get(SLURM_ARGS_ENV, ""))
    sbatch = [
        "sbatch",
        "--parsable",
        f"--job-name=aa-{job_id[-13:]}",
        f"--output={log}",
        *extra,
        f"--wrap={shlex.join(cmd)}",
    ]
    try:
        out = subprocess.run(sbatch, capture_output=True, text=True, check=True, timeout=60)
    except FileNotFoundError as exc:
        _update_status(job_dir, state="failed", error="sbatch not found")
        raise InvalidQueryError(
            "launcher='slurm' but sbatch is not available here; use launcher='local'."
        ) from exc
    except subprocess.CalledProcessError as exc:
        _update_status(job_dir, state="failed", error=exc.stderr.strip())
        raise InvalidQueryError(
            f"sbatch refused the job: {exc.stderr.strip()[:300]}. Check "
            f"{SLURM_ARGS_ENV} (partition, time limit, ...)."
        ) from exc
    slurm_id = out.stdout.strip().split(";")[0]
    status.update(_update_status(job_dir, slurm_job_id=slurm_id))
    return status


def _find_job(job_id: str, out_dir: str | Path | None) -> Path:
    job_dir = jobs_dir(out_dir) / job_id
    if not (job_dir / "status.json").exists():
        known = list_jobs(out_dir)[:10]
        raise InvalidQueryError(
            f"Unknown job {job_id!r}. Recent jobs: {[j['job_id'] for j in known]}"
        )
    return job_dir


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _slurm_state(slurm_id: str) -> str | None:
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", slurm_id, "-o", "%T"], capture_output=True, text=True, timeout=30
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


def job_status(job_id: str, *, out_dir: str | Path | None = None) -> dict[str, Any]:
    """Current status of a job (one check; does not wait)."""
    job_dir = _find_job(job_id, out_dir)
    status: dict[str, Any] = json.loads((job_dir / "status.json").read_text())
    state = status.get("state")
    if state not in FINAL_STATES:
        if status.get("launcher") == "local" and status.get("pid"):
            if not _pid_alive(int(status["pid"])):
                status = _update_status(
                    job_dir, state="failed", error="worker process ended without finishing; see log"
                )
        elif status.get("slurm_job_id"):
            scheduler = _slurm_state(str(status["slurm_job_id"]))
            status["scheduler_state"] = scheduler or "not in queue"
            if scheduler is None and state == "queued":
                status["hint"] = "Not in the queue and never started: see the log."
    log = job_dir / "log.txt"
    if status.get("state") == "failed" and log.exists():
        status["log_tail"] = log.read_text(errors="replace").splitlines()[-5:]
    return status


MAX_WAIT_S = 90.0
"""Below the ~120 s after which MCP clients give up on (or background) a tool call."""


def wait_for_job(
    job_id: str, wait_s: float, *, out_dir: str | Path | None = None, poll_s: float = 2.0
) -> dict[str, Any]:
    """Wait up to ``wait_s`` (at most 90 s) for the job to finish, then return its status.

    Lets an agent wait with one call instead of sleeping or polling in a loop.
    """
    deadline = time.monotonic() + max(0.0, min(float(wait_s), MAX_WAIT_S))
    status = job_status(job_id, out_dir=out_dir)
    while status.get("state") not in FINAL_STATES and time.monotonic() < deadline:
        time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))
        status = job_status(job_id, out_dir=out_dir)
    return status


def list_jobs(out_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Known jobs, newest first."""
    root = jobs_dir(out_dir)
    if not root.exists():
        return []
    statuses = []
    for path in root.glob("*/status.json"):
        try:
            statuses.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(statuses, key=lambda s: s.get("created_utc", ""), reverse=True)


def cancel_job(job_id: str, *, out_dir: str | Path | None = None) -> dict[str, Any]:
    job_dir = _find_job(job_id, out_dir)
    status = job_status(job_id, out_dir=out_dir)
    if status.get("state") in FINAL_STATES:
        return status
    if status.get("slurm_job_id"):
        subprocess.run(["scancel", str(status["slurm_job_id"])], check=False, timeout=30)
    elif status.get("pid"):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(int(status["pid"]), signal.SIGTERM)
    return _update_status(job_dir, state="cancelled")


def run_job(job_dir: str | Path) -> int:
    """Worker entry point (``skyhound run-job``). Returns an exit code."""
    job_dir = Path(job_dir)
    spec_data = json.loads((job_dir / "spec.json").read_text())
    _update_status(job_dir, state="running", started_utc=_now(), host=os.uname().nodename)
    try:
        if spec_data["kind"] == "target-cutouts":
            _update_status(job_dir, progress={"stage": "fetching cutouts"})
            result = run_target_cutouts(TargetSpec(**spec_data["spec"]))
            _update_status(job_dir, state="done", finished_utc=_now(), result=result.summary())
            return 0

        def progress(p: dict[str, Any]) -> None:
            _update_status(job_dir, progress=p)

        if spec_data["kind"] == "psf-batch":
            psfs = run_psf_batch(PSFBatchSpec(**spec_data["spec"]), progress=progress)
            _update_status(job_dir, state="done", finished_utc=_now(), result=psfs.summary())
            return 0
        if spec_data["kind"] != "batch-cutouts":
            raise InvalidQueryError(f"Unknown job kind {spec_data['kind']!r}")
        summary = run_batch_cutouts(BatchSpec(**spec_data["spec"]), progress=progress)
    except Exception as exc:
        traceback.print_exc()
        _update_status(
            job_dir,
            state="failed",
            finished_utc=_now(),
            error=f"{type(exc).__name__}: {short_message(exc, 400)}",
        )
        return 1
    _update_status(job_dir, state="done", finished_utc=_now(), result=summary.summary())
    return 0
