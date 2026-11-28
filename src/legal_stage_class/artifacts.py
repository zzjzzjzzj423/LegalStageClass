"""Only the run artifacts needed to reproduce a minimal experiment."""

from __future__ import annotations

import shutil
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .util import write_json, write_jsonl


def write_run(run_root: Path, run_id: str, *, manifest: dict[str, Any], rankings: list[dict[str, Any]], metrics: dict[str, Any], latency_cost: list[dict[str, Any]], provider_ledger: list[dict[str, Any]]) -> Path:
    run_root = run_root.resolve()
    destination = run_root / run_id
    if not run_id or Path(run_id).name != run_id or destination.resolve().parent != run_root:
        raise ValueError("run_id must be a directory name inside run_root")
    if destination.exists():
        raise ValueError(f"run directory already exists: {destination}")
    run_root.mkdir(parents=True, exist_ok=True)
    staging = run_root / f".{run_id}.{uuid.uuid4().hex}.tmp"
    staging.mkdir(parents=True)
    try:
        manifest = {**manifest, "completed_at": datetime.now(UTC).isoformat()}
        write_json(staging / "manifest.json", manifest)
        write_jsonl(staging / "rankings.jsonl", rankings)
        write_json(staging / "metrics.json", metrics)
        write_jsonl(staging / "latency_cost.jsonl", latency_cost)
        write_jsonl(staging / "provider_ledger.jsonl", provider_ledger)
        # Windows can briefly lock a directory immediately after its files are closed.
        for attempt in range(5):
            try:
                staging.rename(destination)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 4 or destination.exists():
                    raise
                time.sleep(0.05 * (attempt + 1))
    except BaseException:
        if staging.resolve() == staging:
            shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination
