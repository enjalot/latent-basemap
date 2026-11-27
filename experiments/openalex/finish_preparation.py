"""Finish identity auditing and discovery after the active gather exits.

This supervisor never launches a map fit or promotes a sampling policy. Failed
dependencies stop the sequence and preserve their logs for inspection.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from prepare import ROOT, write_json


def run(root, gather_pid):
    path = root / "preparation-supervisor.json"
    script = Path(__file__).resolve().parent
    started = time.monotonic()
    identity = json.loads((root / "candidate-pool/worker.json").read_text())
    if identity["pid"] != gather_pid:
        raise ValueError("Supervisor PID differs from recorded gather worker")
    def still_running():
        try:
            return (Path("/proc", str(gather_pid), "stat").read_text().split()[21]
                    == identity["proc_start_ticks"])
        except (FileNotFoundError, ProcessLookupError):
            return False
    def state(stage, **extra):
        write_json(path, {"stage": stage, "gather_pid": gather_pid,
                          "updated_utc": datetime.now(timezone.utc).isoformat(),
                          "elapsed_seconds": time.monotonic() - started, **extra})
    try:
        state("waiting_for_gather")
        while still_running():
            if time.monotonic() - started > 4 * 3600:
                raise TimeoutError("Four-hour preparation wait expired; gather left untouched")
            time.sleep(10)
            state("waiting_for_gather")
        completed = root / "candidate-pool/complete.json"
        if not completed.exists() or json.loads(completed.read_text())["status"] != "complete":
            raise RuntimeError("Gather exited without a completed candidate store")
        for name, command in [("identity_audit", "audit_pool.py"), ("cluster_discovery", "cluster_sample.py")]:
            state(name)
            with (root / f"{name}.log").open("x") as log:
                result = subprocess.run([sys.executable, str(script / command), "--root", str(root)],
                                        stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{name} stopped with exit {result.returncode}; inspect {name}.log")
        state("preparation_complete", maps="not_trained", sampling_policy="not_quality_selected",
              next="Compare uniform and cluster-aware supports under matched graph/model validation before fitting the six full-corpus heads")
    except BaseException as exc:
        state("stopped", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--gather-pid", type=int, required=True)
    args = parser.parse_args()
    run(args.root, args.gather_pid)
