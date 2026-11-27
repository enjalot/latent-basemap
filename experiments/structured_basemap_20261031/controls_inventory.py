"""Read-only completion inventory; cannot authorize phase B.

Run only after every registered production task is terminal. This verifies
required bytes and receipt identities, not the scientific interpretation or
independent review. Its metadata work is separately charged to A closeout.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json
import os
import shutil
import sys
import time
import signal
import resource
import traceback
from datetime import datetime

from .durable_common import ROOT, GIB, bind, read, sha, immutable, write, now
from . import controls_inventory_checks as joins


REG = ROOT / "registrations/phase-a-execution-v1.json"
MANIFEST = ROOT / "registrations/phase-a-production-specs-v1.json"


class Audit:
    def __init__(self):
        self.checked = {}
        self.errors = []

    def require(self, condition, explanation):
        if not condition:
            self.errors.append(explanation)
        return bool(condition)

    def binding(self, value):
        path = Path(value["path"])
        expected = value["sha256"]
        key = (str(path), expected)
        if key in self.checked:
            return self.checked[key]["valid"]
        if not path.is_file():
            record = {"path": str(path), "expected_sha256": expected, "valid": False, "reason": "missing"}
        else:
            observed = sha(path)
            record = {"path": str(path), "expected_sha256": expected, "observed_sha256": observed,
                      "bytes": path.stat().st_size, "valid": observed == expected}
        self.checked[key] = record
        self.require(record["valid"], "Required artifact missing/changed: " + str(path))
        return record["valid"]

    def nested(self, value, skip_keys=()):
        if isinstance(value, dict):
            if "path" in value and "sha256" in value:
                self.binding(value)
            for key, child in value.items():
                if key not in skip_keys:
                    self.nested(child, skip_keys)
        elif isinstance(value, list):
            for child in value:
                self.nested(child, skip_keys)


def inspect(audit):
    reg, manifest = read(REG), read(MANIFEST)
    terminal, barrier = joins.barrier(audit, reg, manifest)
    # Only after the complete control-plane barrier may artifacts be read.
    audit.nested(reg["sources"])
    science = read(reg["science"]["path"])
    joins.checkpoint(audit)
    for path, receipt, spec in terminal:
        audit.require(receipt["id"] == spec["id"] and receipt["phase"] == "A", "Wrong job receipt identity: " + str(path))
        audit.require(receipt["status"] == "complete", "Production job not complete: " + spec["id"])
        if audit.binding(receipt["spec"]):
            audit.require(read(receipt["spec"]["path"]) == spec, "Executed spec changed: " + spec["id"])
        audit.require({b["path"] for b in receipt["outputs"]} == set(spec["outputs"]), "Missing mandatory output: " + spec["id"])
        audit.nested(receipt["outputs"])
        for output in receipt["outputs"]:
            if Path(output["path"]).suffix == ".json" and Path(output["path"]).exists():
                record = read(output["path"])
                audit.require(record.get("status") == "complete", "Output status is not complete: " + output["path"])
                if "per_point" in record:
                    audit.nested(record["per_point"])
                # Transitive required products are selected below. Historical
                # fit records also name explicitly retired checkpoints.
        if spec["argv"][2].endswith(".contrasts"):
            joins.comparison(audit, spec, reg, science)

    fits = []
    retirements = []
    for cell in reg["cells"]:
        path = ROOT / "phase-a/fits" / cell["id"] / "fit.json"
        if not path.exists():
            audit.require(False, "Missing full fit: " + cell["id"])
            continue
        fit = read(path)
        audit.require(fit["cell"] == cell, "Fit cell differs from registration: " + cell["id"])
        audit.require(fit["successful_updates"] == 650874 and fit["scientific_horizon_status"] == "complete", "Incomplete scientific horizon: " + cell["id"])
        audit.require(fit["actual_n"] == 2000000 and fit["inference_reload_exact"], "Population/reload qualification failed: " + cell["id"])
        audit.require(set(fit["inference_models"]) == {"323102", "650874"}, "Required inference states differ: " + cell["id"])
        audit.require(fit["init_state_sha256"] == reg["initialization_fingerprints"][str(cell["width"])], "Initializer mismatch: " + cell["id"])
        for key in ("source_roles", "graph", "edges", "exposure_counts", "curves", "inference_models", "latest_resume_checkpoint"):
            audit.nested(fit[key])
        curve_updates = []
        for binding in fit["curves"]:
            curve = read(binding["path"])
            audit.require(curve["status"] == "complete", "Incomplete curve: " + binding["path"])
            curve_updates.append(curve["successful_updates"])
            audit.require(set(curve["panels"]) == {"fitted", "calibration"} and curve["rng_preserved"], "Curve panel/RNG identity mismatch")
            audit.nested(curve)
        audit.require(curve_updates == [65087, 162718, 323102, 325437, 488156, 650874], "Scheduled curve roster mismatch")
        for retired in fit["retired_checkpoints"]:
            audit.require(not Path(retired["path"]).exists(), "Owned old checkpoint retirement incomplete: " + retired["path"])
            retirements.append(retired)
        fits.append({"cell": cell, "fit": bind(path), "successful_updates": fit["successful_updates"],
                     "inference_models": fit["inference_models"], "resume": fit["latest_resume_checkpoint"],
                     "reload_exact": fit["inference_reload_exact"]})

    profiles = []
    for path_string, binding in reg["inherited_profiles"].items():
        if audit.binding(binding):
            profile = read(path_string)
            audit.require(profile["status"] == "complete", "Incomplete inherited profile: " + path_string)
            for key in ("per_query", "model", "fit", "projection", "truth", "evaluation"):
                audit.binding(profile[key])
            joins.profile(audit, Path(path_string), reg)
            profiles.append(binding)
    for name, job in reg["profile_jobs"].items():
        path = ROOT / "phase-a/scores" / (name + ".json")
        if path.exists():
            profile = read(path)
            audit.require(profile["status"] == "complete", "Incomplete2M profile: " + name)
            for key in ("per_query", "model", "fit", "projection", "truth", "evaluation"):
                audit.binding(profile[key])
            joins.profile(audit, path, reg)
            profiles.append(bind(path))
        else:
            audit.require(False, "Missing2M profile: " + name)
    audit.require(len(profiles) == 128, "Expected96 inherited common/dose plus32new profiles")
    for target in reg["targets"].values():
        for binding in target.values():
            if audit.binding(binding):
                record = read(binding["path"])
                if "gate_passed" in record:
                    for key in ("graph_ids", "graph_distances", "audit_rows", "roles", "training_role"):
                        audit.nested(record[key])
                else:
                    for key in ("graph", "edges", "manifest"):
                        audit.nested(record[key])
                audit.require(record["status"] == "complete", "Invalid actual2M target")
                if "gate_passed" in record:
                    audit.require(record["gate_passed"], "Source graph qualification failed")
    for dataset in ("openalex", "monet"):
        for path in (ROOT / "phase-a/data" / dataset / "projections-n2000000-v1/complete.json",
                     ROOT / "phase-a/learning" / (dataset + ".json")):
            record = read(path)
            audit.require(record["status"] == "complete", "Missing projection/learning completion")
            if "models" in record:
                audit.nested(record["models"])
            else:
                # Its upstream inherited fit metadata names retired historical
                # files; the required retained curves/exposure were audited by
                # the producing stage, not all obsolete historical entries.
                audit.require(record["dataset"] == dataset and record["registration"] == bind(REG) and record["gates"] == science["gates"], "Learning identity/gates mismatch")
                audit.require([(v["cell"]["n"], v["cell"]["width"]) for v in record["cells"]] == joins.CELLS, "Learning six-cell roster mismatch")
                audit.binding(record["panels"])
                for item in record["cells"]:
                    audit.binding(item["fit"])
                    fit = read(item["fit"]["path"])
                    audit.require(item["cell"] == fit["cell"] and item["exposure_counts"] == fit["exposure_counts"] and [v["receipt"] for v in item["curves"]] == fit["curves"], "Learning upstream curve/exposure join mismatch")
                    audit.nested(item["exposure_counts"])
                    audit.nested(item["curves"])
    table_path = ROOT / "phase-a/report/capacity-table.json"
    table = read(table_path)
    audit.require(table["status"] == "complete" and table["profile_count"] == 96, "Capacity table incomplete")
    expected = [bind(joins.score_path(c["dataset"], c["support"], c["width"], c["update"], c["policy"], c["references"])) for c in science["profiles"]]
    audit.require(len(expected) == 96 and table["profiles"] == expected and table["registration"] == bind(REG), "Capacity table exact input roster mismatch")
    audit.nested(table)
    retirements.extend(joins.inherited_retirements(audit, science))

    # Check no numerical control worker remains alive, even if all receipts
    # have been written. PID/start-time checks are the reviewed controller's.
    from . import operations_v2 as operations
    live_a = []
    for path in (ROOT / "jobs").glob("*/state.json"):
        state = read(path)
        if state["phase"] == "A" and (operations.owned_group_alive(state) or operations.alive(state.get("controller", {}))):
            live_a.append(state["id"])
    audit.require(not live_a, "Live numerical A jobs remain")
    final_barrier = joins.no_a_work(audit)
    owned = []
    inodes = set()
    physical = 0
    for path in sorted((ROOT / "phase-a").rglob("*")):
        if path.is_file():
            stat = path.stat()
            inode = (stat.st_dev, stat.st_ino)
            if inode not in inodes:
                physical += stat.st_blocks * 512
                inodes.add(inode)
            owned.append({"path": str(path), "bytes": stat.st_size,
                          "allocated_bytes": stat.st_blocks * 512})
    resources = operations.spending("A")
    audit.require(resources["gpu_stage_seconds"] <= 16 * 3600, "A GPU ceiling exceeded")
    audit.require(resources["cpu_seconds"] <= 180 * 3600, "A CPU ceiling exceeded")
    audit.require(operations.usage() <= 9 * GIB, "A physical ceiling exceeded")
    audit.require(operations.owned_usage("A") <= 6 * GIB, "A final retained bytes exceed6GiB; no scratch retirement inferred")
    audit.require(operations.retained_commitment("A") <= 6, "A retained commitment ceiling exceeded")
    free = {volume: shutil.disk_usage(volume).free for volume in ("/data", "/data2")}
    audit.require(all(value >= 60 * GIB for value in free.values()), "Per-volume free floor violated")
    return {
             "registration": bind(REG), "specification_manifest": bind(MANIFEST),
             "completion_barrier": barrier, "final_work_barrier": final_barrier,
             "core_review": manifest["core_review"], "queue_review": bind(joins.QUEUE_REVIEW), "admission": bind(joins.ADMISSION),
             "production_statuses": dict(Counter(item[1]["status"] for item in terminal)),
             "receipts": [bind(item[0]) for item in terminal], "fits": fits, "profiles": profiles,
             "targets": reg["targets"], "capacity_table": bind(table_path),
             "recorded_fit_retirements": retirements, "owned_phase_a_files": owned,
             "phase_a_numerical_allocated_bytes": physical, "whole_root_allocated_bytes": operations.usage(),
             "resource_snapshot": resources, "free_bytes": free, "live_a_count": len(live_a),
             "storage_scope": "Current retained/physical snapshot; historical monitored peaks are in bound attempt receipts. No scratch retirement inferred."}


def inventory(destination):
    # External metadata invocation, never a scheduler job: no live-job
    # exception can conceal a numerical worker during the completion check.
    destination = Path(destination).resolve()
    assert destination.is_relative_to(ROOT / "audits") and not destination.exists()
    charge = ROOT / "accounting" / ("A-closeout-inventory-" + destination.name)
    assert not charge.exists(), "Every invocation requires a new audit identity"
    started = time.monotonic()
    audit, products = Audit(), {}
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    def timed_out(signum, frame):
        raise RuntimeError("External audit exceeded its1800second bound")
    signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(1800)
    try:
        from . import operations_v2 as operations
        audit.require(operations.spending("A")["cpu_seconds"] + 1865 <= 180 * 3600, "Insufficient A closeout CPU budget")
        report_stop = datetime.fromisoformat(read(ROOT / "state.json")["phase_a_report_stop_utc"]).timestamp()
        audit.require(time.time() + 1865 < report_stop, "Complete bounded external audit does not fit frozen report stop")
        joins.checkpoint(audit)
        # Persist conservative ownership before byte traversal. A killed audit
        # leaves its whole bounded reservation charged until separate review.
        write(charge, dict(phase="A", category="closeout_metadata_audit", cpu_seconds=1865,
            gpu_stage_seconds=0, status="running_full_bound_charged", auditor=bind(__file__),
            identity_checks=bind(joins.__file__), audit_destination=str(destination), started_utc=now(),
            basis="Conservative complete1865second one-core bound pending normal settlement; no automatic retry."))
        products = inspect(audit)
    except Exception as exc:
        audit.require(False, type(exc).__name__ + ": " + str(exc))
        products["exception_traceback"] = traceback.format_exc()
    finally:
        signal.alarm(0)
    elapsed = time.monotonic() - started
    # A hard finalization stop preserves the bound even if serialization or
    # filesystem work hangs. Missing final audit output is a failed closeout,
    # never an approval. The5second margin covers exit/accounting overhead.
    signal.signal(signal.SIGALRM, lambda signum, frame: os._exit(124))
    signal.alarm(60)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # The fixed65s finalization allowance is conservatively spent, not an
    # outstanding reservation. Charge first so the final snapshot includes it.
    write(charge, dict(phase="A", category="closeout_metadata_audit", cpu_seconds=elapsed + 65,
        gpu_stage_seconds=0, allocated_workers=1, measured_process_cpu_seconds=usage.ru_utime + usage.ru_stime,
        status="settled_with_bounded_finalization_allowance",
        auditor=bind(__file__), identity_checks=bind(joins.__file__), audit_destination=str(destination), completed_utc=now(),
        basis="Measured audit wall duration on one allocated core plus65seconds; finalization hard-stops at60seconds. Failed audit charged. External metadata/byte checks only."))
    products["own_closeout_charge"] = bind(charge)
    try:
        from . import operations_v2 as operations
        products["resource_snapshot_including_audit_charge"] = operations.spending("A")
        r = products["resource_snapshot_including_audit_charge"]
        audit.require(r["cpu_seconds"] <= 180 * 3600 and r["gpu_stage_seconds"] <= 16 * 3600, "A resource ceiling exceeded")
    except Exception as exc:
        audit.require(False, "Final resource reconciliation failed: " + repr(exc))
    value = dict(schema="controls-required-inventory-v2", status="passed" if not audit.errors else "failed",
        auditor=bind(__file__), identity_checks=bind(joins.__file__), binding_checks=list(audit.checked.values()), errors=audit.errors,
        elapsed_seconds_before_finalization=elapsed, completed_utc=now(), **products)
    value["scope"] = "Metadata/byte audit only. Zero outstanding A work required for pass; no numerical recomputation or scientific completion approval. Later synthesis/review charges require final closeout reconciliation. No state/queue modified."
    immutable(destination, value)
    signal.alarm(0)
    return value["status"]


if __name__ == "__main__":
    print(inventory(sys.argv[1]))
