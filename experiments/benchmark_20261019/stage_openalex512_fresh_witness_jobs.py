"""Stage fresh OA512 N2/U2-d scalar-witness jobs from accepted public summaries.

This preparer reads summary metadata and verifies its bound input hashes. It
never loads rank/value arrays. The generated exact_map_rank_witness jobs check
four existing public queries against saved rank intervals; they do not rescore
all queries or access test roles.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
METHODS = ("N2", "U2-d")
ROLE_DIRS = {"dev_queries": "dev", "fitted_train_prefix4096": "fitted"}
REFERENCE_DIRS = {
    "ref-train-512k": "ref-train-512k",
    "ref-heldout": "ref-heldout",
    "3x-train-512k": "3x-train-512k",
}
SCORE_ROOT = ROOT / "scores-rowwise-v1/512k"
OUTPUT_DIR = ROOT / "reports/score-reviews/openalex512k-fresh-witness-v3"
SPECS_DIR = ROOT / "jobs/specs/openalex512k-fresh-witness-v3"
REPO = Path("/home/enjalot/code/latent-basemap")
WITNESS_IMPL = REPO / "experiments/benchmark_20261019/exact_map_rank_witness.py"
ROLE_DIR = ROOT / "datasets/openalex-denseon/roles-rowwise-v1"
FITTED_INPUTS = ROOT / "scores-rowwise-v1/inputs"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record(path: Path) -> dict:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def stage() -> dict:
    if SPECS_DIR.exists() or OUTPUT_DIR.exists():
        raise FileExistsError("fresh witness plan output already exists")
    SPECS_DIR.mkdir(parents=True)
    plan_entries = []
    coordinate_inputs = {}
    for method in METHODS:
        for role, role_dir in ROLE_DIRS.items():
            for source_panel, panel_dir in REFERENCE_DIRS.items():
                summary_path = SCORE_ROOT / method / role_dir / panel_dir / "summary.json"
                summary = json.loads(summary_path.read_text())
                user = summary["identity"]["config"]["user"]
                identity = summary["comparison_identity"]
                if (identity.get("method") != method
                        or identity.get("query_role") != role
                        or identity.get("reference_panel") != source_panel
                        or identity.get("training_rows") != 524_288
                        or identity.get("map_dimensions") != 2):
                    raise ValueError(f"unexpected legacy OA panel identity: {summary_path}")
                coordinate_sha = user.get("coordinate_sha256", {})
                input_sha = summary["identity"]["input_sha256"]
                query_map_path = next(
                    (Path(p) for p, digest in input_sha.items()
                     if digest == coordinate_sha.get("query")), None
                )
                reference_map_path = next(
                    (Path(p) for p, digest in input_sha.items()
                     if digest == coordinate_sha.get("reference")), None
                )
                if query_map_path is None or reference_map_path is None:
                    raise ValueError(f"coordinate paths are not bound by summary: {summary_path}")
                role_identity = summary["source_role_identity"]
                if role == "fitted_train_prefix4096":
                    # The score summary records the exact ordered 4096-ID input;
                    # accept it only when its path is unique and hash-bound there.
                    query_id_candidates = [Path(p) for p in input_sha
                                           if "train512k-prefix4096.ids" in p]
                    if len(query_id_candidates) != 1:
                        raise ValueError(f"expected one bound fitted-prefix ID file: {summary_path}")
                    query_ids_path = query_id_candidates[0]
                    canonical_train_ids = np.load(
                        ROLE_DIR / "train_512k.stable_ids.npy", mmap_mode="r",
                        allow_pickle=False)
                    fitted_ids = np.load(query_ids_path, mmap_mode="r", allow_pickle=False)
                    if (fitted_ids.shape != (4096,)
                            or not np.array_equal(fitted_ids.astype(np.int64),
                                                  canonical_train_ids[:4096].astype(np.int64))):
                        raise ValueError(f"fitted query IDs are not the registered train prefix: {query_ids_path}")
                else:
                    query_ids_path = Path(role_identity["query"]["ids_path"])
                reference_roles = role_identity["reference_roles"]
                if len(reference_roles) == 1:
                    reference_ids_path = Path(reference_roles[0]["ids_path"])
                    reference_receipt_path = None
                else:
                    reference_receipt_path = FITTED_INPUTS / method / "512k" / "reference-panel-inputs.receipt.json"
                    panel_receipt = json.loads(reference_receipt_path.read_text())
                    derived_ids = panel_receipt["derived_ids"]
                    reference_ids_path = Path(derived_ids["path"] if isinstance(derived_ids, dict)
                                              else derived_ids)
                    if ((panel_receipt.get("reference_panel") is not None
                         and panel_receipt.get("reference_panel") != source_panel)
                            or (panel_receipt.get("method") is not None
                                and panel_receipt.get("method") != method)
                            or (panel_receipt.get("training_rows") is not None
                                and panel_receipt.get("training_rows") != 524_288)):
                        raise ValueError(f"reference-panel receipt identity mismatch: {reference_receipt_path}")
                    components = panel_receipt.get("components", [])
                    if len(components) != len(reference_roles):
                        raise ValueError(f"reference-panel component count mismatch: {summary_path}")
                    for component, source_role in zip(components, reference_roles, strict=True):
                        id_path = component.get("ids_path", component.get("ids"))
                        if (component.get("role") != source_role["role"]
                                or Path(id_path) != Path(source_role["ids_path"])
                                or component.get("rows") != source_role["rows"]):
                            raise ValueError(f"reference-panel component order mismatch: {summary_path}")
                if str(reference_ids_path) not in input_sha:
                    raise ValueError(f"reference IDs are not bound by score summary: {summary_path}")
                if sha256(reference_ids_path) != input_sha[str(reference_ids_path)]:
                    raise ValueError(f"bound reference IDs changed: {reference_ids_path}")
                truth_dir = Path(summary["truth_dir"])
                out = OUTPUT_DIR / f"{method}-{role}-{source_panel}.json"
                if out.exists():
                    raise FileExistsError(out)
                qmap = np.load(query_map_path, mmap_mode="r", allow_pickle=False)
                rmap = np.load(reference_map_path, mmap_mode="r", allow_pickle=False)
                qids = np.load(query_ids_path, mmap_mode="r", allow_pickle=False)
                rids = np.load(reference_ids_path, mmap_mode="r", allow_pickle=False)
                expected_reference_count = int(identity["reference_count"])
                if (qmap.ndim != 2 or qmap.shape[0] != 4096
                        or rmap.ndim != 2 or rmap.shape[1] != qmap.shape[1]
                        or rmap.shape[0] != expected_reference_count
                        or qids.shape != (4096,) or rids.shape != (expected_reference_count,)):
                    raise ValueError(f"witness input headers disagree with registered counts: {summary_path}")
                args = [
                    "/home/enjalot/code/latent-basemap/.venv/bin/python",
                    "-m", "experiments.benchmark_20261019.exact_map_rank_witness",
                    "--summary", str(summary_path.resolve()),
                    "--query-map", str(query_map_path.resolve()),
                    "--reference-map", str(reference_map_path.resolve()),
                    "--query-ids", str(query_ids_path.resolve()),
                    "--reference-ids", str(reference_ids_path.resolve()),
                    "--truth-dir", str(truth_dir.resolve()),
                    "--out", str(out.resolve()),
                ]
                job_id = f"openalex512k-{method}-{role}-{source_panel}-fresh-witness-v3"
                spec = {
                    "id": job_id,
                    "argv": args,
                    "threads": 1,
                    "memory_gib": 1,
                    "seconds": 600,
                    "disk_gib": 0.05,
                    "gpu": False,
                    "is_fit": False,
                    "expected_outputs": [str(out.resolve())],
                    "env": {},
                }
                spec_path = SPECS_DIR / f"{job_id}.job.json"
                spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
                for path in (summary_path, query_map_path, reference_map_path,
                             query_ids_path, reference_ids_path,
                             truth_dir / "offsets.i64.npy", truth_dir / "ids.i64.npy",
                             summary_path.parent / summary["arrays"]["rank_strictly_closer"],
                             summary_path.parent / summary["arrays"]["rank_tie_count"]):
                    coordinate_inputs[str(path.resolve())] = record(path)
                if reference_receipt_path is not None:
                    coordinate_inputs[str(reference_receipt_path.resolve())] = record(reference_receipt_path)
                plan_entries.append({
                    "job_spec": record(spec_path),
                    "summary": record(summary_path),
                    "method": method,
                    "query_role": role,
                    "source_reference_panel": source_panel,
                    "output": str(out.resolve()),
                    "public_only": True,
                    "scope": "four exhaustive scalar queries; existing public score arrays and coordinates independently verified; no full-score recomputation",
                })
    OUTPUT_DIR.mkdir(parents=True)
    plan = {
        "schema": "openalex512k-fresh-scalar-witness-plan-v3",
        "status": "prepared_for_manager_admission",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_id": "openalex-denseon",
        "training_rows": 524_288,
        "method_count": len(METHODS),
        "roles": list(ROLE_DIRS),
        "reference_count": len(REFERENCE_DIRS),
        "job_count": len(plan_entries),
        "jobs": plan_entries,
        "bound_input_file_count": len(coordinate_inputs),
        "bound_input_files": list(coordinate_inputs.values()),
        "test_rows_or_vectors_opened": False,
        "source_vector_values_read": False,
        "witness_implementation": record(WITNESS_IMPL),
        "source_vectors_not_accessed": True,
        "existing_public_coordinate_and_rank_arrays_hashed": True,
    }
    plan_path = SPECS_DIR / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return {"plan": record(plan_path), "jobs": len(plan_entries),
            "specs_dir": str(SPECS_DIR.resolve()), "outputs_dir": str(OUTPUT_DIR.resolve())}


if __name__ == "__main__":
    print(json.dumps(stage(), indent=2, sort_keys=True))
