"""Stage MiniLM-v5 U2-n60 public score inputs, specs, and witness jobs.

The staging operation reads only accepted saved 2D coordinates, the audited
role selectors/IDs, and source-truth receipts. It never opens source vectors or
test-role values. All generated artifacts are write-once.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
DATASET = "minilm-mix"
TRAINING_ROWS = 524288
METHOD = "U2-n60"
MANIFEST = ROOT / "datasets/minilm-mix/roles-v5/manifest.json"
AUDIT = ROOT / "reports/minilm-mix-role-independent-audit-v5d.json"
FIT = ROOT / "matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/512k/U2-n60/receipt.json"
FIT_REVIEW = ROOT / "reports/minilm-mix-rowwise-v5-512k-U2-n60-manager-fit-review-v1.json"
PROJECTION = ROOT / "matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/512k/U2-n60/projection-only-rowwise-v3-public-search/receipt.json"
TRUTH_DEV = ROOT / "truth-rowwise-v5/minilm-mix-rowwise-v5-512k-dev-core/minilm-mix"
TRUTH_FITTED = ROOT / "truth-rowwise-v5/minilm-mix-rowwise-v5-512k-fitted-core/minilm-mix"
TEMPLATE_DIR = ROOT / "jobs/specs/minilm-mix-rowwise-v5-512k-U2-d-public-v3"
WITNESS_TEMPLATE_DIR = ROOT / "jobs/specs/minilm-mix-rowwise-v5-512k-U2-d-public-v3-witnesses"
OUTPUT_INPUTS = ROOT / "scores-rowwise-v9/inputs/minilm-mix/U2-n60-v5/512k"
OUTPUT_SCORE_SPECS = ROOT / "jobs/specs/minilm-mix-rowwise-v5-512k-U2-n60-public-v5"
OUTPUT_WITNESS_SPECS = ROOT / "jobs/specs/minilm-mix-rowwise-v5-512k-U2-n60-public-v5-witnesses"
SCORE_ROOT = ROOT / "scores-rowwise-v9/minilm-mix/512k/U2-n60-v5"
WITNESS_ROOT = ROOT / "reports/score-reviews/minilm-mix-rowwise-v5-512k-U2-n60-public-witnesses-v3"
INVENTORY = ROOT / "reports/score-reviews/minilm-mix-rowwise-v5-U2-n60-public-score-job-inventory-v3.json"
WITNESS_INVENTORY = ROOT / "reports/score-reviews/minilm-mix-rowwise-v5-U2-n60-public-witness-inventory-v3.json"
STAGE_RECEIPT = ROOT / "reports/score-reviews/minilm-mix-rowwise-v5-U2-n60-public-stage-receipt-v3.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump_new(path: Path, obj) -> None:
    if path.exists():
        raise FileExistsError(f"write-once artifact already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _role_file(manifest_path: Path, manifest: dict, key: str, role: str) -> Path:
    p = Path(manifest[key][role])
    return (p if p.is_absolute() else manifest_path.parent / p).resolve()


def _load_bound(path: Path, expected: str) -> dict:
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"input receipt changed or missing: {path}")
    return json.loads(path.read_text())


def build() -> dict:
    for p in (MANIFEST, AUDIT, FIT, FIT_REVIEW, PROJECTION):
        if not p.is_file():
            raise FileNotFoundError(p)
    manifest = json.loads(MANIFEST.read_text())
    audit = json.loads(AUDIT.read_text())
    fit = json.loads(FIT.read_text())
    review = json.loads(FIT_REVIEW.read_text())
    projection = json.loads(PROJECTION.read_text())
    expected_manifest_id = "59dbe0122f60b0f7caef1b21198eb94359b954cb02a24bab5827e62faf16b5a4"
    if manifest.get("dataset_id") != DATASET or manifest.get("manifest_id") != expected_manifest_id:
        raise ValueError("MiniLM v5 role manifest identity mismatch")
    if audit.get("status") != "passed" or audit.get("failures") or audit.get("manifest_id") != expected_manifest_id:
        raise ValueError("MiniLM v5 independent role audit is not passed/bound")
    if fit.get("status") != "complete" or fit.get("method") != METHOD or int(fit.get("training_size", -1)) != TRAINING_ROWS:
        raise ValueError("fit receipt is not the accepted U2-n60 512K fit")
    if review.get("status") != "passed" or review.get("failures") or review.get("dataset") != DATASET or review.get("method") != METHOD:
        raise ValueError("fit review is not passed/bound to U2-n60")
    if projection.get("status") != "complete" or projection.get("projection_only") is not True or projection.get("method") != METHOD:
        raise ValueError("projection receipt is not completed U2-n60 public insertion")
    if projection.get("fit_receipt_sha256") != sha(FIT) or projection.get("role_manifest_id") != expected_manifest_id:
        raise ValueError("projection does not link to accepted fit/manifest")

    # Existing outputs are forbidden to keep the packet immutable.
    for p in (OUTPUT_INPUTS, OUTPUT_SCORE_SPECS, OUTPUT_WITNESS_SPECS, SCORE_ROOT, WITNESS_ROOT, INVENTORY, WITNESS_INVENTORY, STAGE_RECEIPT):
        if p.exists():
            raise FileExistsError(p)

    train_path = Path(fit["coordinates"]["train"]["path"]).resolve()
    role_paths = {
        "dev_queries": Path(projection["projection_roles"]["dev_queries"]["path"]).resolve(),
        "ref_heldout": Path(projection["projection_roles"]["ref_heldout"]["path"]).resolve(),
        "proj_1m": Path(projection["projection_roles"]["projection"]["path"]).resolve(),
        "train_512k": train_path,
    }
    role_ids = {}
    role_selectors = {}
    for role, coordinates in role_paths.items():
        coord = np.load(coordinates, mmap_mode="r", allow_pickle=False)
        expected_rows = int(manifest["role_sizes"][role])
        if coord.dtype != np.float32 or coord.ndim != 2 or coord.shape != (expected_rows, 2) or not np.isfinite(coord).all():
            raise ValueError(f"coordinate role shape/dtype/finite mismatch: {role}")
        record = fit["coordinates"]["train"] if role == "train_512k" else projection["projection_roles"]["projection" if role == "proj_1m" else role]
        if sha(coordinates) != record["sha256"]:
            raise ValueError(f"coordinate role receipt hash mismatch: {role}")
        ids_path = _role_file(MANIFEST, manifest, "role_id_arrays", role)
        selector_path = _role_file(MANIFEST, manifest, "role_arrays", role)
        if sha(ids_path) != manifest["role_id_sha256"][role] or sha(selector_path) != manifest["role_array_sha256"][role]:
            raise ValueError(f"audited role selector/ID digest mismatch: {role}")
        ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        if len(ids) != expected_rows:
            raise ValueError(f"role ID count mismatch: {role}")
        role_ids[role] = (ids_path, ids)
        role_selectors[role] = selector_path

    OUTPUT_INPUTS.mkdir(parents=True)
    qdir = OUTPUT_INPUTS / "queries"
    qdir.mkdir()
    query_artifacts = {}
    for query_role, source_role in (("dev_queries", "dev_queries"), ("fitted_train_prefix4096", "train_512k")):
        qcoords = np.load(role_paths[source_role], mmap_mode="r", allow_pickle=False)
        count = len(qcoords) if query_role == "dev_queries" else 4096
        qids_path, qids = role_ids[source_role]
        cpath = qdir / f"{query_role}.coordinates.f32.npy"
        ipath = qdir / f"{query_role}.ids.i64.npy"
        np.save(cpath, np.asarray(qcoords[:count], dtype=np.float32), allow_pickle=False)
        np.save(ipath, np.asarray(qids[:count], dtype=np.int64), allow_pickle=False)
        query_artifacts[query_role] = {"source_role": source_role, "prefix_rows": count if query_role.startswith("fitted") else None,
            "coordinates": {"path": str(cpath), "sha256": sha(cpath)}, "ids": {"path": str(ipath), "sha256": sha(ipath)},
            "source_coordinates": {"path": str(role_paths[source_role]), "sha256": sha(role_paths[source_role])},
            "source_ids": {"path": str(qids_path), "sha256": sha(qids_path)},
            "selector": {"path": str(role_selectors[source_role]), "sha256": manifest["role_array_sha256"][source_role]}}

    panel_roles = {"ref_train_512k": ["train_512k"], "ref_heldout_1000000": ["ref_heldout"], "train_union_proj_3x": ["train_512k", "proj_1m"]}
    panels = {}
    for panel, roles in panel_roles.items():
        rd = OUTPUT_INPUTS / panel
        rd.mkdir()
        coord_chunks, ids_chunks = [], []
        for role in roles:
            coord_chunks.append(np.asarray(np.load(role_paths[role], mmap_mode="r", allow_pickle=False)))
            ids_chunks.append(np.asarray(role_ids[role][1], dtype=np.int64))
        coords = np.concatenate(coord_chunks, axis=0).astype(np.float32, copy=False)
        ids = np.concatenate(ids_chunks)
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"duplicate stable IDs in {panel}")
        cpath, ipath = rd / "reference.coordinates.f32.npy", rd / "reference.ids.i64.npy"
        np.save(cpath, coords, allow_pickle=False)
        np.save(ipath, ids, allow_pickle=False)
        panels[panel] = {"roles": roles, "rows": len(ids), "coordinates": {"path": str(cpath), "sha256": sha(cpath)}, "ids": {"path": str(ipath), "sha256": sha(ipath)},
            "inputs": [{"role": role, "coordinates": {"path": str(role_paths[role]), "sha256": sha(role_paths[role])},
                        "selector": {"path": str(role_selectors[role]), "sha256": manifest["role_array_sha256"][role]},
                        "ids": {"path": str(role_ids[role][0]), "sha256": manifest["role_id_sha256"][role]} } for role in roles]}

    input_receipt = {"schema": "benchmark-minilm-v5-umap-public-score-inputs-v1", "status": "complete", "dataset_id": DATASET, "method": METHOD,
        "training_rows": TRAINING_ROWS, "dimension": 2, "role_manifest": {"path": str(MANIFEST), "sha256": sha(MANIFEST), "manifest_id": expected_manifest_id},
        "role_audit": {"path": str(AUDIT), "sha256": sha(AUDIT)}, "fit_receipt": {"path": str(FIT), "sha256": sha(FIT)},
        "fit_review": {"path": str(FIT_REVIEW), "sha256": sha(FIT_REVIEW)}, "projection_receipt": {"path": str(PROJECTION), "sha256": sha(PROJECTION)},
        "queries": query_artifacts, "panels": panels, "test_values_opened": False}
    input_receipt_path = OUTPUT_INPUTS / "input-derivation-receipt.json"
    dump_new(input_receipt_path, input_receipt)

    # Create score and witness job specs from the previously accepted U2-d packets,
    # substituting only method-specific, hash-checked input/output identities.
    OUTPUT_SCORE_SPECS.mkdir(parents=True)
    OUTPUT_WITNESS_SPECS.mkdir(parents=True)
    score_inventory, witness_inventory = [], []
    from experiments.benchmark_20261019.truth import array_sha256
    for query_role in ("dev_queries", "fitted_train_prefix4096"):
        truth_base = TRUTH_DEV if query_role == "dev_queries" else TRUTH_FITTED
        for panel, roles in panel_roles.items():
            truth_name = {"ref_train_512k": "ref-train-512k", "ref_heldout_1000000": "ref-heldout", "train_union_proj_3x": "3x-train-512k"}[panel]
            truth_dir = truth_base / f"{query_role if query_role == 'dev_queries' else 'train_512k'}__{truth_name}"
            q = query_artifacts[query_role]
            ref = panels[panel]
            base_path = TEMPLATE_DIR / f"minilm-mix-rowwise-v5-512k-U2-d-{query_role}-{panel}-score-v3.job.json"
            template = json.loads(base_path.read_text())
            job_id = f"minilm-mix-rowwise-v5-512k-U2-n60-{query_role}-{panel}-score-v3"
            score_out = SCORE_ROOT / query_role / panel
            summary = score_out / "summary.json"
            argv = list(template["argv"])
            flag_pairs = {"--query-map": q["coordinates"]["path"], "--reference-map": ref["coordinates"]["path"],
                "--query-ids": q["ids"]["path"], "--reference-ids": ref["ids"]["path"], "--truth-dir": str(truth_dir), "--out": str(score_out),
                "--query-identity": array_sha256(np.load(q["ids"]["path"], allow_pickle=False).astype(np.int64)),
                "--reference-identity": array_sha256(np.load(ref["ids"]["path"], allow_pickle=False).astype(np.int64))}
            for flag, value in flag_pairs.items():
                argv[argv.index(flag) + 1] = value
            cfg = json.loads(argv[argv.index("--config") + 1])
            cfg.update({"method": METHOD, "query_role": query_role, "reference_panel": panel,
                        "fit_receipt": str(FIT), "fit_receipt_sha256": sha(FIT),
                        "fit_review_receipt": str(FIT_REVIEW), "fit_review_sha256": sha(FIT_REVIEW),
                        "projection_receipt": str(PROJECTION), "projection_receipt_sha256": sha(PROJECTION),
                        "coordinate_sha256": {"query": q["coordinates"]["sha256"], "reference": ref["coordinates"]["sha256"]},
                        "role_manifest_sha256": sha(MANIFEST), "role_audit_receipt": str(AUDIT), "role_audit_sha256": sha(AUDIT),
                        "fit_review_receipt": str(FIT_REVIEW), "fit_review_sha256": sha(FIT_REVIEW),
                        "role_manifest_id": expected_manifest_id, "training_rows": TRAINING_ROWS})
            argv[argv.index("--config") + 1] = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
            argv[argv.index("--code-id") + 1] = "minilm-v5-U2-n60-metrics-v1"
            # Rewrite panel role selectors to exact registered source-order roles.
            from experiments.benchmark_20261019.score_job_specs import set_source_selectors
            argv = set_source_selectors(argv, panel=panel, query_role=query_role,
                query_prefix_rows=4096 if query_role == "fitted_train_prefix4096" else None)
            # Role manifest is already stable and exact in the inherited template.
            spec = copy.deepcopy(template)
            spec.update({"id": job_id, "argv": argv, "expected_outputs": [str(summary)]})
            spec_path = OUTPUT_SCORE_SPECS / f"{job_id}.job.json"
            dump_new(spec_path, spec)
            score_inventory.append({"id": job_id, "spec_path": str(spec_path), "spec_sha256": sha(spec_path),
                "summary_path": str(summary), "query_role": query_role, "reference_panel": panel,
                "truth_manifest_sha256": sha(truth_dir / "truth.json") if (truth_dir / "truth.json").is_file() else None})

            wbase = WITNESS_TEMPLATE_DIR / f"minilm-mix-rowwise-v5-512k-U2-d-{query_role}-{panel}-scalar-witness-v1.job.json"
            witness = json.loads(wbase.read_text())
            wid = f"minilm-mix-rowwise-v5-512k-U2-n60-{query_role}-{panel}-scalar-witness-v3"
            witness_out = WITNESS_ROOT / f"{wid}.json"
            wargv = list(witness["argv"])
            for flag, value in {"--summary": str(summary), "--query-map": q["coordinates"]["path"], "--reference-map": ref["coordinates"]["path"],
                "--query-ids": q["ids"]["path"], "--reference-ids": ref["ids"]["path"], "--truth-dir": str(truth_dir), "--out": str(witness_out)}.items():
                wargv[wargv.index(flag) + 1] = value
            witness.update({"id": wid, "argv": wargv, "expected_outputs": [str(witness_out)]})
            wpath = OUTPUT_WITNESS_SPECS / f"{wid}.job.json"
            dump_new(wpath, witness)
            witness_inventory.append({"id": wid, "spec_path": str(wpath), "spec_sha256": sha(wpath), "output": str(witness_out),
                "query_role": query_role, "reference_panel": panel, "score_job_id": job_id, "score_summary": str(summary)})

    dump_new(INVENTORY, {"schema": "benchmark-public-score-job-inventory-v1", "status": "staged_pending_manager_admission", "dataset_id": DATASET,
        "method": METHOD, "training_rows": TRAINING_ROWS, "role_manifest": {"path": str(MANIFEST), "sha256": sha(MANIFEST), "manifest_id": expected_manifest_id},
        "fit_receipt": {"path": str(FIT), "sha256": sha(FIT)}, "fit_review": {"path": str(FIT_REVIEW), "sha256": sha(FIT_REVIEW)},
        "projection_receipt": {"path": str(PROJECTION), "sha256": sha(PROJECTION)}, "input_receipt": {"path": str(input_receipt_path), "sha256": sha(input_receipt_path)},
        "entries": [{"dataset_id": DATASET, **x} for x in score_inventory]})
    dump_new(WITNESS_INVENTORY, {"schema": "benchmark-scalar-witness-inventory-v1", "status": "staged_pending_score_admission", "dataset_id": DATASET,
        "method": METHOD, "training_rows": TRAINING_ROWS,
        "implementation": {"path": "/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/exact_map_rank_witness.py",
                           "sha256": sha(Path("/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/exact_map_rank_witness.py"))}, "entries": witness_inventory})
    result = {"input_receipt": str(input_receipt_path), "input_receipt_sha256": sha(input_receipt_path),
        "score_inventory": str(INVENTORY), "score_inventory_sha256": sha(INVENTORY),
        "witness_inventory": str(WITNESS_INVENTORY), "witness_inventory_sha256": sha(WITNESS_INVENTORY),
        "score_jobs": len(score_inventory), "witness_jobs": len(witness_inventory), "score_specs": [x["spec_path"] for x in score_inventory],
        "witness_specs": [x["spec_path"] for x in witness_inventory]}
    dump_new(STAGE_RECEIPT, {"schema": "benchmark-score-staging-receipt-v1", "status": "complete_pending_admission",
        "runner": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__).resolve())}, **result})
    return {**result, "stage_receipt": str(STAGE_RECEIPT), "stage_receipt_sha256": sha(STAGE_RECEIPT)}


def main() -> None:
    print(json.dumps(build(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
