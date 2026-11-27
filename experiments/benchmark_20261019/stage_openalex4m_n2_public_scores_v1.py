"""Stage all six public OpenAlex 4M N2 score and scalar-witness jobs.

This derives score inputs from an already accepted native fit, its coordinate
roles, the independent role audit, and saved stable IDs. It does not load
source vectors or any test-role values.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .score_job_specs import set_source_selectors
from .truth import array_sha256

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
MANIFEST = ROOT / "datasets/openalex-denseon/roles-rowwise-v1/manifest.json"
AUDIT = ROOT / "reports/openalex-rowwise-role-independent-audit-v1.json"
FIT = ROOT / "matrix-templates-v9/openalex-denseon-rowwise-v2/4m/N2/fit/fit_receipt.json"
FIT_REVIEW = ROOT / "reports/openalex-rowwise4m-N2-manager-fit-review-v1.json"
FIT_BINDING = FIT.parent / "fit_binding.json"
FIT_COMPLETE = FIT.parent / "complete.json"
TRUTH_DEV = ROOT / "truth-4m-public-v1/openalex-denseon/dev/openalex-denseon"
TRUTH_FITTED = ROOT / "truth-4m-public-v1/openalex-denseon/fitted-prefix4096/openalex-denseon"
TEMPLATE_DIR = ROOT / "jobs/specs"
WITNESS_TEMPLATE_DIR = ROOT / "jobs/specs"
INPUTS = ROOT / "scores-rowwise-v3/inputs/openalex-denseon/N2-v1/4m"
SCORE_SPECS = ROOT / "jobs/specs/openalex-rowwise4m-N2-public-v1"
WITNESS_SPECS = ROOT / "jobs/specs/openalex-rowwise4m-N2-public-v1-witnesses"
SCORE_ROOT = ROOT / "scores-rowwise-v3/openalex-denseon/4m/N2-v1"
WITNESS_ROOT = ROOT / "reports/score-reviews/openalex-rowwise4m-N2-public-witnesses-v1"
INVENTORY = ROOT / "reports/score-reviews/openalex-rowwise4m-N2-public-score-job-inventory-v1.json"
WITNESS_INVENTORY = ROOT / "reports/score-reviews/openalex-rowwise4m-N2-public-witness-inventory-v1.json"
STAGE_RECEIPT = ROOT / "reports/score-reviews/openalex-rowwise4m-N2-public-staging-v1.json"
TRAINING_ROWS = 4_000_000
DIMENSION = 2
METHOD = "N2"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump_new(path: Path, obj: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def manifest_role_file(manifest: dict, key: str, role: str) -> Path:
    p = Path(manifest[key][role])
    return (p if p.is_absolute() else MANIFEST.parent / p).resolve()


def main() -> None:
    for p in (MANIFEST, AUDIT, FIT, FIT_REVIEW, FIT_BINDING, FIT_COMPLETE):
        if not p.is_file():
            raise FileNotFoundError(p)
    manifest, audit, fit, review = [json.loads(p.read_text()) for p in (MANIFEST, AUDIT, FIT, FIT_REVIEW)]
    fit_binding = json.loads(FIT_BINDING.read_text())
    expected_manifest_id = "09c1a61ab168c89c2f76793c9806d8f9c2aa22fb6246284e5de354d2e99b7c36"
    if manifest.get("manifest_id") != expected_manifest_id or audit.get("status") != "passed" or audit.get("failures"):
        raise ValueError("OpenAlex rowwise role manifest/audit binding is invalid")
    if (fit.get("schema") != "openalex-native-fit-v1" or fit.get("status") != "complete"
            or fit.get("rows") != TRAINING_ROWS or fit.get("dimension") != DIMENSION
            or fit.get("role_manifest_id") != expected_manifest_id or fit.get("role_manifest_sha256") != sha(MANIFEST)):
        raise ValueError("N2 fit receipt differs from accepted 4M native model")
    if (review.get("status") != "passed" or review.get("failures")
            or review.get("schema") != "benchmark-native-fit-manager-review-v1"
            or review.get("fit_receipt") != {"path": str(FIT), "sha256": sha(FIT)}
            or review.get("role_audit") != {"path": str(AUDIT), "sha256": sha(AUDIT)}
            or review.get("saved_model_state_sha256") != fit.get("model_state_sha256")):
        raise ValueError("N2 manager fit review is not bound to this exact receipt")
    if (fit_binding.get("role_manifest_id") != expected_manifest_id
            or fit_binding.get("role_manifest_sha256") != sha(MANIFEST)
            or fit_binding.get("rows") != TRAINING_ROWS or fit_binding.get("dimension") != DIMENSION):
        raise ValueError("N2 fit_binding differs from accepted exact model/roles")
    for key in ("model_path", "checkpoint_path"):
        p = Path(fit[key]).resolve()
        expected = fit.get("model_sha256" if key == "model_path" else "checkpoint_sha256")
        if sha(p) != expected:
            raise ValueError(f"N2 {key} digest changed")
    for p in (INPUTS, SCORE_SPECS, WITNESS_SPECS, SCORE_ROOT, WITNESS_ROOT, INVENTORY, WITNESS_INVENTORY, STAGE_RECEIPT):
        if p.exists():
            raise FileExistsError(p)

    role_coords = {role: Path(fit["inference_roles"][role]["coordinates"]["path"]).resolve()
                   for role in ("train", "dev_queries", "ref_heldout", "projection")}
    role_names = {"train": "train_4m", "dev_queries": "dev_queries", "ref_heldout": "ref_heldout", "projection": "proj_8m"}
    selectors, role_ids = {}, {}
    for alias, role in role_names.items():
        coord = np.load(role_coords[alias], mmap_mode="r", allow_pickle=False)
        coord_record = fit["inference_roles"][alias]["coordinates"]
        if (coord.dtype != np.float32 or coord.ndim != 2 or coord.shape != (manifest["role_sizes"][role], DIMENSION)
                or not np.isfinite(coord).all() or sha(role_coords[alias]) != coord_record["sha256"]):
            raise ValueError(f"fit coordinate binding/shape mismatch for {role}")
        selector = manifest_role_file(manifest, "role_arrays", role)
        ids_path = manifest_role_file(manifest, "role_id_arrays", role)
        if sha(selector) != manifest["role_array_sha256"][role] or sha(ids_path) != manifest["role_id_sha256"][role]:
            raise ValueError(f"role selector or IDs are not the audited files for {role}")
        ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        if len(ids) != manifest["role_sizes"][role]:
            raise ValueError(f"role IDs have wrong count for {role}")
        selectors[role], role_ids[role] = selector, (ids_path, ids)
    fitted_selector = manifest_role_file(manifest, "role_arrays", "train_512k")
    fitted_ids_path = manifest_role_file(manifest, "role_id_arrays", "train_512k")
    if (sha(fitted_selector) != manifest["role_array_sha256"]["train_512k"]
            or sha(fitted_ids_path) != manifest["role_id_sha256"]["train_512k"]):
        raise ValueError("fitted query prefix selector/IDs differ from frozen train_512k role")
    fitted_ids = np.load(fitted_ids_path, mmap_mode="r", allow_pickle=False)
    if len(fitted_ids) != manifest["role_sizes"]["train_512k"]:
        raise ValueError("fitted train_512k source IDs have wrong count")
    selectors["train_512k"] = fitted_selector
    role_ids["train_512k"] = (fitted_ids_path, fitted_ids)

    INPUTS.mkdir(parents=True)
    qdir = INPUTS / "queries"
    qdir.mkdir()
    queries = {}
    for qrole, alias, srcrole in (("dev_queries", "dev_queries", "dev_queries"),
                                  ("fitted_train_prefix4096", "train", "train_4m")):
        arr = np.load(role_coords[alias], mmap_mode="r", allow_pickle=False)
        count = len(arr) if qrole == "dev_queries" else 4096
        idpath, ids = role_ids[srcrole]
        cp = qdir / f"{qrole}.coordinates.f32.npy"
        ip = qdir / f"{qrole}.ids.i64.npy"
        np.save(cp, np.asarray(arr[:count], dtype=np.float32), allow_pickle=False)
        np.save(ip, np.asarray(ids[:count], dtype=np.int64), allow_pickle=False)
        queries[qrole] = {"source_role": srcrole, "prefix_rows": 4096 if qrole.startswith("fitted") else None,
            "coordinates": {"path": str(cp), "sha256": sha(cp)}, "ids": {"path": str(ip), "sha256": sha(ip)},
            "source_coordinates": {"path": str(role_coords[alias]), "sha256": sha(role_coords[alias])},
            "source_ids": {"path": str(idpath), "sha256": manifest["role_id_sha256"][srcrole]},
            "selector": {"path": str(selectors[srcrole]), "sha256": manifest["role_array_sha256"][srcrole]}}

    panels = {"ref_train_4m": ["train_4m"], "ref_heldout_1000000": ["ref_heldout"],
              "train_union_proj_3x_4m": ["train_4m", "proj_8m"]}
    panel_records = {}
    alias_by_role = {"train_4m": "train", "ref_heldout": "ref_heldout", "proj_8m": "projection"}
    for panel, roles in panels.items():
        pd = INPUTS / panel
        pd.mkdir()
        cs, idslist = [], []
        for role in roles:
            cs.append(np.asarray(np.load(role_coords[alias_by_role[role]], mmap_mode="r", allow_pickle=False)))
            idslist.append(np.asarray(role_ids[role][1], dtype=np.int64))
        coords = np.concatenate(cs, axis=0).astype(np.float32, copy=False)
        ids = np.concatenate(idslist)
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"duplicate ID in registered reference panel {panel}")
        cp, ip = pd / "reference.coordinates.f32.npy", pd / "reference.ids.i64.npy"
        np.save(cp, coords, allow_pickle=False); np.save(ip, ids, allow_pickle=False)
        panel_records[panel] = {"roles": roles, "rows": len(ids), "coordinates": {"path": str(cp), "sha256": sha(cp)},
                                "ids": {"path": str(ip), "sha256": sha(ip)}}
    input_receipt = {"schema": "benchmark-openalex-native-public-score-inputs-v1", "status": "complete",
        "dataset_id": "openalex-denseon", "method": METHOD, "training_rows": TRAINING_ROWS, "dimension": DIMENSION,
        "role_manifest": {"path": str(MANIFEST), "sha256": sha(MANIFEST), "manifest_id": expected_manifest_id},
        "role_audit": {"path": str(AUDIT), "sha256": sha(AUDIT)}, "fit_receipt": {"path": str(FIT), "sha256": sha(FIT)},
        "fit_review": {"path": str(FIT_REVIEW), "sha256": sha(FIT_REVIEW)}, "fit_binding": {"path": str(FIT_BINDING), "sha256": sha(FIT_BINDING)},
        "queries": queries, "panels": panel_records, "test_values_opened": False}
    input_receipt_path = INPUTS / "input-derivation-receipt.json"
    dump_new(input_receipt_path, input_receipt)

    SCORE_SPECS.mkdir(parents=True); WITNESS_SPECS.mkdir(parents=True)
    entries, witnesses = [], []
    for query_role in ("dev_queries", "fitted_train_prefix4096"):
        truth_base = TRUTH_DEV if query_role == "dev_queries" else TRUTH_FITTED
        q = queries[query_role]
        for panel, source_roles in panels.items():
            truthname = {"ref_train_4m": "ref-train-4m", "ref_heldout_1000000": "ref-heldout",
                         "train_union_proj_3x_4m": "3x-train-4m"}[panel]
            truth_dir = truth_base / f"{query_role if query_role == 'dev_queries' else 'train_512k'}__{truthname}"
            if not (truth_dir / "truth.json").is_file():
                raise FileNotFoundError(truth_dir / "truth.json")
            template_panel = {"ref_train_4m": "ref_train_2m", "ref_heldout_1000000": "ref_heldout_1000000",
                              "train_union_proj_3x_4m": "train_union_proj_3x_2m"}[panel]
            base = json.loads((TEMPLATE_DIR / f"openalex-rowwise2m-N2-{query_role}-{template_panel}-score-v2.job.json").read_text())
            job_id = f"openalex-rowwise4m-N2-{query_role}-{panel}-score-v1"
            outdir = SCORE_ROOT / query_role / panel
            summary = outdir / "summary.json"
            ref = panel_records[panel]
            argv = list(base["argv"])
            replacements = {"--query-map": q["coordinates"]["path"], "--reference-map": ref["coordinates"]["path"],
                "--query-ids": q["ids"]["path"], "--reference-ids": ref["ids"]["path"], "--truth-dir": str(truth_dir), "--out": str(outdir),
                "--query-identity": array_sha256(np.asarray(np.load(q["ids"]["path"], allow_pickle=False), dtype=np.int64)),
                "--reference-identity": array_sha256(np.asarray(np.load(ref["ids"]["path"], allow_pickle=False), dtype=np.int64))}
            for flag, value in replacements.items(): argv[argv.index(flag) + 1] = value
            cfg = json.loads(argv[argv.index("--config") + 1])
            truth_meta = json.loads((truth_dir / "truth.json").read_text())
            cfg.update({"method": METHOD, "dimension": DIMENSION, "query_role": query_role, "reference_panel": panel,
                "fit_receipt": str(FIT), "fit_receipt_sha256": sha(FIT), "fit_review_receipt": str(FIT_REVIEW), "fit_review_sha256": sha(FIT_REVIEW),
                "fit_binding": str(FIT_BINDING), "fit_binding_file_sha256": sha(FIT_BINDING), "fit_binding_canonical_sha256": fit.get("binding_sha256"),
                "coordinate_sha256": {"query": q["coordinates"]["sha256"], "reference": ref["coordinates"]["sha256"]},
                "role_manifest_id": expected_manifest_id, "role_manifest_sha256": sha(MANIFEST), "training_rows": TRAINING_ROWS,
                "truth_receipt_sha256": sha(truth_base / "density_truth_receipt.json"), "truth_pair_receipt_sha256": sha(truth_base / "density_truth_receipt.json"),
                "truth_metadata_sha256": sha(truth_dir / "truth.json")})
            argv[argv.index("--config") + 1] = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
            argv[argv.index("--code-id") + 1] = "rowwise-v2-openalex-N2-metrics-v1"
            argv = set_source_selectors(argv, panel=panel, query_role=query_role,
                query_prefix_rows=4096 if query_role == "fitted_train_prefix4096" else None)
            spec = copy.deepcopy(base); spec.update({"id": job_id, "argv": argv, "expected_outputs": [str(summary)]})
            spec["seconds"] = 2700 if panel == "train_union_proj_3x_4m" else 1800
            sp = SCORE_SPECS / f"{job_id}.job.json"; dump_new(sp, spec)
            entries.append({"dataset_id": "openalex-denseon", "id": job_id, "spec_path": str(sp), "spec_sha256": sha(sp),
                "output": str(summary), "query_role": query_role, "reference_panel": panel,
                "truth_manifest_sha256": sha(truth_dir / "truth.json")})
            wbase = json.loads((TEMPLATE_DIR / f"openalex-rowwise2m-N2-{query_role}-{template_panel}-scalar-witness-v1.job.json").read_text())
            wid = f"openalex-rowwise4m-N2-{query_role}-{panel}-scalar-witness-v1"
            wout = WITNESS_ROOT / f"{wid}.json"
            wargv = list(wbase["argv"])
            for flag, value in {"--summary": str(summary), "--query-map": q["coordinates"]["path"], "--reference-map": ref["coordinates"]["path"],
                "--query-ids": q["ids"]["path"], "--reference-ids": ref["ids"]["path"], "--truth-dir": str(truth_dir), "--out": str(wout)}.items():
                wargv[wargv.index(flag) + 1] = value
            wspec = copy.deepcopy(wbase); wspec.update({"id": wid, "argv": wargv, "expected_outputs": [str(wout)]})
            wp = WITNESS_SPECS / f"{wid}.job.json"; dump_new(wp, wspec)
            witnesses.append({"id": wid, "spec_path": str(wp), "spec_sha256": sha(wp), "output": str(wout),
                              "query_role": query_role, "reference_panel": panel, "score_job_id": job_id, "score_summary": str(summary)})
    dump_new(INVENTORY, {"schema": "benchmark-public-score-job-inventory-v1", "status": "staged_pending_manager_admission",
        "dataset_id": "openalex-denseon", "method": METHOD, "training_rows": TRAINING_ROWS,
        "role_manifest": {"path": str(MANIFEST), "sha256": sha(MANIFEST), "manifest_id": expected_manifest_id},
        "fit_receipt": {"path": str(FIT), "sha256": sha(FIT)}, "fit_review": {"path": str(FIT_REVIEW), "sha256": sha(FIT_REVIEW)},
        "fit_binding": {"path": str(FIT_BINDING), "sha256": sha(FIT_BINDING)}, "input_receipt": {"path": str(input_receipt_path), "sha256": sha(input_receipt_path)}, "entries": entries})
    dump_new(WITNESS_INVENTORY, {"schema": "benchmark-scalar-witness-inventory-v1", "status": "staged_pending_score_admission",
        "dataset_id": "openalex-denseon", "method": METHOD, "training_rows": TRAINING_ROWS,
        "implementation": {"path": str(Path(__file__).with_name("exact_map_rank_witness.py")),
                           "sha256": sha(Path(__file__).with_name("exact_map_rank_witness.py"))}, "entries": witnesses})
    dump_new(STAGE_RECEIPT, {"schema": "benchmark-score-staging-receipt-v1", "status": "complete_pending_admission",
        "runner": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__).resolve())},
        "input_receipt": {"path": str(input_receipt_path), "sha256": sha(input_receipt_path)},
        "score_inventory": {"path": str(INVENTORY), "sha256": sha(INVENTORY)},
        "witness_inventory": {"path": str(WITNESS_INVENTORY), "sha256": sha(WITNESS_INVENTORY)}})
    print(json.dumps({"input_receipt": str(input_receipt_path), "input_receipt_sha256": sha(input_receipt_path),
        "score_inventory": str(INVENTORY), "score_inventory_sha256": sha(INVENTORY),
        "witness_inventory": str(WITNESS_INVENTORY), "witness_inventory_sha256": sha(WITNESS_INVENTORY),
        "stage_receipt": str(STAGE_RECEIPT), "stage_receipt_sha256": sha(STAGE_RECEIPT)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
