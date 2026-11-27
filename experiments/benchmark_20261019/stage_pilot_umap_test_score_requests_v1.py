"""Stage hash-bound sealed score requests for the three UMAP pilot datasets.

This builder reads only already-authorized role ID/selectors, saved reference
coordinates, truth metadata/artifacts, and completed inference receipts. It
does not open source embedding values or run scoring. Published outputs are
write-once; all expected files must be absent.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .truth import array_sha256

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
REPO = Path("/home/enjalot/code/latent-basemap")
PANELS = [
    ("ref-train-512k", "ref-train-512k", ["train_512k"]),
    ("ref_heldout_1000000", "ref-heldout", ["ref_heldout"]),
    ("train_union_proj_3x", "3x-train-512k", ["train_512k", "proj_1m"]),
]
DATASETS = {
    "jina-multilingual": {
        "manifest": "datasets/jina-multilingual/roles-rowwise-v3/manifest.json",
        "audit": "reports/jina-multilingual-rowwise-role-independent-audit-v3.json",
        "truth": "truth-test-v3/jina-multilingual-512k-core/jina-multilingual/density_truth_receipt.json",
        "source_search": "test-source-search-v2/jina-multilingual-512k/search_receipt.json",
        "role_audit_sha": "10806a9e7c6d4afe5ab7a99cbe86ce5d4b26b1c2d81aab18ac6c3b6250255491",
        "fit_review_prefix": "reports/jina-multilingual-rowwise-v3-512k-",
        "public_inputs": "scores-rowwise-v6/inputs/jina-multilingual",
        "test_inference_root": "test-inference-v6",
        "scheduler_job_prefix": "jina-multilingual-rowwise512k",
        "request_prefix": "jina-multilingual-rowwise512k",
        "identity_receipt": "datasets/jina-multilingual/identity/vector-digest-receipt.json",
    },
    "monet-dino-full": {
        "manifest": "datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json",
        "audit": "reports/dino-paired-rowwise-role-independent-audit-v1.json",
        "truth": "truth-test-v2/monet-dino-full-512k-core/monet-dino-full/density_truth_receipt.json",
        "source_search": "test-source-search-v2/monet-dino-full-512k/search_receipt.json",
        "role_audit_sha": "6917ae57fe853b3fc839e4fa8a41b2faaad6a48e4b3804651c9c6fe04c33cd5d",
        "fit_review_prefix": "reports/monet-dino-full-rowwise512k-",
        "public_inputs": "scores-rowwise-v7/inputs/monet-dino-full",
        "test_inference_root": "test-inference-v6",
        "scheduler_job_prefix": "monet-dino-full-rowwise512k",
        "request_prefix": "monet-dino-full-rowwise512k",
        "identity_receipt": "datasets/monet-dino-full/identity/vector-digest-receipt.json",
    },
    "monet-dino-pca768": {
        "manifest": "datasets/monet-dino-pca768/roles-paired-cache-v3/manifest.json",
        "audit": "reports/monet-dino-pca768-paired-role-derivative-manager-audit-v1.json",
        "truth": "truth-test-v2/monet-dino-pca768-512k-core/monet-dino-pca768/density_truth_receipt.json",
        "source_search": "test-source-search-v2/monet-dino-pca768-512k/search_receipt.json",
        "role_audit_sha": "cee4795abc18cd74ca86a6d8dda9c60cf8804e93940fd5e4072714a1aaf3cbe8",
        "fit_review_prefix": "reports/monet-dino-pca768-rowwise512k-",
        "public_inputs": "scores-rowwise-v7/inputs/monet-dino-pca768",
        "test_inference_root": "test-inference-v6",
        "scheduler_job_prefix": "monet-dino-pca768-rowwise512k",
        "request_prefix": "monet-dino-pca768-rowwise512k",
        "identity_receipt": "datasets/monet-dino-pca768/selected-source-cache-assignment-v3/cache-receipt.json",
    },
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(path: Path) -> dict:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha(path)}


def role_file(manifest_path: Path, manifest: dict, section: str, role: str) -> Path:
    value = Path(manifest[section][role])
    return (value if value.is_absolute() else manifest_path.parent / value).resolve()


def build(dataset: str, method: str) -> tuple[dict, list[dict]]:
    cfg = DATASETS[dataset]
    manifest_path = (ROOT / cfg["manifest"]).resolve()
    manifest = json.loads(manifest_path.read_text())
    manifest_binding = binding(manifest_path)
    audit_binding = binding(ROOT / cfg["audit"])
    assert audit_binding["sha256"] == cfg["role_audit_sha"]
    truth_path = (ROOT / cfg["truth"]).resolve()
    truth_receipt = json.loads(truth_path.read_text())
    truth_binding = binding(truth_path)
    pairs = {p["reference_role"]: p for p in truth_receipt["pairs"]}
    assert set(pairs) == {p[1] for p in PANELS}

    method_suffix = "U2-d" if method == "U2-d" else "U2-n60"
    inference_path = (ROOT / cfg["test_inference_root"] /
                      f"{cfg['scheduler_job_prefix']}-{method_suffix}-test-inference-v3" /
                      "receipt.json").resolve()
    inference = json.loads(inference_path.read_text())
    inference_binding = binding(inference_path)
    assert inference["status"] == "complete" and inference["method"] == method
    assert inference["training_rows"] == 524288
    query_coord = Path(inference["inference_roles"]["test_queries"]["coordinates"]["path"]).resolve()
    query_coord_binding = binding(query_coord)
    query_role = "test_queries"
    query_ids_path = role_file(manifest_path, manifest, "role_id_arrays", query_role)
    query_sel_path = role_file(manifest_path, manifest, "role_arrays", query_role)
    query_ids_binding = binding(query_ids_path)
    query_sel_binding = binding(query_sel_path)
    query_ids = np.asarray(np.load(query_ids_path, mmap_mode="r", allow_pickle=False), dtype=np.int64)
    query_identity = array_sha256(query_ids)

    fit_path = Path(inference["fit_receipt_path"]).resolve()
    fit_binding = binding(fit_path)
    projection_path = Path(inference["projection_qualification_receipt_path"]).resolve()
    projection_binding = binding(projection_path)
    fit_review_path = (ROOT / f"{cfg['fit_review_prefix']}{method}-manager-fit-review-v1.json").resolve()
    fit_review_binding = binding(fit_review_path)
    inference_job_path = (ROOT / "jobs" /
        f"{cfg['scheduler_job_prefix']}-{method_suffix}-test-inference-v3" / "receipt.json").resolve()
    inference_job_binding = binding(inference_job_path)
    search_path = Path(inference["source_search_receipt_path"]).resolve()
    search_binding = binding(search_path)
    source_identity_binding = binding(ROOT / cfg["identity_receipt"])
    base_request_path = ROOT / "jobs/drafts/minilm-mix-v5-512k-U2-d-test-score-request-v3.json"
    base_request = json.loads(base_request_path.read_text())
    base_draft_paths = [ROOT / "jobs/drafts" / (name + ".json") for name in base_request["spec_drafts"]]
    template_drafts = [json.loads(p.read_text()) for p in base_draft_paths]
    code = copy.deepcopy(base_request["contexts"][0]["code"])

    request_contexts, specs, spec_names = [], [], []
    for ix, (canonical_panel, truth_role, source_roles) in enumerate(PANELS):
        pair = pairs[truth_role]
        truth_dir = Path(pair["truth_dir"]).resolve()
        if not truth_dir.is_absolute():
            truth_dir = (truth_path.parent / truth_dir).resolve()
        # Public reference-input arrays were already accepted against the exact fit and role order.
        panel_alias = {"ref-train-512k": "ref-train-512k",
                       "ref_heldout_1000000": "ref_heldout_1000000",
                       "train_union_proj_3x": "train_union_proj_3x"}[canonical_panel]
        public_root = (ROOT / cfg["public_inputs"] / method / "512k").resolve()
        if dataset == "monet-dino-full":
            public_root = (ROOT / cfg["public_inputs"] / method /
                           ("512k-v2" if method == "U2-d" else "512k-v1") / "references").resolve()
        elif dataset == "monet-dino-pca768":
            public_root = (ROOT / cfg["public_inputs"] / method / "512k").resolve()
        ref_dir = public_root / panel_alias
        if dataset == "jina-multilingual":
            ref_dir = public_root / panel_alias
        reference_coord = ref_dir / "reference.coordinates.f32.npy"
        reference_ids = ref_dir / "reference.ids.npy"
        ref_coord_binding, ref_ids_binding = binding(reference_coord), binding(reference_ids)
        ref_ids_array = np.asarray(np.load(reference_ids, mmap_mode="r", allow_pickle=False), dtype=np.int64)
        ref_identity = array_sha256(ref_ids_array)

        role_ids = {role: binding(role_file(manifest_path, manifest, "role_id_arrays", role))
                    for role in source_roles}
        role_selectors = {role: binding(role_file(manifest_path, manifest, "role_arrays", role))
                          for role in source_roles}
        artifacts = {
            "coordinate_receipt": inference_binding,
            "query_coordinates": query_coord_binding,
            "query_ids": query_ids_binding,
            "reference_coordinates": ref_coord_binding,
            "reference_ids": ref_ids_binding,
            "source_ids_test_queries": query_ids_binding,
            "source_selector_test_queries": query_sel_binding,
            "source_verification_receipt": source_identity_binding,
        }
        for role in source_roles:
            artifacts[f"source_ids_{role}"] = role_ids[role]
            artifacts[f"source_selector_{role}"] = role_selectors[role]
        for artifact, filename in [
            ("truth_manifest", "truth.json"), ("truth_offsets", "offsets.i64.npy"),
            ("truth_ids", "ids.i64.npy"), ("truth_weights", "weights.f64.npy"),
            ("truth_eligible_counts", "eligible-counts.i64.npy"),
            ("truth_source_cutoff", "source-cutoff.f32.npy")]:
            artifacts[artifact] = binding(truth_dir / filename)

        context_name = {"ref-train-512k": "ref-train-512k",
                        "ref_heldout_1000000": "ref_heldout_1000000",
                        "train_union_proj_3x": "train_union_proj_3x"}[canonical_panel]
        grant_id = f"{dataset}-512k-{method}-test-{context_name}"
        ctx = {"artifacts": artifacts, "code": copy.deepcopy(code),
               "context": {"method": method, "reference_panel": canonical_panel,
                           "training_size": 0 if canonical_panel == "ref_heldout_1000000" else 524288},
               "dataset": dataset, "grant_id": grant_id, "purpose": "score"}
        request_contexts.append(ctx)

        template = copy.deepcopy(template_drafts[ix])
        argv = template["argv"]
        def set_flag(flag: str, value: str) -> None:
            i = argv.index("--" + flag) + 1
            argv[i] = value
        output_dir = ROOT / "scores-test-v2" / dataset / "512k" / method / "test-v3" / context_name
        assert not output_dir.exists()
        truth_arg_dir = truth_dir
        config = json.loads(argv[argv.index("--config") + 1])
        config.update({
            "coordinate_sha256": {"query": query_coord_binding["sha256"],
                                  "reference": ref_coord_binding["sha256"]},
            "dataset_id": dataset,
            "fit_complete_receipt": str(fit_path),
            "fit_complete_receipt_sha256": fit_binding["sha256"],
            "fit_review_receipt": str(fit_review_path),
            "fit_review_sha256": fit_review_binding["sha256"],
            "method": method, "projection_receipt": str(projection_path),
            "projection_receipt_sha256": projection_binding["sha256"],
            "query_role": "test_queries", "reference_panel": canonical_panel,
            "role_manifest_id": manifest["manifest_id"], "training_rows": 524288,
            "truth_pair_receipt": str(truth_path), "truth_pair_receipt_sha256": truth_binding["sha256"],
        })
        set_flag("query-map", str(query_coord)); set_flag("reference-map", str(reference_coord))
        set_flag("query-ids", str(query_ids_path)); set_flag("reference-ids", str(reference_ids))
        set_flag("truth-dir", str(truth_arg_dir)); set_flag("out", str(output_dir))
        set_flag("query-identity", query_identity); set_flag("reference-identity", ref_identity)
        set_flag("code-id", f"{dataset}-{method}-test-draft-v1")
        set_flag("config", json.dumps(config, sort_keys=True, separators=(",", ":")))
        set_flag("role-manifest", str(manifest_path))
        set_flag("coordinate-receipt", str(inference_path))
        set_flag("test-gate-grant", grant_id)
        # Gate path and SHA are filled only by the authorized publisher.
        set_flag("test-gate-path", "PENDING_ROOT_GATE")
        set_flag("test-gate-sha256", "PENDING_ROOT_GATE_SHA")
        set_flag("query-source-role", "test_queries")
        refs_flag = argv.index("--reference-source-role") + 1
        argv[refs_flag:refs_flag + 1] = source_roles
        # Replace coordinate/identity values also in config object embedded in argv.
        template["id"] = (f"{dataset}-rowwise512k-{method}-test-{context_name}-draft-v1")
        template["scheduler_template"]["expected_output"] = str(output_dir / "summary.json")
        spec_path = ROOT / "jobs/drafts" / (template["id"] + ".json")
        if spec_path.exists(): raise FileExistsError(spec_path)
        specs.append((spec_path, template))
        spec_names.append(template["id"])

    request = copy.deepcopy(base_request)
    request.update({
        "dataset": dataset, "method": method, "training_rows": 524288,
        "contexts": request_contexts, "spec_drafts": spec_names,
        "role_manifest": manifest_binding, "role_audit": audit_binding,
        "fit_receipt": fit_binding, "fit_review": fit_review_binding,
        "projection_receipt": projection_binding,
        "inference_receipt": inference_binding, "inference_job": inference_job_binding,
        "truth_receipt": truth_binding, "source_search_receipt": search_binding,
        "test_query_ids": query_ids_binding, "test_query_selector": query_sel_binding,
        "status": "draft-awaiting-root-review", "execution_authorized": False,
        "request_version": 1,
        "root_action_requested": "Review exact saved UMAP test coordinates, source-role references, truth panels and code/artifact bindings; publish score grants only if all checks pass.",
    })
    # For an explicit source vector receipt, bind that receipt rather than the manifest object.
    request_path = ROOT / "jobs/drafts" / f"{dataset}-rowwise512k-{method}-test-score-request-v1.json"
    if request_path.exists(): raise FileExistsError(request_path)
    for path, spec in specs:
        path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    request_path.write_text(json.dumps(request, indent=2, sort_keys=True) + "\n")
    return request, [{"path": str(p), "sha256": sha(p)} for p, _ in specs] + [binding(request_path)]


def main() -> int:
    out = []
    for dataset in ("jina-multilingual", "monet-dino-full", "monet-dino-pca768"):
        for method in ("U2-d", "U2-n60"):
            _, created = build(dataset, method)
            out.append({"dataset": dataset, "method": method, "files": created})
    print(json.dumps({"schema": "pilot-umap-sealed-score-request-stage-v1", "staged": out}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
