"""Stage immutable, audit-bound run templates for the frozen 88-cell matrix.

This is a spec writer, never a launcher. It reads only the role manifest and
non-test selectors/IDs, requires the manager audit plus the appropriate
allocation replay, and refuses the three superseded component-sampled pilots.
Artifact-dependent fuzzy, source-search, full-horizon and projection-only
profiles remain deferred until their exact receipts exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from experiments.benchmark_20261019.environment_contract import prepare_scheduler_spec

CAMPAIGN = Path("/data2/latent-basemap-research/benchmark-20261019")
DATASETS = (
    "openalex-denseon", "monet-clip", "monet-dino-full", "monet-dino-pca768",
    "jina-multilingual", "jina-fineweb-en", "minilm-mix", "minilm-wikipedia-en",
)
OLD_MANIFEST_IDS = {
    "openalex-denseon": {"31de7dceea3a72f8ba8030eaf07c3fb53eb95efc828c9830be5c8c558a0e39d6"},
    "minilm-wikipedia-en": {"ec98f84826276c608f28bcef019ad3a5bb6d00d3081f678b111aa763613cd491"},
    "jina-fineweb-en": {"b57ab0ee7aabe86b53187c8ec626be33072ffe96aabbd973c38949d39a4b47f7"},
}
TRAIN_SIZES = {"512k": 524_288, "2m": 2_000_000, "4m": 4_000_000}
PROJECTION_SIZES = {"512k": 1_048_576, "2m": 4_000_000, "4m": 8_000_000}
BASE = CAMPAIGN / "datasets"
OPENALEX = BASE / "openalex-denseon"
WIKI = BASE / "minilm-wikipedia-en"
BASE_SPECS = {
    "gather": OPENALEX / "train_512k_gather_v2_spec.json",
    "graph_512k": OPENALEX / "graph_512k_spec.json",
    "graph_2m": OPENALEX / "graph_2m_v2_spec.json",
    "fuzzy": OPENALEX / "fuzzy_512k_spec.json",
    "search": OPENALEX / "source_search_train512k_v2_spec.json",
    "umap_2d": OPENALEX / "u2_d_512k_spec.json",
    "umap_n60": OPENALEX / "u2_n60_512k_spec.json",
    "native_512k": OPENALEX / "native_512k_2d_spec.json",
    "native_2m": OPENALEX / "native_2m_2d_spec.json",
    "parametric": WIKI / "parametric_512k_champion_spec.json",
}
AUDIT_REQUIRED_UNSTRATIFIED = set(DATASETS) - {"minilm-mix"}
FROZEN_CELLS = {
    "512k": ("N2", "U2-d", "U2-n60"),
    "2m": ("N2", "U2-d", "U2-n60", "N3", "U3-d"),
    "4m": ("N2", "U2-d", "U2-n60"),
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_spec(name: str) -> dict:
    return json.loads(BASE_SPECS[name].read_text())


def expected_matrix() -> list[dict]:
    return [{"training_size": TRAIN_SIZES[rung], "rung": rung, "method": method,
             "dimension": 3 if method in ("N3", "U3-d") else 2}
            for rung, methods in FROZEN_CELLS.items() for method in methods]


def expected_role_names(rung: str) -> dict[str, str]:
    return {"train": f"train_{rung}", "dev_queries": "dev_queries",
            "ref_heldout": "ref_heldout", "projection": {
                "512k": "proj_1m", "2m": "proj_4m", "4m": "proj_8m"}[rung]}


def validate_role_counts(counts: dict, rung: str) -> None:
    """Pure count contract, separately testable with small fixtures."""
    expected = {"train": TRAIN_SIZES[rung], "dev_queries": 4096,
                "ref_heldout": 1_000_000, "projection": PROJECTION_SIZES[rung]}
    if counts != expected:
        raise ValueError(f"role counts violate frozen {rung} panel: expected {expected}, got {counts}")


def validate_allocation_audit(dataset: str, audit: dict, role_counts: dict) -> dict:
    """Require row-priority replay or balanced source-quota evidence."""
    if dataset in AUDIT_REQUIRED_UNSTRATIFIED:
        replay = audit.get("row_priority_replay")
        if not isinstance(replay, dict) or replay.get("status") != "passed":
            raise ValueError("row_priority_replay.status must be passed for unstratified roles")
        return {"gate": "row_priority_replay", "status": "passed"}

    strata = audit.get("source_strata_audit")
    by_role = strata.get("role_rows_by_source") if isinstance(strata, dict) else None
    if not isinstance(by_role, dict):
        raise ValueError("MiniLM mix requires source_strata_audit role quotas")
    replay = audit.get("source_priority_replay")
    if not isinstance(replay, dict) or replay.get("status") != "passed":
        raise ValueError("MiniLM mix requires source_priority_replay.status == passed")
    checked = {}
    for role, total in role_counts.items():
        counts = by_role.get(role)
        if not isinstance(counts, dict) or len(counts) != 3:
            raise ValueError(f"MiniLM source strata missing three-source quota for {role}")
        values = [int(v) for v in counts.values()]
        if sum(values) != int(total) or max(values) - min(values) > 1:
            raise ValueError(f"MiniLM source quota invalid for {role}")
        checked[role] = counts
    return {"gate": "source_priority_replay+source_strata_audit", "status": "passed",
            "role_rows_by_source": checked}


def _role(manifest: dict, path: Path, name: str) -> dict:
    if name == "test_queries":
        raise ValueError("staging code must never inspect the sealed test role")
    for field in ("role_arrays", "role_id_arrays", "role_array_sha256", "role_id_sha256"):
        if name not in manifest.get(field, {}):
            raise ValueError(f"manifest lacks {field}[{name}]")
    selector_path = resolve(path, manifest["role_arrays"][name])
    id_path = resolve(path, manifest["role_id_arrays"][name])
    selector_sha = manifest["role_array_sha256"][name]
    ids_sha = manifest["role_id_sha256"][name]
    if sha(selector_path) != selector_sha or sha(id_path) != ids_sha:
        raise ValueError(f"manifest role array file SHA mismatch for {name}")
    count = int(manifest["role_sizes"][name])
    selectors = np.load(selector_path, mmap_mode="r", allow_pickle=False)
    ids = np.load(id_path, mmap_mode="r", allow_pickle=False)
    if (selectors.ndim != 1 or ids.ndim != 1 or len(selectors) != count or len(ids) != count
            or selectors.dtype.kind not in "iu" or ids.dtype.kind not in "iu"):
        raise ValueError(f"manifest role arrays have invalid shape/dtype for {name}")
    # Independent root audit checks unique IDs/selectors and component closure.
    return {"manifest_role": name, "rows": count, "ids": str(id_path),
            "store_rows": str(selector_path), "ids_file_sha256": ids_sha,
            "store_rows_file_sha256": selector_sha}


def resolve(manifest_path: Path, value: str) -> Path:
    p = Path(value)
    return p.resolve() if p.is_absolute() else (manifest_path.parent / p).resolve()


def source_contract(manifest: dict) -> tuple[dict, dict]:
    source = manifest.get("source", {})
    if source.get("vector_manifest_path"):
        keys = ("shape", "dtype", "vector_manifest_path", "vector_manifest_sha256",
                "vector_receipt_path", "vector_receipt_sha256")
        contract = {key: source[key] for key in keys}
        for path_key, hash_key in (("vector_manifest_path", "vector_manifest_sha256"),
                                   ("vector_receipt_path", "vector_receipt_sha256")):
            artifact_path = Path(contract[path_key]).resolve()
            if sha(artifact_path) != contract[hash_key]:
                raise ValueError(f"verified source-store contract SHA mismatch: {path_key}")
        identity = manifest.get("source_vector_identity")
        if identity != {key: contract[key] for key in keys if key.startswith("vector_")}:
            raise ValueError("top-level source_vector_identity differs from source contract")
        return {"source_vector_store_manifest": contract}, identity
    identity = manifest.get("source_store_identity") or source.get("source_store_identity")
    if not isinstance(identity, dict) or not identity or not source.get("embedding_path"):
        raise ValueError("source manifest lacks verified single-store contract")
    required = {"path", "bytes", "mtime_ns", "sha256",
                "verification_receipt_path", "verification_receipt_sha256"}
    if not required.issubset(identity):
        raise ValueError("single-store identity is missing stat or upstream receipt bindings")
    receipt_path = Path(identity["verification_receipt_path"]).resolve()
    if sha(receipt_path) != identity["verification_receipt_sha256"]:
        raise ValueError("single-store upstream receipt SHA mismatch")
    return {"source_vector_store": source["embedding_path"]}, identity


def _all_roles(manifest: dict, manifest_path: Path, rung: str) -> dict:
    mapping = expected_role_names(rung)
    role_values = {name: _role(manifest, manifest_path, role_name)
                   for name, role_name in mapping.items()}
    validate_role_counts({k: v["rows"] for k, v in role_values.items()}, rung)
    return role_values


def available_rungs(manifest: dict) -> tuple[list[str], dict]:
    """Return full-panel rungs declared by a complete or partial role manifest.

    A rung is stageable only when its full train/dev/ref/projection panel is
    available. Partial manifests must state this explicitly; a missing array
    never triggers a smaller substitute or redraw.
    """
    if manifest.get("schema") != "latent-basemap-benchmark-partial-roles-v1":
        return list(TRAIN_SIZES), {}
    available_sizes = manifest.get("available_benchmark_training_sizes")
    unavailable_sizes = manifest.get("unavailable_training_sizes")
    missing_roles = manifest.get("missing_roles")
    if not isinstance(available_sizes, list) or not isinstance(unavailable_sizes, list):
        raise ValueError("partial role manifest must declare available and unavailable training sizes")
    if not isinstance(missing_roles, list):
        raise ValueError("partial role manifest must declare missing_roles")
    size_to_rung = {value: key for key, value in TRAIN_SIZES.items()}
    if any(int(value) not in size_to_rung for value in available_sizes + unavailable_sizes):
        raise ValueError("partial role manifest declares an unknown training size")
    available = [size_to_rung[int(value)] for value in available_sizes]
    unavailable = [size_to_rung[int(value)] for value in unavailable_sizes]
    if set(available) & set(unavailable) or set(available) | set(unavailable) != set(TRAIN_SIZES):
        raise ValueError("partial role manifest availability must partition the frozen training sizes")
    if len(set(missing_roles)) != len(missing_roles):
        raise ValueError("partial role manifest repeats missing_roles")
    return [rung for rung in TRAIN_SIZES if rung in available], {
        "available_training_sizes": [TRAIN_SIZES[rung] for rung in available],
        "unavailable_training_sizes": [TRAIN_SIZES[rung] for rung in unavailable],
        "missing_roles": missing_roles,
    }


def _identity(role: dict) -> dict:
    return {"ordered_ids_path": role["ids"],
            "ordered_ids_sha256": role["ids_file_sha256"],
            "store_rows_path": role["store_rows"],
            "store_rows_sha256": role["store_rows_file_sha256"]}


def _manifest_bindings(manifest_path: Path, manifest: dict, audit_path: Path,
                       audit: dict, dataset: str) -> tuple[str, str, dict]:
    manifest_id = str(manifest.get("manifest_id", ""))
    if not manifest_id or manifest_id in OLD_MANIFEST_IDS.get(dataset, set()):
        raise ValueError("missing or superseded component-sampled manifest ID")
    if manifest.get("dataset_id") != dataset:
        raise ValueError("role manifest dataset_id does not match requested condition")
    manifest_sha = sha(manifest_path)
    if (audit.get("status") != "passed" or audit.get("manifest_id") != manifest_id
            or audit.get("manifest_sha256") != manifest_sha):
        raise ValueError("independent manager audit does not bind this exact role manifest")
    role_counts = {name: int(count) for name, count in audit.get("role_counts", {}).items()
                   if name != "test_queries"}
    allocation = validate_allocation_audit(dataset, audit, role_counts)
    return manifest_id, manifest_sha, allocation


def _recipe_lock() -> dict:
    files = {key: {"path": str(path), "sha256": sha(path)}
             for key, path in BASE_SPECS.items()}
    files.update({"umap_recipe": {"path": str(HERE / "methods.py"), "sha256": sha(HERE / "methods.py")},
                  "native_fit": {"path": str(HERE / "native_fit.py"), "sha256": sha(HERE / "native_fit.py")},
                  "parametric_fit": {"path": str(HERE / "parametric_fit.py"), "sha256": sha(HERE / "parametric_fit.py")},
                  "stage_matrix_templates": {"path": str(HERE / "stage_matrix_templates.py"), "sha256": sha(HERE / "stage_matrix_templates.py")},
                  "bind_matrix_artifacts": {"path": str(HERE / "bind_matrix_artifacts.py"), "sha256": sha(HERE / "bind_matrix_artifacts.py")}})
    return {"template_sources": files,
            "frozen_recipe_rules": {
                "UMAP": "methods.recipe; umap-learn 0.6.0, k15 cosine graph, seeds42, U2-d/U3-d negative5, U2-n60 negative60, min_dist0.1",
                "all_N": "parametric_fit.champion_config for all eight datasets, seed42, dimension2/3; full horizon deferred to exact fuzzy edge receipt",
                "frozen_cells": FROZEN_CELLS,
            }}


def _matrix_spec(dataset: str, rung: str, method: str, *, manifest_path: Path,
                 manifest_sha: str, manifest_id: str, source_inputs: dict,
                 source_identity: dict, roles: dict, cell_dir: Path) -> tuple[dict, str, bool]:
    size = TRAIN_SIZES[rung]
    dimension = 3 if method in ("N3", "U3-d") else 2
    dataset_tag = f"{dataset}-rowwise-{rung}-{manifest_id[:10]}"
    train = roles["train"]
    common = {"dataset": dataset_tag, "role_manifest_id": manifest_id,
              "role_manifest_path": str(manifest_path), "role_manifest_sha256": manifest_sha,
              "source_manifest_id": manifest_id, "source_vector_store_identity": source_identity,
              "roles": {key: {k: value for k, value in entry.items()
                              if k in ("manifest_role", "rows", "ids", "store_rows")}
                        for key, entry in roles.items()}}
    method_path = cell_dir / "fit_spec.json"
    uses_gpu = method in ("N2", "N3")
    if method.startswith("U"):
        base = _read_spec("umap_n60" if method == "U2-n60" else "umap_2d")
        spec = {**common, **base,
                "dataset": dataset_tag + f"-{method}", "method": method,
                "dimension": dimension, "role_manifest_id": manifest_id,
                "role_manifest_path": str(manifest_path), "role_manifest_sha256": manifest_sha,
                "source_manifest_id": manifest_id, "source_vector_store_identity": source_identity,
                "roles": common["roles"],
                "inputs": {**source_inputs, "train_vectors": str(cell_dir.parent / "materialized/train_vectors.npy"),
                           "knn_indices": str(cell_dir.parent / "graph/knn_indices.npy"),
                           "knn_distances": str(cell_dir.parent / "graph/knn_cosine_distances.npy"),
                           "distance_kind": "cosine"},
                "graph_receipt_path": str(cell_dir.parent / "graph/graph_receipt.json"),
                "gather_receipt_path": str(cell_dir.parent / "materialized/gather_receipt.json"),
                "graph_identity": _identity(train), "role_ids": {
                    key: {"ids_path": entry["ids"], "ordered_ids_sha256": entry["ids_file_sha256"]}
                    for key, entry in roles.items()}, "output_dir": str(cell_dir)}
        # UMAP's fit runner intentionally has no projection task. The separate
        # immutable insertion spec binds fit + search receipts once available.
        spec.pop("projections", None)
        return spec, "umap_cpu", False

    base = _read_spec("parametric")
    # The fitted fuzzy edge count determines the exact champion horizon. A
    # placeholder is not an executable budget and must not enter the staged
    # fit spec before its bound fuzzy receipt exists.
    base.pop("expected_horizon_updates", None)
    spec = {**base, **common, "dataset": dataset_tag + f"-{method}",
            "dimension": dimension,
            "inputs": source_inputs,
            "edges_path": str(cell_dir.parent / "fuzzy/fuzzy_edges.npz"),
            "edges_receipt_path": str(cell_dir.parent / "fuzzy/fuzzy_receipt.json"),
            "output_dir": str(cell_dir)}
    return spec, "parametric_torch", True


def _stage_rung(dataset: str, rung: str, manifest: dict, manifest_path: Path,
                manifest_id: str, manifest_sha: str, source_inputs: dict,
                source_identity: dict, roles: dict, root: Path) -> dict:
    train_size = TRAIN_SIZES[rung]
    rung_dir = root / rung
    specs_dir, profiles_dir = rung_dir / "specs", rung_dir / "specs/scheduler"
    vectors_path = rung_dir / "materialized/train_vectors.npy"
    gather_receipt_path = rung_dir / "materialized/gather_receipt.json"
    graph_dir, fuzzy_dir, search_dir = rung_dir / "graph", rung_dir / "fuzzy", rung_dir / "source-search"
    train = roles["train"]
    gather = _read_spec("gather")
    gather.update({"dataset": f"{dataset}-rowwise-{rung}-{manifest_id[:10]}",
                   "role_manifest_path": str(manifest_path), "role_manifest_id": manifest_id,
                   "role_manifest_sha256": manifest_sha,
                   "source_vector_store_identity": source_identity,
                   "inputs": source_inputs, "roles": {"train": train},
                   "role_name": train["manifest_role"], "output_path": str(vectors_path),
                   "receipt_path": str(gather_receipt_path)})
    # Graph, UMAP and source search must consume the stored source precision.
    # Neural training performs any recipe-defined normalization/cast inside
    # its own adapter, after it has read the verified source rows.
    graph_name = "graph_512k" if rung == "512k" else "graph_2m"
    graph = _read_spec(graph_name)
    graph.update({"dataset": gather["dataset"], "source_manifest_id": manifest_id,
                  "source_vector_store_identity": source_identity,
                  "role_identity": _identity(train), "gather_receipt_path": str(gather_receipt_path),
                  "inputs": {"train_vectors": str(vectors_path)}, "output_dir": str(graph_dir),
                  "gpu_memory_cap_bytes": (12 << 30 if rung == "512k" else 28 << 30)})
    fuzzy = _read_spec("fuzzy")
    fuzzy.update({"dataset": gather["dataset"], "graph_dir": str(graph_dir),
                  "output_dir": str(fuzzy_dir)})
    search = _read_spec("search")
    search.update({"dataset": gather["dataset"] + "-source-search",
                   "role_manifest_path": str(manifest_path), "role_manifest_id": manifest_id,
                   "role_manifest_sha256": manifest_sha,
                   "source_vector_store_identity": source_identity, "inputs": source_inputs,
                   "gather_receipt_path": str(gather_receipt_path), "gather_receipt_sha256": None,
                   "graph_receipt_path": str(graph_dir / "graph_receipt.json"),
                   "graph_receipt_sha256": None, "output_dir": str(search_dir),
                   "roles": {**{key: {k: value for k, value in entry.items()
                                     if k in ("manifest_role", "rows", "ids", "store_rows")}
                                   for key, entry in roles.items()},
                             "train": {**{k: value for k, value in train.items()
                                          if k in ("manifest_role", "rows", "ids", "store_rows")},
                                       "vectors": str(vectors_path)}},
                   "query_roles": ["dev_queries", "ref_heldout", "projection"]})
    if rung != "512k":
        search.update({"load_batch_rows": 16384, "query_batch_rows": 128})
    _write(rung_dir / "specs/gather.json", gather)
    _write(rung_dir / "specs/graph.json", graph)
    _write(rung_dir / "specs/fuzzy.json", fuzzy)
    _write(rung_dir / "specs/source_search.json", search)

    methods = {}
    for cell in (x for x in expected_matrix() if x["rung"] == rung):
        method = cell["method"]
        cell_dir = rung_dir / method
        spec, env_role, gpu = _matrix_spec(dataset, rung, method,
                                           manifest_path=manifest_path, manifest_sha=manifest_sha,
                                           manifest_id=manifest_id, source_inputs=source_inputs,
                                           source_identity=source_identity, roles=roles, cell_dir=cell_dir)
        spec_path = specs_dir / f"{method}.json"
        _write(spec_path, spec)
        methods[method] = {"dimension": cell["dimension"], "spec_path": str(spec_path),
                           "environment_role": env_role,
                           "requires_fuzzy": method.startswith("N"),
                           "fit_receipt": str(cell_dir / ("fit_receipt.json" if method.startswith("N") else "receipt.json"))}
        if method.startswith("U"):
            # A separate post-fit insertion spec binds fit/search receipts and
            # immutable coordinates. Fields with artifact hashes are deferred.
            insertion = {
                "schema": "umap-projection-only-deferred-template-v1",
                "dataset": spec["dataset"], "method": method,
                "output_dir": str(cell_dir / "projection-only"),
                "fit_receipt_path": methods[method]["fit_receipt"],
                "fit_receipt_sha256": None, "fit_spec_file_sha256": None,
                "train_coordinate_content_sha256": None,
                "projection_batch_size": 128, "projection_threads": 4,
                "projections": {role_name: {
                    "nearest_indices": str(search_dir / f"{role_name}.nearest_indices.npy"),
                    "cosine_similarities": str(search_dir / f"{role_name}.cosine_similarities.npy"),
                    "search_receipt_path": str(search_dir / "search_receipt.json"),
                    "search_receipt_sha256": None}
                    for role_name in ("dev_queries", "ref_heldout", "projection")},
                "deferred_until": ["fit receipt, fit spec SHA, train-coordinate content SHA, and search receipt SHA are finalized"]}
            _write(specs_dir / f"{method}.projection_only.template.json", insertion)
    profiles = {}
    def add_profile(key: str, role: str, script: str, spec_name: str,
                    expected: Path, seconds: int, threads: int, memory: int,
                    disk: int, gpu: bool, fit: bool = False):
        profiles[key] = prepare_scheduler_spec(
            role, job_id=f"{dataset}-{rung}-{manifest_id[:8]}-{key}",
            script=HERE / script, run_spec=specs_dir / spec_name,
            expected_outputs=[expected], seconds=seconds, threads=threads,
            memory_gib=memory, disk_gib=disk, gpu=gpu, is_fit=fit)
    # Only artifact-independent first-stage and model-fit profiles are staged.
    # Fuzzy/source-search/full-horizon/projection profiles require post-artifact
    # binders and are deliberately omitted.
    add_profile("gather", "native_torch", "gather_role.py", "gather.json",
                gather_receipt_path, 600 if rung == "512k" else 1200, 4, 12, 3, False)
    add_profile("graph", "graph", "graph.py", "graph.json",
                graph_dir / "graph_receipt.json", 300 if rung == "512k" else 900,
                4, 12 if rung == "512k" else 28, 2, True)
    for method, meta in methods.items():
        method_spec_name = f"{method}.json"
        if meta["environment_role"] == "umap_cpu":
            expected = rung_dir / method / "receipt.json"
            add_profile(method, "umap_cpu", "run.py", method_spec_name, expected,
                        1500 if rung == "512k" else 3600, 4,
                        12 if rung == "512k" else 24, 4, False, True)
        elif meta["environment_role"] == "native_torch":
            expected = rung_dir / method / "complete.json"
            add_profile(method, "native_torch", "native_fit.py", method_spec_name, expected,
                        1200 if rung == "512k" else 2400, 4,
                        12 if rung == "512k" else 20, 4, True, True)
    for key, value in profiles.items():
        _write(profiles_dir / f"{key}.job.template.json", value)
    return {"rung": rung, "training_size": train_size,
            "projection_rows": PROJECTION_SIZES[rung], "methods": methods,
            "first_stage_scheduler_templates": {key: str(profiles_dir / f"{key}.job.template.json")
                                                for key in profiles},
            "deferred_stages": {
                "fuzzy": "Wait for graph receipt, then verify graph and create fuzzy scheduler profile.",
                "source_search": "Wait for gather+graph receipts, bind their exact hashes and outputs, then create GPU profile.",
                "parametric_fit": "Wait for fuzzy edge receipt; derive exact champion_config horizon from that edge count, then create full-dose GPU profile.",
                "umap_projection_only": "Wait for fit receipt+coordinate hash and source-search receipt; bind exact IDs/order and then create CPU profile."}}


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable template: {path}")
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def stage(dataset: str, role_manifest_path: Path, role_audit_path: Path,
          output_root: Path) -> dict:
    if dataset not in DATASETS:
        raise ValueError(f"unknown frozen matrix condition: {dataset}")
    manifest_path, audit_path = role_manifest_path.resolve(), role_audit_path.resolve()
    manifest, audit = json.loads(manifest_path.read_text()), json.loads(audit_path.read_text())
    manifest_id, manifest_sha, allocation_gate = _manifest_bindings(
        manifest_path, manifest, audit_path, audit, dataset)
    inputs, source_identity = source_contract(manifest)
    shape = manifest.get("source", {}).get("shape")
    if not isinstance(shape, list) or len(shape) != 2 or int(shape[0]) <= 0 or int(shape[1]) <= 0:
        raise ValueError("role manifest source must declare rank-2 vector-store shape")
    target_root = output_root.resolve() / f"{dataset}-matrix-{manifest_id[:12]}"
    if target_root.exists():
        raise FileExistsError(f"refusing to overwrite staged matrix: {target_root}")
    rungs, availability = available_rungs(manifest)
    rung_plans = {}
    for rung in rungs:
        roles = _all_roles(manifest, manifest_path, rung)
        rung_plans[rung] = _stage_rung(dataset, rung, manifest, manifest_path,
                                       manifest_id, manifest_sha, inputs, source_identity,
                                       roles, target_root)
    staged_cells = [cell for cell in expected_matrix() if cell["rung"] in rungs]
    plan = {
        "schema": "corrected-rowwise-baseline-matrix-template-v1",
        "status": "staged_not_launched", "dataset": dataset,
        "role_manifest_path": str(manifest_path), "role_manifest_sha256": manifest_sha,
        "manifest_id": manifest_id, "independent_role_audit_path": str(audit_path),
        "independent_role_audit_sha256": sha(audit_path),
        "allocation_prerequisite": allocation_gate,
        "panel_availability": availability or {
            "available_training_sizes": [TRAIN_SIZES[rung] for rung in rungs],
            "unavailable_training_sizes": [], "missing_roles": []},
        "training_rows": TRAIN_SIZES, "projection_rows": PROJECTION_SIZES,
        "cells": [{"training_size": cell["training_size"], "rung": cell["rung"],
                   "method": cell["method"], "dimension": cell["dimension"]}
                  for cell in staged_cells],
        "cells_per_condition": len(expected_matrix()),
        "registered_matrix_cell_count": len(DATASETS) * len(expected_matrix()),
        "rungs": rung_plans, "output_root": str(target_root),
        "test_role_read": False,
        "source_contract": source_identity,
        "recipe_lock": _recipe_lock(),
        "concurrency": {
            "gpu": "one exclusive lease; graph, source-search, neural fits, and exact truth are serialized on GPU",
            "cpu_truth_overlap": "exact source truth (<=8 GiB GPU and <=4 CPU threads) may overlap CPU UMAP fit only when scheduler aggregate CPU/RAM/available-floor admission passes; do not overlap full-source gather/digest scans",
            "scheduler": "All launches remain subject to scheduler deadline, CPU, RAM, VRAM, disk, and lease enforcement."},
        "cell_count": len(staged_cells),
        "important": "Specs and profiles only. No benchmark job is launched and no test selector/ID/vector is read.",
    }
    _write(target_root / "matrix-plan.json", plan)
    return plan


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--role-manifest", type=Path, required=True)
    parser.add_argument("--role-audit", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = stage(args.dataset, args.role_manifest, args.role_audit, args.output_root)
    print(json.dumps({"status": result["status"], "dataset": result["dataset"],
                      "manifest_id": result["manifest_id"], "cell_count": result["cell_count"],
                      "output_root": result["output_root"]}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
