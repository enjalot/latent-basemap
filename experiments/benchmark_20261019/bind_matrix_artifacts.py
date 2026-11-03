"""Bind deferred matrix jobs after their exact upstream receipts exist.

Only writes ready specs and scheduler job specs. It never launches a job and
only handles train/dev/ref/projection roles already present in a staged matrix;
sealed test IDs/selectors are not loaded or added.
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
from experiments.benchmark_20261019.stage_matrix_templates import (
    DATASETS, TRAIN_SIZES, PROJECTION_SIZES, _write, sha,
)


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _require_artifact(path: Path, expected_sha: str | None = None) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = sha(path)
    if expected_sha is not None and actual != expected_sha:
        raise ValueError(f"artifact SHA mismatch: {path}")
    return actual


def _array_content_sha(path: Path) -> str:
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.ndim != 2 or arr.dtype.kind != "f" or not np.isfinite(arr).all():
        raise ValueError(f"invalid finite coordinate matrix: {path}")
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()


def _verify_stage(root: Path, dataset: str, rung: str) -> tuple[dict, Path]:
    plan_path = root / "matrix-plan.json"
    plan = _json(plan_path)
    if (plan.get("schema") != "corrected-rowwise-baseline-matrix-template-v1"
            or plan.get("dataset") != dataset or plan.get("status") != "staged_not_launched"):
        raise ValueError("staged matrix plan does not match requested condition")
    if rung not in plan.get("rungs", {}):
        raise ValueError(f"staged plan has no {rung} rung")
    manifest_path = Path(plan["role_manifest_path"]).resolve()
    if sha(manifest_path) != plan["role_manifest_sha256"]:
        raise ValueError("role manifest changed after staging")
    manifest = _json(manifest_path)
    if manifest.get("manifest_id") != plan["manifest_id"]:
        raise ValueError("role manifest ID changed after staging")
    rung_dir = root / rung
    return plan, rung_dir


def _verify_gather_graph(rung_dir: Path, manifest_id: str, manifest_sha: str,
                         train_rows: int) -> tuple[dict, dict, Path, Path, str, str]:
    gather_path = rung_dir / "materialized/gather_receipt.json"
    graph_path = rung_dir / "graph/graph_receipt.json"
    gather_sha, graph_sha = _require_artifact(gather_path), _require_artifact(graph_path)
    gather, graph = _json(gather_path), _json(graph_path)
    if (gather.get("status") != "complete" or gather.get("role_manifest_id") != manifest_id
            or gather.get("role_manifest_sha256") != manifest_sha
            or int(gather.get("rows", -1)) != train_rows):
        raise ValueError("gather receipt is incomplete or bound to another role manifest/support")
    if graph.get("status") != "complete" or graph.get("source_manifest_id") != manifest_id:
        raise ValueError("qualified graph receipt is incomplete or belongs to another role manifest")
    gate = graph.get("exact_sample_audit", {}).get("gate", {})
    if not gate.get("passed"):
        raise ValueError("graph exact source-space qualification gate did not pass")
    if int(graph.get("rows", -1)) != train_rows:
        raise ValueError("graph receipt support count differs from requested rung")
    role_identity = graph.get("role_identity")
    if not isinstance(role_identity, dict) or role_identity != gather.get("role_identity"):
        raise ValueError("graph and gather role identities do not match exactly")
    graph_gather = graph.get("gather_receipt", {})
    if (graph_gather.get("path") != str(gather_path.resolve())
            or graph_gather.get("sha256") != gather_sha
            or graph_gather.get("output_sha256") != gather.get("output", {}).get("sha256")):
        raise ValueError("graph receipt does not bind the exact gather receipt/output")
    for filename in ("knn_indices.npy", "knn_cosine_distances.npy"):
        artifact = graph.get("artifacts", {}).get(filename, {})
        _require_artifact(Path(artifact.get("path", "")), artifact.get("sha256"))
    return gather, graph, gather_path, graph_path, gather_sha, graph_sha


def bind_after_graph(root: Path, dataset: str, rung: str) -> dict:
    plan, rung_dir = _verify_stage(root, dataset, rung)
    manifest_id, manifest_sha = plan["manifest_id"], plan["role_manifest_sha256"]
    n = TRAIN_SIZES[rung]
    gather, graph, gather_path, graph_path, gather_sha, graph_sha = _verify_gather_graph(
        rung_dir, manifest_id, manifest_sha, n)
    specs = rung_dir / "specs"
    fuzzy = _json(specs / "fuzzy.json")
    fuzzy_profile = prepare_scheduler_spec(
        "umap_cpu", job_id=f"{dataset}-{rung}-{manifest_id[:8]}-fuzzy",
        script=HERE / "fuzzy_edges.py", run_spec=specs / "fuzzy.json",
        expected_outputs=[rung_dir / "fuzzy/fuzzy_receipt.json"],
        seconds=300 if rung == "512k" else 1200, threads=4,
        memory_gib=8 if rung == "512k" else 20, disk_gib=2, gpu=False)
    _write(specs / "scheduler/fuzzy.ready.job.json", fuzzy_profile)

    search_path = specs / "source_search.json"
    search = _json(search_path)
    search["gather_receipt_sha256"] = gather_sha
    search["graph_receipt_sha256"] = graph_sha
    search["gpu_memory_cap_bytes"] = 12 << 30 if rung == "512k" else 28 << 30
    search_ready = specs / "source_search.ready.json"
    _write(search_ready, search)
    search_profile = prepare_scheduler_spec(
        "projection_search", job_id=f"{dataset}-{rung}-{manifest_id[:8]}-source-search",
        script=HERE / "projection_search.py", run_spec=search_ready,
        expected_outputs=[rung_dir / "source-search/search_receipt.json"],
        seconds={"512k": 1200, "2m": 1800, "4m": 3600}[rung], threads=4,
        memory_gib=12 if rung == "512k" else 20, disk_gib=4 if rung != "4m" else 8,
        gpu=True)
    _write(specs / "scheduler/source_search.ready.job.json", search_profile)
    return {"status": "bound_after_graph", "dataset": dataset, "rung": rung,
            "gather_receipt_sha256": gather_sha, "graph_receipt_sha256": graph_sha,
            "ready_specs": [str(search_ready)],
            "ready_jobs": [str(specs / "scheduler/fuzzy.ready.job.json"),
                           str(specs / "scheduler/source_search.ready.job.json")],
            "next": "After the bound fuzzy/search jobs complete, call bind_after_fit."}


def _verify_search_panel(search: dict, manifest_id: str, manifest_sha: str,
                         gather_sha: str, graph_sha: str, rung: str) -> None:
    binding = search.get("role_manifest", {})
    if (search.get("status") != "complete" or search.get("role_manifest_id") != manifest_id
            or search.get("role_manifest_sha256") != manifest_sha
            or binding.get("role_manifest_id") != manifest_id
            or binding.get("role_manifest_sha256") != manifest_sha
            or binding.get("gather_receipt_sha256") != gather_sha
            or binding.get("graph_receipt_sha256") != graph_sha):
        raise ValueError("source search is incomplete or not bound to this exact role/gather/graph")
    query_results = search.get("query_results", {})
    if set(("dev_queries", "ref_heldout", "projection")) - set(query_results):
        raise ValueError("source search receipt lacks one of the frozen non-test query roles")
    for role, expected_count in (("dev_queries", 4096), ("ref_heldout", 1_000_000),
                                 ("projection", PROJECTION_SIZES[rung])):
        result = query_results[role]
        if (int(result.get("query_rows", -1)) != expected_count
                or not result.get("exact_sample_audit", {}).get("gate", {}).get("passed")):
            raise ValueError(f"source search exact-recall qualification/count failed for {role}")
        for artifact_name in ("nearest_indices", "cosine_similarities"):
            meta = result.get("artifacts", {}).get(artifact_name, {})
            _require_artifact(Path(meta.get("path", "")), meta.get("sha256"))


def _require_common_neural_spec(spec: dict) -> None:
    if ({'updates', 'model_seed', 'sampler_seed'} & spec.keys()
            or not spec.get('edges_path') or not spec.get('edges_receipt_path')
            or spec.get('seed') != 42):
        raise ValueError('legacy or noncommon neural template; restage in a fresh output tree with the common recipe')


def _neural_host_memory(spec: dict, manifest: dict, rung: str) -> int:
    default = 12 if rung == '512k' else 24
    if spec.get('inputs', {}).get('source_vector_store'):
        # A direct corpus mmap may become resident during the initial random
        # gather. Verified sharded stores use bounded reads instead.
        source = manifest['source']
        size = int(source['shape'][0]) * int(source['shape'][1]) * np.dtype(source['dtype']).itemsize
        return max(default, int(np.ceil((size / 1024**3 + 16) / 8)) * 8)
    return default


def bind_after_search(root: Path, dataset: str, rung: str) -> dict:
    """Bind full-dose neural fit jobs after fuzzy graph and source search pass."""
    plan, rung_dir = _verify_stage(root, dataset, rung)
    manifest_id, manifest_sha = plan["manifest_id"], plan["role_manifest_sha256"]
    manifest = _json(Path(plan["role_manifest_path"]))
    n = TRAIN_SIZES[rung]
    _, graph, _, graph_path, gather_sha, graph_sha = _verify_gather_graph(
        rung_dir, manifest_id, manifest_sha, n)
    fuzzy, fuzzy_path, fuzzy_sha = _verify_fuzzy(
        rung_dir, manifest_id, n, graph_path, graph_sha)
    search, search_path, search_sha = _resolve_successful_search(
        rung_dir / "specs", manifest_id, manifest_sha, gather_sha, graph_sha)
    _verify_search_panel(search, manifest_id, manifest_sha, gather_sha, graph_sha, rung)

    methods = [name for name in plan["rungs"][rung]["methods"] if name in ("N2", "N3")]
    ready_specs, ready_jobs = [], []
    from experiments.benchmark_20261019.parametric_fit import champion_config
    input_dim = int(manifest["source"]["shape"][1])
    for method in methods:
        dimension = 3 if method == "N3" else 2
        recipe = champion_config(n, int(fuzzy["edge_count"]), dimension, input_dim, seed=42)
        spec = _json(rung_dir / "specs" / f"{method}.json")
        _require_common_neural_spec(spec)
        spec["expected_horizon_updates"] = int(recipe["horizon_updates"])
        spec["upstream_artifacts"] = {
            "graph_receipt_path": str(graph_path.resolve()), "graph_receipt_sha256": graph_sha,
            "gather_receipt_path": str((rung_dir / "materialized/gather_receipt.json").resolve()),
            "gather_receipt_sha256": gather_sha,
            "fuzzy_receipt_path": str(fuzzy_path.resolve()), "fuzzy_receipt_sha256": fuzzy_sha,
            "source_search_receipt_path": str(search_path.resolve()),
            "source_search_receipt_sha256": search_sha,
        }
        ready_path = rung_dir / "specs" / f"{method}.ready.json"
        _write(ready_path, spec)
        ready_specs.append(str(ready_path))
        profile = prepare_scheduler_spec(
            "parametric_torch", job_id=f"{dataset}-{rung}-{manifest_id[:8]}-{method}",
            script=HERE / "parametric_fit.py", run_spec=ready_path,
            expected_outputs=[rung_dir / method / "fit_receipt.json"],
            seconds={"512k": 3600, "2m": 9000, "4m": 18000}[rung], threads=4,
            memory_gib=_neural_host_memory(spec, manifest, rung),
            disk_gib=4 if rung == "512k" else 8, gpu=True, is_fit=True)
        job_path = rung_dir / "specs/scheduler" / f"{method}.ready.job.json"
        _write(job_path, profile)
        ready_jobs.append(str(job_path))
    return {"status": "bound_after_search", "dataset": dataset, "rung": rung,
            "manifest_id": manifest_id, "fuzzy_edge_count": int(fuzzy["edge_count"]),
            "method_horizons": {method: int(champion_config(
                n, int(fuzzy["edge_count"]), 3 if method == "N3" else 2,
                input_dim, seed=42)["horizon_updates"]) for method in methods},
            "graph_receipt_sha256": graph_sha, "fuzzy_receipt_sha256": fuzzy_sha,
            "source_search_receipt_sha256": search_sha,
            "source_search_receipt_path": str(search_path.resolve()),
            "ready_specs": ready_specs, "ready_jobs": ready_jobs,
            "test_role_read": False}


def _verify_fuzzy(rung_dir: Path, manifest_id: str, train_rows: int,
                  graph_path: Path, graph_sha: str) -> tuple[dict, Path, str]:
    path = rung_dir / "fuzzy/fuzzy_receipt.json"
    digest = _require_artifact(path)
    receipt = _json(path)
    if (receipt.get("status") != "complete" or receipt.get("source_manifest_id") != manifest_id
            or int(receipt.get("rows", -1)) != train_rows
            or receipt.get("graph_receipt_sha256") != graph_sha):
        raise ValueError("fuzzy receipt is incomplete or not bound to this qualified graph/support")
    graph = _json(graph_path)
    if receipt.get("role_identity") != graph.get("role_identity"):
        raise ValueError("fuzzy receipt role identity differs from graph")
    edge_meta = receipt.get("edges", {})
    _require_artifact(Path(edge_meta.get("path", "")), edge_meta.get("sha256"))
    return receipt, path, digest


def _resolve_successful_search(specs: Path, manifest_id: str, manifest_sha: str,
                               gather_sha: str, graph_sha: str) -> tuple[dict, Path, str]:
    """Resolve the one successful bound search attempt, retaining failed tries."""
    candidates = []
    for spec_path in sorted(specs.glob("source_search*.ready.json")):
        spec = _json(spec_path)
        if (spec.get("role_manifest_id") != manifest_id
                or spec.get("role_manifest_sha256") != manifest_sha
                or spec.get("gather_receipt_sha256") != gather_sha
                or spec.get("graph_receipt_sha256") != graph_sha):
            continue
        receipt_path = Path(spec["output_dir"]).resolve() / "search_receipt.json"
        if not receipt_path.is_file():
            continue
        receipt = _json(receipt_path)
        if receipt.get("status") == "complete":
            candidates.append((receipt, receipt_path, sha(receipt_path)))
    if len(candidates) != 1:
        raise ValueError(f"expected one successful bound source search, found {len(candidates)}")
    return candidates[0]


def bind_after_fit(root: Path, dataset: str, rung: str) -> dict:
    plan, rung_dir = _verify_stage(root, dataset, rung)
    manifest_id, manifest_sha = plan["manifest_id"], plan["role_manifest_sha256"]
    manifest = _json(Path(plan["role_manifest_path"]))
    n = TRAIN_SIZES[rung]
    _, graph, _, graph_path, _, graph_sha = _verify_gather_graph(
        rung_dir, manifest_id, manifest_sha, n)
    fuzzy_receipt, fuzzy_path, fuzzy_sha = _verify_fuzzy(
        rung_dir, manifest_id, n, graph_path, graph_sha)
    specs = rung_dir / "specs"
    search, search_path, search_sha = _resolve_successful_search(
        specs, manifest_id, manifest_sha,
        sha(rung_dir / "materialized/gather_receipt.json"), graph_sha)
    _verify_search_panel(search, manifest_id, manifest_sha,
                         sha(rung_dir / "materialized/gather_receipt.json"), graph_sha, rung)
    query_results = search.get("query_results", {})

    ready_jobs = []
    ready_specs = []
    from experiments.benchmark_20261019.parametric_fit import champion_config
    input_dim = int(manifest["source"]["shape"][1])
    for method in ("N2", "N3") if rung == "2m" else (("N2",) if rung in ("512k", "4m") else ()):
        path = specs / f"{method}.json"
        spec = _json(path)
        _require_common_neural_spec(spec)
        recipe = champion_config(n, int(fuzzy_receipt["edge_count"]),
                                 3 if method == "N3" else 2, input_dim, seed=42)
        spec["expected_horizon_updates"] = int(recipe["horizon_updates"])
        ready_path = specs / f"{method}.ready.json"
        _write(ready_path, spec)
        ready_specs.append(str(ready_path))
        profile = prepare_scheduler_spec(
            "parametric_torch", job_id=f"{dataset}-{rung}-{manifest_id[:8]}-{method}",
            script=HERE / "parametric_fit.py", run_spec=ready_path,
            expected_outputs=[rung_dir / method / "fit_receipt.json"],
            seconds={"512k": 3600, "2m": 9000, "4m": 18000}[rung], threads=4,
            memory_gib=_neural_host_memory(spec, manifest, rung), disk_gib=4 if rung == "512k" else 8,
            gpu=True, is_fit=True)
        job_path = specs / f"scheduler/{method}.ready.job.json"
        _write(job_path, profile)
        ready_jobs.append(str(job_path))

    for method in ("U2-d", "U2-n60", "U3-d"):
        if method not in plan["rungs"][rung]["methods"]:
            continue
        fit_receipt_path = rung_dir / method / "receipt.json"
        fit_receipt_sha = _require_artifact(fit_receipt_path)
        fit_receipt = _json(fit_receipt_path)
        fit_spec_path = Path(fit_receipt.get("config_path", specs / f"{method}.json")).resolve()
        if not fit_spec_path.is_file():
            raise FileNotFoundError(f"UMAP fit receipt config is absent: {fit_spec_path}")
        effective_spec = _json(fit_spec_path)
        staged_spec = _json(specs / f"{method}.json")
        expected_spec = {**staged_spec, "output_dir": str((rung_dir / method).resolve())}
        effective_config_sha = hashlib.sha256(json.dumps(
            effective_spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if (effective_config_sha != fit_receipt.get("config_sha256")
                or effective_spec != expected_spec):
            raise ValueError(f"UMAP fit for {method} used a changed recipe or unexpected output path")
        if (fit_receipt.get("status") != "complete" or fit_receipt.get("method") != method
                or fit_receipt.get("role_manifest_id") != manifest_id
                or fit_receipt.get("role_manifest_sha256") != manifest_sha
                or fit_receipt.get("graph_receipt_sha256") != graph_sha):
            raise ValueError(f"UMAP fit receipt for {method} does not bind this role/graph")
        coords = fit_receipt.get("coordinates", {}).get("train", {})
        coords_path = Path(coords.get("path", ""))
        _require_artifact(coords_path, coords.get("sha256"))
        if coords.get("shape") != [n, 3 if method == "U3-d" else 2]:
            raise ValueError(f"UMAP saved train-coordinate shape mismatch for {method}")
        template_path = specs / f"{method}.projection_only.template.json"
        template = _json(template_path)
        template["fit_receipt_sha256"] = fit_receipt_sha
        template["fit_spec_file_sha256"] = sha(fit_spec_path)
        template["train_coordinate_content_sha256"] = _array_content_sha(coords_path)
        template["projections"] = {}
        for role in ("dev_queries", "ref_heldout", "projection"):
            result = query_results[role]
            template["projections"][role] = {
                "nearest_indices": result["artifacts"]["nearest_indices"]["path"],
                "cosine_similarities": result["artifacts"]["cosine_similarities"]["path"],
                "search_receipt_path": str(search_path.resolve()),
                "search_receipt_sha256": search_sha,
            }
        ready_path = specs / f"{method}.projection_only.ready.json"
        _write(ready_path, template)
        ready_specs.append(str(ready_path))
        profile = prepare_scheduler_spec(
            "umap_cpu", job_id=f"{dataset}-{rung}-{manifest_id[:8]}-{method}-insert",
            script=HERE / "projection_only.py", run_spec=ready_path,
            expected_outputs=[rung_dir / method / "projection-only/receipt.json"],
            seconds={"512k": 1500, "2m": 3600, "4m": 7200}[rung],
            threads=4, memory_gib=12 if rung == "512k" else 24,
            disk_gib=4 if rung != "4m" else 12, gpu=False)
        job_path = specs / f"scheduler/{method}.projection_only.ready.job.json"
        _write(job_path, profile)
        ready_jobs.append(str(job_path))

    return {"status": "bound_after_fit", "dataset": dataset, "rung": rung,
            "manifest_id": manifest_id, "graph_receipt_sha256": graph_sha,
            "fuzzy_receipt_sha256": fuzzy_sha, "source_search_receipt_sha256": search_sha,
            "ready_specs": ready_specs, "ready_jobs": ready_jobs,
            "test_role_read": False}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--rung", choices=tuple(TRAIN_SIZES), required=True)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--phase", choices=("after-graph", "after-search", "after-fit"), required=True)
    args = parser.parse_args()
    result = (bind_after_graph(args.matrix_root, args.dataset, args.rung)
              if args.phase == "after-graph" else
              bind_after_search(args.matrix_root, args.dataset, args.rung)
              if args.phase == "after-search" else
              bind_after_fit(args.matrix_root, args.dataset, args.rung))
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
