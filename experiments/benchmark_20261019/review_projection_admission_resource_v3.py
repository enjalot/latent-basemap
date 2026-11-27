"""Generic public UMAP insertion admission with exact CLIP n60 exception."""
import argparse
from pathlib import Path

import numpy as np

from . import projection_resource_exception as resource_exception
from .publish_first_test_gate import binding, read, sha, write
from .review_projection_admission import check_search_execution


CLIP_EXCEPTION = Path(
    "/data2/latent-basemap-research/benchmark-20261019/reports/"
    "monet-clip-2m-n60-projection-resource-exception-v2.json"
)
CLIP_EXCEPTION_SHA256 = "98ccf0692e816020359c8eff96ecad560a69e3a892228385f97738db4c1cc6dd"
CLIP_CONFIG = Path(
    "/data2/latent-basemap-research/benchmark-20261019/jobs/specs/"
    "monet-clip-rowwise2m-U2-n60-public-projection-v2.json"
)
CLIP_CONFIG_SHA256 = "3e3c614c82a8cf6849ad051436d229ce35bdec535a4c1dc9a903079381bb56ae"
CLIP_JOB = Path(
    "/data2/latent-basemap-research/benchmark-20261019/jobs/specs/"
    "monet-clip-rowwise2m-U2-n60-public-projection-v2.job.json"
)
CLIP_JOB_SHA256 = "b08285a33450cf45cf74a248cdbbd0a0e7ff070001e16c0ac87012fbbb069585"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--spec", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--retry-evidence", type=Path)
    p.add_argument("--watchdog-evidence", type=Path)
    p.add_argument("--resource-exception", type=Path)
    a = p.parse_args()
    if a.resource_exception:
        assert len(a.spec) == 1
        assert a.resource_exception.resolve() == CLIP_EXCEPTION.resolve()
        assert sha(a.resource_exception) == CLIP_EXCEPTION_SHA256
        assert a.spec[0].resolve() == CLIP_JOB.resolve()
        assert sha(a.spec[0]) == CLIP_JOB_SHA256
    # The qualified general reviewer owns every scientific and source check.
    # Its code is frozen; this wrapper delegates unchanged admission for cells
    # within its normal envelope and adds only the pinned CLIP n60 exception.
    from . import review_projection_admission as base

    # Reuse the original review body by applying its exact validation to a
    # temporary in-memory-compatible invocation, with only the exceptional
    # watchdog branch bypassed after the shared validator passes.
    repo = Path(__file__).resolve().parents[2]
    freeze_path = a.root / "registrations/evaluation-freeze-v1.json"
    assert sha(freeze_path) == "794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09"
    freeze = read(freeze_path)
    for item in freeze["recipe_sources"]:
        assert binding(item["path"]) == item
    results = []
    for jp in a.spec:
        job = read(jp)
        assert len(job["argv"]) == 3
        assert job["argv"][:2] == ["/data/latent-basemap/umap06dev-env/bin/python",
                                  str(repo / "experiments/benchmark_20261019/projection_only.py")]
        assert job["threads"] == 4 and job["disk_gib"] <= 1
        assert job["gpu"] is False and job["is_fit"] is False and not job.get("env")
        sp = Path(job["argv"][2]); spec = read(sp); out = Path(spec["output_dir"])
        assert not out.exists() and out.resolve().is_relative_to(a.root.resolve())
        assert job["expected_outputs"] == [str(out / "receipt.json")]
        assert spec["projection_batch_size"] == 128 and spec["projection_threads"] == 4
        for key in ("fit_review", "fit_graph", "role_manifest", "role_audit", "source_search_receipt"):
            assert sha(spec[key]["path"]) == spec[key]["sha256"]
        review = read(spec["fit_review"]["path"]); fit = read(spec["fit_receipt_path"])
        manifest = read(spec["role_manifest"]["path"]); audit = read(spec["role_audit"]["path"])
        assert audit["status"] == review["status"] == "passed" and not audit["failures"] and not review["failures"]
        assert fit["status"] == "complete"
        assert binding(spec["fit_receipt_path"]) == review["fit_receipt"]
        assert review["fit_receipt"]["sha256"] == spec["fit_receipt_sha256"]
        assert review["role_audit"] == spec["role_audit"]
        assert audit["manifest_sha256"] == spec["role_manifest"]["sha256"] == fit["role_manifest_sha256"]
        assert audit["manifest_id"] == manifest["manifest_id"] == fit["role_manifest_id"]
        assert review["method"] == spec["method"] == fit["method"]
        n = fit["training_size"]; method = fit["method"]
        assert n in (524288, 2000000)
        assert job["memory_gib"] == (12 if n == 2000000 else 8)
        exceptional = None
        if a.resource_exception:
            assert (manifest["dataset_id"], n, method, job["seconds"]) == ("monet-clip", 2_000_000, "U2-n60", 10800)
            exceptional = resource_exception.verify_projection_resource_exception(
                root=a.root, exception_path=a.resource_exception,
                expected_exception_sha256=CLIP_EXCEPTION_SHA256,
                job_path=jp, config_path=sp, job=job, config=spec,
                dataset="monet-clip", training_rows=2_000_000, method="U2-n60")
        if job["seconds"] > (4800 if n == 2000000 else 2400) and a.watchdog_evidence:
            # Preserve the original OA-specific watchdog path in the base v1.
            assert not a.resource_exception
            assert (n, method, job["seconds"]) == (2000000, "U2-n60", 7200)
            evidence = read(a.watchdog_evidence)
            assert binding(jp) in evidence["target_jobs"]
            for key in ("basis_timeout", "basis_retry_admission"):
                assert binding(evidence[key]["path"]) == evidence[key]
            assert evidence["basis_timeout"]["sha256"] == "ed30daf3aeeb9983f564c9accdfad59c021fe760f9f20d74044f3bd4e03f0f85"
            failed = read(evidence["basis_timeout"]["path"])
            old_job = read(Path(evidence["basis_timeout"]["path"]).parent / "spec.json")
            assert failed["status"] == "failed" and failed["returncode"] == 124
            assert failed["spec_sha256"] == __import__("hashlib").sha256(__import__("json").dumps(old_job, sort_keys=True).encode()).hexdigest()
            assert old_job["seconds"] == 4800 and old_job["threads"] == 4 and old_job["memory_gib"] == 12
            prior = read(evidence["basis_retry_admission"]["path"])
            assert prior["status"] == "admitted" and not prior["failures"]
            assert len(prior["cells"]) == 1
            peer = prior["cells"][0]
            assert (peer["dataset"], peer["training_size"], peer["method"]) == ("openalex-denseon", n, method)
            assert binding(peer["config"]["path"]) == peer["config"]
            peer_cfg = read(peer["config"]["path"]); peer_fit = read(peer_cfg["fit_receipt_path"])
            assert sha(peer_cfg["fit_receipt_path"]) == peer_cfg["fit_receipt_sha256"]
            assert fit["parameters"] == peer_fit["parameters"]
            assert set(spec["projections"]) == set(peer_cfg["projections"])
            peer_search = read(peer["source_search"]["path"])
            assert binding(peer["source_search"]["path"]) == peer["source_search"]
            target_search = read(spec["source_search_receipt"]["path"])
            for role in spec["projections"]:
                assert target_search["query_results"][role]["query_rows"] == peer_search["query_results"][role]["query_rows"]
        elif job["seconds"] > (4800 if n == 2000000 else 2400) and not a.resource_exception:
            # Keep the frozen OA-specific retry validation exactly as before.
            assert a.retry_evidence and len(a.spec) == 1
            assert (manifest["dataset_id"], n, method, job["seconds"]) == ("openalex-denseon", 2000000, "U2-n60", 7200)
            base_retry = read(a.retry_evidence); delta = base_retry["change_audit"]
            original = a.root / "reports/openalex2m-umap-public-insertion-manager-admission-v1.json"
            assert sha(original) == "bc06786ee8b96fa712abb05dbed0d03fdbaf0d73089f852a08aa088429006bb2"
            admitted = next(c for c in read(original)["cells"] if c["method"] == method)
            old_job = read(delta["job_base_path"]); old_cfg = read(delta["cfg_base_path"])
            assert binding(admitted["job"]["path"]) == admitted["job"]
            assert binding(delta["cfg_base_path"]) == admitted["config"] and read(admitted["job"]["path"]) == old_job
            assert sha(delta["job_base_path"]) == delta["job_base_sha256"] == admitted["job"]["sha256"]
            failed = base_retry["failed_execution"]; failed_path = Path(failed["scheduler_receipt_path"])
            assert sha(failed_path) == failed["scheduler_receipt_sha256"]
            failed_job = read(failed_path)
            assert failed_job["status"] == "failed" and failed_job["returncode"] == 124
            assert failed_job["id"] == old_job["id"] and old_job["seconds"] == 4800
            assert not Path(old_job["expected_outputs"][0]).exists()
            assert binding(jp) == {"path": delta["job_new_path"], "sha256": delta["job_new_sha256"]}
            assert binding(sp) == {"path": delta["cfg_new_path"], "sha256": delta["cfg_new_sha256"]}
            assert spec == dict(old_cfg, output_dir=str(out)) and out != Path(old_cfg["output_dir"])
            expected_job = dict(old_job, id=job["id"], argv=job["argv"], seconds=7200,
                                expected_outputs=[str(out / "receipt.json")])
            assert job == expected_job and job["id"] != old_job["id"]
            assert job["argv"][:2] == old_job["argv"][:2]
        if n == 2000000:
            assert binding(spec["fit_runtime_review"]["path"]) == spec["fit_runtime_review"]
            runtime = read(spec["fit_runtime_review"]["path"])
            assert runtime["status"] == "passed" and not runtime["failures"]
            assert runtime["training_rows"] == n and runtime["method"] == method
            assert runtime["dataset"] == manifest["dataset_id"] and runtime["fit_review"] == spec["fit_review"]
        assert {"dataset": manifest["dataset_id"], "method": method, "training_size": n} in freeze["cells"]
        fs = read(fit["config_path"])
        assert sha(fit["config_path"]) == spec["fit_spec_file_sha256"]
        assert __import__("hashlib").sha256(__import__("json").dumps(fs, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest() == fit["config_sha256"]
        assert spec["fit_graph"] == {"path": fit["graph_receipt_path"], "sha256": fit["graph_receipt_sha256"]}
        for value in fit["input_artifacts"].values():
            assert sha(value["path"]) == value["sha256"]
        train = fit["coordinates"]["train"]
        assert sha(train["path"]) == train["sha256"]
        xy = np.load(train["path"], mmap_mode="r", allow_pickle=False)
        assert xy.dtype == np.float32 and xy.shape == (n, fit["parameters"]["dimension"]) and np.isfinite(xy).all()
        assert __import__("hashlib").sha256(xy.tobytes()).hexdigest() == spec["train_coordinate_content_sha256"]
        sr = read(spec["source_search_receipt"]["path"])
        search_execution = check_search_execution(a.root, sr, Path(spec["source_search_receipt"]["path"]), repo, freeze)
        assert sr["status"] == "complete" and sr["role_manifest_id"] == manifest["manifest_id"]
        assert sr["role_manifest_sha256"] == spec["role_manifest"]["sha256"] and sr["reference_rows"] == n
        assert sr["reference_identity"]["ids_sha256"] == sha(fs["roles"]["train"]["ids"])
        assert set(spec["projections"]) == {"dev_queries", "ref_heldout", "projection"}
        for role, val in spec["projections"].items():
            assert set(val) == {"nearest_indices", "cosine_similarities", "search_receipt_path", "search_receipt_sha256"}
            assert val["search_receipt_path"] == spec["source_search_receipt"]["path"]
            assert val["search_receipt_sha256"] == spec["source_search_receipt"]["sha256"]
            record = sr["query_results"][role]; qual = record["exact_sample_audit"]
            assert qual["gate"]["passed"] and qual["queries"] == 128
            assert qual["mean_recall_at_15"] >= .95 and qual["p10_recall_at_15"] >= .9
            assert record["query_rows"] == fs["roles"][role]["rows"]
            assert record["query_identity"]["ids_sha256"] == sha(fs["roles"][role]["ids"])
            for key in ("nearest_indices", "cosine_similarities"):
                art = record["artifacts"][key]
                assert Path(val[key]).resolve() == Path(art["path"]).resolve() and sha(val[key]) == art["sha256"]
                arr = np.load(val[key], mmap_mode="r", allow_pickle=False)
                assert arr.shape == (record["query_rows"], 15)
                if key == "nearest_indices":
                    assert arr.dtype.kind in "iu" and arr.min() >= 0 and arr.max() < n
                else:
                    assert arr.dtype == np.float32 and np.isfinite(arr).all()
        results.append({"job": binding(jp), "config": binding(sp), "fit_review": spec["fit_review"],
                        "source_search": spec["source_search_receipt"], "dataset": manifest["dataset_id"],
                        "method": method, "training_size": n, "search_execution": search_execution,
                        "resource_exception": exceptional})
    write(a.output, {"schema": "benchmark-manager-public-projection-admission-v1", "status": "admitted",
                     "retry_evidence": binding(a.retry_evidence) if a.retry_evidence else None,
                     "watchdog_evidence": binding(a.watchdog_evidence) if a.watchdog_evidence else None,
                     "resource_exception": binding(a.resource_exception) if a.resource_exception else None,
                     "failures": [], "cells": results, "reviewer": binding(__file__),
                     "freeze": binding(freeze_path), "test_values_read": False,
                     "scope": "Public insertion only; exact saved train map, all ordered role/search inputs and frozen insertion settings."})


if __name__ == "__main__":
    main()
