"""Stage exact 2M U2-d diagnostic inputs from accepted fit/projection evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
CODE = Path("/home/enjalot/code/latent-basemap/experiments/benchmark_20261019/registered_diagnostics_v3.py")
REG = ROOT / "registrations/diagnostics-v1.json"
TEMPLATE = ROOT / "jobs/specs/monet-dino-pca768-rowwise2m-U2-d-registered-diagnostics-v1.input.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bound(path: Path) -> dict[str, str]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": str(path), "sha256": sha(path)}


def role_coordinate(role: str, kind: str, receipt: dict, manifest: dict, manifest_path: Path) -> dict:
    if kind == "fit":
        record = receipt["coordinates"]["train"]
    else:
        receipt_role = "projection" if role == "proj_4m" else role
        record = receipt["projection_roles"][receipt_role]
    ids_name = manifest["role_id_arrays"][role]
    selector_name = manifest["role_arrays"][role]
    ids_path = manifest_path.parent / ids_name
    selector_path = manifest_path.parent / selector_name
    return {
        "path": record["path"], "sha256": record["sha256"],
        "receipt": kind, "receipt_role": "train" if kind == "fit" else ("projection" if role == "proj_4m" else role),
        "ids_path": str(ids_path), "ids_sha256": manifest["role_id_sha256"][role],
        "selector_path": str(selector_path), "selector_sha256": manifest["role_array_sha256"][role],
    }


def stage(dataset: str, root_tag: str, manifest_rel: str, audit_rel: str,
          fit_rel: str, fit_review_rel: str, projection_rel: str, coordinate_review_rel: str,
          output_tag: str) -> dict:
    manifest_path = ROOT / manifest_rel
    audit_path = ROOT / audit_rel
    fit_path = ROOT / fit_rel
    projection_path = ROOT / projection_rel
    coordinate_review_path = ROOT / coordinate_review_rel
    manifest = json.loads(manifest_path.read_text())
    fit = json.loads(fit_path.read_text())
    projection = json.loads(projection_path.read_text())
    audit = json.loads(audit_path.read_text())
    if manifest.get("dataset_id") != dataset or audit.get("status") != "passed":
        raise ValueError(f"audit/manifest mismatch for {dataset}")
    if fit.get("status") != "complete" or projection.get("status") != "complete":
        raise ValueError(f"fit/projection is not complete for {dataset}")
    coordinate_review = json.loads(coordinate_review_path.read_text())
    if coordinate_review.get("status") != "passed" or coordinate_review.get("failures"):
        raise ValueError(f"coordinate review is not passed for {dataset}")
    parent = ROOT / "jobs/specs"
    stem = f"{root_tag}-U2-d-reopened"
    input_path = parent / f"{stem}.input.json"
    job_path = parent / f"{stem}.job.json"
    output = ROOT / f"diagnostics-v3/{dataset}/2m/U2-d-reopened/dev-geometry-collapse-v1.json"
    source_artifact = ROOT / f"diagnostics-v3/{dataset}/2m/U2-d-reopened/dev_queries.source-v1.npy"
    if input_path.exists() or job_path.exists() or output.exists() or source_artifact.exists():
        raise FileExistsError(f"fresh diagnostic namespace already exists: {stem}")
    spec = json.loads(TEMPLATE.read_text())
    spec.update({
        "dataset_id": dataset,
        "method": "U2-d",
        "training_rows": 2_000_000,
        "map_dimensions": 2,
        "role_manifest": bound(manifest_path),
        "role_audit": bound(audit_path),
        "role_manifest_id": manifest["manifest_id"],
        "fit_receipt": bound(fit_path),
        "fit_review": bound(ROOT / fit_review_rel),
        "projection_receipt": bound(projection_path),
        "coordinate_review": bound(coordinate_review_path),
        "implementation": bound(CODE),
        "diagnostics_registration": bound(REG),
        "source_metric": "cosine",
        "output": str(output),
        "source_artifact_path": str(source_artifact),
        "coordinates": {
            "dev_queries": role_coordinate("dev_queries", "projection", projection, manifest, manifest_path),
            "train_2m": role_coordinate("train_2m", "fit", fit, manifest, manifest_path),
            "ref_heldout": role_coordinate("ref_heldout", "projection", projection, manifest, manifest_path),
            "proj_4m": role_coordinate("proj_4m", "projection", projection, manifest, manifest_path),
        },
    })
    input_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    job = {
        "id": stem,
        "argv": ["/home/enjalot/code/latent-basemap/.venv/bin/python", "-m",
                 "experiments.benchmark_20261019.registered_diagnostics_v3", "--spec", str(input_path)],
        "threads": 2, "memory_gib": 8, "disk_gib": 1, "seconds": 900, "gpu": False,
        "is_fit": False,
        "env": {"MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        "expected_outputs": [str(output), str(source_artifact)],
    }
    job_path.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n")
    if Path(spec["output"]).resolve() != Path(job["expected_outputs"][0]).resolve():
        raise AssertionError("producer output and scheduler expected output diverge")
    return {"dataset": dataset, "input": str(input_path), "input_sha256": sha(input_path),
            "job": str(job_path), "job_sha256": sha(job_path), "output": str(output),
            "source_artifact": str(source_artifact), "coordinate_review": bound(coordinate_review_path),
            "fit": bound(fit_path), "projection": bound(projection_path), "role_manifest": bound(manifest_path),
            "role_audit": bound(audit_path)}


if __name__ == "__main__":
    records = [
        stage("monet-dino-full", "monet-dino-full-rowwise2m", "datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json",
              "reports/dino-paired-rowwise-role-independent-audit-v1.json",
              "matrix-templates-v5/monet-dino-full-matrix-11dfa12c08d4/2m/U2-d-ilp64-v1/receipt.json",
              "reports/full-dino-rowwise2m-U2-d-manager-fit-review-v1.json",
              "matrix-templates-v5/monet-dino-full-matrix-11dfa12c08d4/2m/U2-d-ilp64-v1/projection-only-public-v3/receipt.json",
              "reports/score-reviews/monet-dino-full-U2-d-dev-fitted-review-packets-v1/coordinate-review.json", "full"),
        stage("minilm-mix", "minilm-mix-rowwise2m", "datasets/minilm-mix/roles-v5/manifest.json",
              "reports/minilm-mix-role-independent-audit-v5d.json",
              "matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/2m/U2-d-ilp64-v1/receipt.json",
              "reports/minilm-mix-rowwise2m-U2-d-manager-fit-review-v1.json",
              "matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/2m/U2-d-ilp64-v1/projection-only-public-v3/receipt.json",
              "reports/score-reviews/minilm-mix-rowwise2m-U2-d-public-review-packets-v2/coordinate-review.json", "mini"),
    ]
    out = ROOT / "reports/score-reviews/reopened-2m-diagnostics-input-inventory-v1.json"
    out.write_text(json.dumps({"schema": "reopened-2m-diagnostics-input-inventory-v1", "jobs": records}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"inventory": str(out), "inventory_sha256": sha(out), "jobs": records}, indent=2, sort_keys=True))
