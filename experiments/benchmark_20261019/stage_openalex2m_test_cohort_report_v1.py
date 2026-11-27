"""Stage OpenAlex 2M sealed cohort reports against a completed test report.

This helper binds existing, frozen metadata labels and a completed pooled test
report. It does not inspect score arrays, vectors, coordinates, or outcomes.
All outputs are write-once; numerical cohort reporting requires manager review.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
OUT = ROOT / "reports/test-reports/openalex-denseon-2m-pooled-v1/cohorts-v1"
COMPLETION = ROOT / "reports/test-reports/openalex-denseon-2m-pooled-v1/output-v2/completion-manifest.json"
SPEC_BASE = ROOT / "reports/test-reports/openalex-denseon-2m-pooled-v1/openalex-denseon-2m-test-report-v2.spec.json"
MANIFEST = ROOT / "datasets/openalex-denseon/roles-rowwise-v1/manifest.json"
AUDIT = ROOT / "reports/openalex-rowwise-role-independent-audit-v1.json"
FREEZE = ROOT / "registrations/evaluation-freeze-v1.json"
REGISTRATION = ROOT / "registrations/reporting-v1.json"
GROUPS = ROOT / "datasets/openalex-denseon/roles-rowwise-v1/test_queries.identity_components.source_rows.u64.npy"
LABEL_BINDINGS = {
    "raw_field": ("raw field", "field"),
    "year_bin": ("year bin", "year_bin5"),
    "work_type": ("work type", "work_type"),
}
CODE = [
    Path(__file__).with_name("test_cohort_report_v2.py"),
    Path(__file__).with_name("test_report_v2.py"),
    Path(__file__).with_name("report.py"),
    Path(__file__).with_name("metrics.py"),
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump_once(path: Path, value: object) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")


def main() -> None:
    for path in (COMPLETION, SPEC_BASE, MANIFEST, AUDIT, FREEZE, REGISTRATION, GROUPS, *CODE):
        if not path.is_file():
            raise FileNotFoundError(path)
    completion_sha = sha(COMPLETION)
    completion = json.loads(COMPLETION.read_text())
    base_spec = json.loads(SPEC_BASE.read_text())
    if (completion.get("status") != "complete"
            or completion.get("dataset_id") != "openalex-denseon"
            or completion.get("training_rows") != 2_000_000
            or completion.get("spec_sha256") != sha(SPEC_BASE)
            or completion.get("role_manifest_sha256") != sha(MANIFEST)
            or completion.get("role_audit_sha256") != sha(AUDIT)):
        raise ValueError("base report completion is not bound to the accepted OpenAlex 2M report spec and role lineage")
    manifest = json.loads(MANIFEST.read_text())
    audit = json.loads(AUDIT.read_text())
    if (manifest.get("dataset_id") != "openalex-denseon"
            or audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_sha256") != sha(MANIFEST)):
        raise ValueError("OpenAlex role manifest/audit binding mismatch")
    group_record = audit["query_identity_groups"]["test_queries"]
    if Path(group_record["path"]).resolve() != GROUPS.resolve() or group_record["sha256"] != sha(GROUPS):
        raise ValueError("test family sidecar differs from the independent role audit")
    freeze = json.loads(FREEZE.read_text())
    if freeze.get("cohorts", {}).get("fields", {}).get("openalex-denseon") != ["raw field", "year bin", "work type"]:
        raise ValueError("frozen test cohort axes differ from the requested axes")
    code_hashes = {str(p.resolve()): sha(p) for p in CODE}
    spec_records = []
    for slug, (axis, dimension) in LABEL_BINDINGS.items():
        binding_path = ROOT / f"reports/test-reports/openalex-denseon-2m-pooled-v1/cohort-bindings/{dimension}.test-binding-v1.json"
        binding = json.loads(binding_path.read_text())
        if (binding.get("status") != "complete" or binding.get("role") != "test_queries"
                or binding.get("dataset_id") != "openalex-denseon" or binding.get("dimension") != dimension
                or binding.get("role_manifest_sha256") != sha(MANIFEST)
                or binding.get("role_audit", {}).get("sha256") != sha(AUDIT)
                or binding.get("source_cohort_receipt", {}).get("sha256") != "57179007db0b222030bcf862c0a2f9d24c1d96a0bfd3a31836074b907219e2eb"):
            raise ValueError(f"metadata binding is not the frozen test role for {dimension}")
        outdir = OUT / slug
        job_id = f"openalex-denseon-2m-test-cohort-{slug}-v1"
        spec = {
            "schema": "benchmark-test-cohort-report-spec-v1",
            "dataset_id": "openalex-denseon",
            "training_rows": 2_000_000,
            "cohort_axis": axis,
            "cohort_dimension": dimension,
            "test_report_completion_path": str(COMPLETION),
            "test_report_completion_sha256": completion_sha,
            "evaluation_freeze_path": str(FREEZE),
            "evaluation_freeze_sha256": sha(FREEZE),
            "role_manifest_path": str(MANIFEST),
            "role_manifest_sha256": sha(MANIFEST),
            "role_manifest_id": manifest["manifest_id"],
            "role_audit_path": str(AUDIT),
            "role_audit_sha256": sha(AUDIT),
            "cohort_binding_path": str(binding_path),
            "cohort_binding_sha256": sha(binding_path),
            "identity_group_ids_path": str(GROUPS),
            "identity_group_ids_sha256": sha(GROUPS),
            "output_dir": str(outdir),
            "reporter_code_sha256": code_hashes,
        }
        spec_path = OUT / f"{slug}.spec.json"
        job_path = ROOT / f"jobs/specs/{job_id}.job.json"
        dump_once(spec_path, spec)
        job = {
            "schema": "benchmark-scheduled-job-v1",
            "id": job_id,
            "argv": ["/home/enjalot/code/latent-basemap/.venv/bin/python", "-m",
                     "experiments.benchmark_20261019.test_cohort_report_v2", "--spec", str(spec_path)],
            "threads": 1,
            "memory_gib": 2,
            "seconds": 1200,
            "disk_gib": 0.25,
            "gpu": False,
            "is_fit": False,
            "expected_outputs": [str(outdir / "completion-manifest.json")],
        }
        dump_once(job_path, job)
        spec_records.append({
            "cohort_axis": axis,
            "cohort_dimension": dimension,
            "job_id": job_id,
            "spec": {"path": str(spec_path), "sha256": sha(spec_path)},
            "scheduler_spec": {"path": str(job_path), "sha256": sha(job_path)},
            "expected_output": str(outdir / "completion-manifest.json"),
        })
    index = {
        "schema": "openalex-2m-test-cohort-report-staging-v1",
        "status": "staged_pending_manager_admission",
        "dataset_id": "openalex-denseon",
        "training_rows": 2_000_000,
        "base_test_report_completion": {"path": str(COMPLETION), "sha256": completion_sha},
        "cohort_jobs": spec_records,
        "reporter_code_sha256": code_hashes,
        "test_report_arithmetic_run": False,
    }
    dump_once(OUT / "staging-index.json", index)
    print(json.dumps(index, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
