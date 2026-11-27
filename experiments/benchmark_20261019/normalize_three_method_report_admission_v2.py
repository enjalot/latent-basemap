"""Normalize one compact manager admission for the frozen report reviewer.

This is a metadata-only compatibility adapter. It does not grant or perform a
review; it verifies the original compact admission and its exact input/code
pins, then emits the schema expected by the already-qualified independent
report reviewer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
ADMISSION = ROOT / "reports/method-comparison/draft-inputs/openalex-2m-three-method-report-manager-admission-v1.json"
ADMISSION_SHA = "56cf9d56704b4327d49f372f90b5a82364bcf3b7367e2188a14250828d0d24f1"
JOB = ROOT / "jobs/specs/openalex-denseon-2000k-three-method-comparison-report-v1.job.json"
JOB_SHA = "bb10a3bbf18ea97a5d8c6b82c19efa0b4f40cdd5e03daf7647e7d28850199c12"
BUNDLE = ROOT / "reports/method-comparison/input-bundles-2m-v2/openalex-denseon-2m-N2-U2-d-U2-n60-input-bundle-v1.json"
BUNDLE_SHA = "a6913796ab125702dda79534bd1461e2f41bd0b87b7f4bcb652fc7ff33b5318a"
PREFLIGHT = ROOT / "reports/method-comparison/draft-inputs/openalex-denseon-2000k-three-method-report-v1-metadata-preflight.json"
PREFLIGHT_SHA = "2680172e76ced053e5dadda6a1349ecfef36b334168906a4d14c2bbf6f7a3d5a"
PREFLIGHT_RECEIPT = ROOT / "jobs/openalex-denseon-2000k-three-method-report-v1-metadata-preflight/receipt.json"
PREFLIGHT_RECEIPT_SHA = "f64814feae6b9f1c6888ac8f99643f7bedfe8ac6d02a7c7e5f4d50f1d491b819"
DEPENDENCIES = {
    "experiments/benchmark_20261019/run_method_comparison_report_v3.py": "cbe93d7623a9ee721ae0f9acd24278a03e7119f8ec0de4ccc0073903794c8a99",
    "experiments/benchmark_20261019/method_comparison_report_adapter_v3.py": "9a8472ca11a9b801f10b3680b8401df8f139db0aff70e0e8aa1fdbdf71e09ee7",
    "experiments/benchmark_20261019/metrics.py": "14ffca9867a32dcc68cb9732dc3d4cf7bbd83f8a14f623ef4de5b25f16627a69",
    "experiments/benchmark_20261019/report.py": "9f9497f96359a96812460a26cbd9664c6e4384e5d816fc93f5fbadcbbc1c5354",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bound(path: Path, expected: str, label: str) -> dict:
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"{label} SHA mismatch: expected {expected}, got {actual}")
    return {"path": str(path.resolve()), "sha256": actual}


def normalize(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    admission_binding = bound(ADMISSION, ADMISSION_SHA, "manager admission")
    job_binding = bound(JOB, JOB_SHA, "scheduler job")
    bundle_binding = bound(BUNDLE, BUNDLE_SHA, "report bundle")
    preflight_binding = bound(PREFLIGHT, PREFLIGHT_SHA, "metadata preflight")
    preflight_receipt_binding = bound(PREFLIGHT_RECEIPT, PREFLIGHT_RECEIPT_SHA,
                                      "metadata preflight scheduler receipt")
    admission = json.loads(ADMISSION.read_text())
    job = json.loads(JOB.read_text())
    bundle = json.loads(BUNDLE.read_text())
    preflight_receipt = json.loads(PREFLIGHT_RECEIPT.read_text())
    if admission.get("status") != "admitted" or admission.get("failures"):
        raise ValueError("compact manager admission is not clean")
    if admission.get("job") != job_binding or admission.get("bundle") != bundle_binding:
        raise ValueError("compact admission does not bind the exact job and bundle")
    if admission.get("metadata_preflight") != preflight_binding:
        raise ValueError("compact admission does not bind this metadata preflight")
    if admission.get("preflight_execution") != preflight_receipt_binding:
        raise ValueError("compact admission does not bind this preflight receipt")
    if admission.get("unchanged_dependencies") != DEPENDENCIES:
        raise ValueError("compact admission dependency set changed")
    if preflight_receipt.get("status") != "complete" or preflight_receipt.get("returncode") != 0:
        raise ValueError("metadata preflight did not complete successfully")
    if admission.get("score_arrays_opened_by_manager") is not False:
        raise ValueError("manager metadata check reports score-array access")
    if bundle.get("dataset_id") != "openalex-denseon" or bundle.get("training_rows") != 2000000:
        raise ValueError("unexpected bundle population")
    methods = sorted(bundle.get("methods", []))
    if methods != sorted(admission.get("expected_methods", [])):
        raise ValueError("compact admission methods differ from bundle")
    if job.get("expected_outputs") != [str(ROOT / "reports/method-comparison/draft-inputs/openalex-denseon-2000k-three-method-report-v1.json")]:
        raise ValueError("scheduler job output path is not the admitted report target")
    qualified = dict(DEPENDENCIES)
    result = {
        "schema": "manager-method-report-admission-review-compat-v1",
        "status": "admitted",
        "failures": [],
        "jobs": [{
            "scheduler_spec": job_binding,
            "bundle": bundle_binding,
            "dataset_id": bundle["dataset_id"],
            "methods": methods,
            "training_rows": bundle["training_rows"],
            "claim_scope": "registered_comparison",
        }],
        "qualified_source_sha256": qualified,
        "compatibility_derivation": {
            "adapter": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__))},
            "compact_manager_admission": admission_binding,
            "metadata_preflight": preflight_binding,
            "metadata_preflight_execution": preflight_receipt_binding,
            "score_values_read": False,
            "purpose": "Expose the exact already-admitted job and source pins in the schema consumed by the frozen independent reviewer.",
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(normalize(args.output), sort_keys=True))


if __name__ == "__main__":
    main()
