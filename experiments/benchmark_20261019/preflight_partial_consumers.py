"""Metadata-only preflight of partial-manifest fit/search/gate consumers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))


def run(root: Path, output: Path) -> dict:
    from experiments.benchmark_20261019.native_fit import audit_spec_contract
    from experiments.benchmark_20261019.projection_search import audit_manifest
    from experiments.benchmark_20261019.gated_test_inference import authorize_and_load_test_role

    root, output = root.resolve(), output.resolve()
    plan = json.loads((root / "matrix-plan.json").read_text())
    if plan.get("status") != "staged_not_launched" or plan.get("dataset") != "minilm-wikipedia-en":
        raise ValueError("preflight expected staged MiniLM Wiki plan")
    manifest_path = Path(plan["role_manifest_path"]).resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "latent-basemap-benchmark-partial-roles-v1":
        raise ValueError("preflight expected the exact partial-role manifest schema")
    if "test_queries" in plan["rungs"]["512k"]["methods"]:
        raise AssertionError("test role unexpectedly appears in staged methods")

    rung = root / "512k"
    search_spec = json.loads((rung / "specs/source_search.ready.json").read_text())
    consumers = {
        "native_fit": json.loads((rung / "specs/N2.json").read_text()),
        "parametric_fit": json.loads((rung / "specs/N2.json").read_text()),
        "umap_fit": json.loads((rung / "specs/U2-d.json").read_text()),
        "source_search": search_spec,
    }
    contracts = {}
    for name, spec in consumers.items():
        contracts[name] = audit_spec_contract(spec)
        if contracts[name]["role_manifest_id"] != plan["manifest_id"]:
            raise ValueError(f"{name} role contract did not bind the staged partial manifest")

    # Search validation also verifies the qualified graph and gather receipts,
    # exact training support, and query selectors/IDs for dev/ref/projection.
    search_binding = audit_manifest(search_spec)
    if search_binding.get("role_manifest_id") != plan["manifest_id"]:
        raise ValueError("production source-search audit did not bind partial manifest")

    # A missing gate must fail before test selector or stable-ID arrays are
    # opened. This deliberately exercises denial only; no test arrays are read.
    denial_spec = {"dataset": "minilm-wikipedia-en",
                   "role_manifest_path": str(manifest_path),
                   "role_manifest_sha256": plan["role_manifest_sha256"]}
    try:
        authorize_and_load_test_role(denial_spec, purpose="inference", artifacts={})
    except ValueError as exc:
        if "manager grant" not in str(exc):
            raise
        denial = {"status": "denied_before_test_array_read", "reason": str(exc)}
    else:
        raise AssertionError("gated inference accepted an operation without a manager grant")

    result = {"schema": "partial-manifest-consumer-preflight-v1",
              "status": "passed", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "dataset": plan["dataset"], "manifest_id": plan["manifest_id"],
              "manifest_sha256": plan["role_manifest_sha256"],
              "checked_consumers": sorted(consumers),
              "role_contracts": {name: {"role_manifest_id": value["role_manifest_id"],
                                        "source_vector_shape": value["source_vector_shape"],
                                        "source_vector_dtype": value["source_vector_dtype"],
                                        "role_names": sorted(value["role_id_file_sha256"])}
                                 for name, value in contracts.items()},
              "source_search_binding": search_binding,
              "gated_inference_denial": denial,
              "test_role_arrays_opened": False}
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.matrix_root, args.output), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
