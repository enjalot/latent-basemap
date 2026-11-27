"""Validate registered diagnostic inputs through the source-store boundary only."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from . import registered_diagnostics_v2 as producer


class _SourceBoundary(Exception):
    pass


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _binding(path):
    return {"path": str(Path(path).resolve()), "sha256": _sha(path)}


def preflight(paths, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    checked = []

    def stop_before_source_values(*args, **kwargs):
        raise _SourceBoundary()

    for raw_path in paths:
        spec_path = Path(raw_path).resolve()
        spec = json.loads(spec_path.read_text())
        for target in (spec["output"], spec["source_artifact_path"]):
            if Path(target).exists():
                raise FileExistsError(target)
        with patch.object(producer, "open_verified_store", stop_before_source_values):
            try:
                producer.run(spec_path)
            except _SourceBoundary:
                pass
            else:
                raise AssertionError("diagnostic producer did not reach the source-store boundary")
        checked.append({
            "input_spec": _binding(spec_path),
            "dataset_id": spec["dataset_id"],
            "method": spec["method"],
            "training_rows": spec["training_rows"],
            "map_dimensions": spec["map_dimensions"],
            "role_manifest": _binding(spec["role_manifest"]["path"]),
            "fit_receipt": _binding(spec["fit_receipt"]["path"]),
            "fit_review": _binding(spec["fit_review"]["path"]),
            "coordinate_review": _binding(spec["coordinate_review"]["path"]),
            "projection_receipt": None if not spec.get("projection_receipt") else _binding(spec["projection_receipt"]["path"]),
            "source_metric": spec["source_metric"],
            "source_store_boundary_reached": True,
            "source_vector_values_read": False,
            "test_role_accessed": False,
        })
    result = {
        "schema": "benchmark-registered-diagnostics-metadata-preflight-v1",
        "status": "passed",
        "failures": [],
        "producer": _binding(producer.__file__),
        "preflight_implementation": _binding(__file__),
        "source_vector_values_read": False,
        "test_role_accessed": False,
        "cells": checked,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(preflight(args.input, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
