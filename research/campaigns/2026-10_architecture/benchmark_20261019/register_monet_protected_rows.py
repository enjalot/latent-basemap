"""Union MONET's prior row protection registries by source position."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["clip", "dino-paired"], required=True)
    parser.add_argument("--regional", required=True)
    parser.add_argument("--regional-query-root", help="prior hierarchy root containing */{development,confirmation}-fullpos.u32.npy")
    parser.add_argument("--regional-reference-root", help="prior hierarchy root containing */reference-fullpos.u32.npy")
    parser.add_argument("--transfer-protected-rows", help="manager-registered transfer protected-row selector")
    parser.add_argument("--hierarchy-queries", required=True)
    parser.add_argument("--pca-fit-and-valtest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    inputs = [("registered prior role rows", args.regional),
              ("hierarchy development and confirmation queries", args.hierarchy_queries)]
    if args.regional_query_root:
        root = Path(args.regional_query_root)
        regional_queries = sorted(
            list(root.glob("*/development-fullpos.u32.npy"))
            + list(root.glob("*/confirmation-fullpos.u32.npy"))
        )
        if not regional_queries:
            raise ValueError(f"no prior regional development/confirmation selectors under {root}")
        inputs.extend((f"prior regional development/confirmation query ({path.parent.name}/{path.name})", str(path))
                      for path in regional_queries)
    if args.regional_reference_root:
        root = Path(args.regional_reference_root)
        references = sorted(root.glob("*/reference-fullpos.u32.npy"))
        if len(references) != 32:
            raise ValueError(f"expected 32 prior regional reference selectors under {root}; found {len(references)}")
        inputs.extend((f"prior regional reference selector ({path.parent.name})", str(path))
                      for path in references)
    if args.transfer_protected_rows:
        inputs.append(("manager-registered transfer protected rows", args.transfer_protected_rows))
    if args.kind == "dino-paired":
        if not args.pca_fit_and_valtest:
            raise ValueError("paired DINO protection requires PCA-fit and prior val/test rows")
        inputs.append(("paired DINO PCA fit and prior validation/test", args.pca_fit_and_valtest))
    arrays = [np.load(path, mmap_mode="r", allow_pickle=False).astype(np.uint32, copy=False)
              for _, path in inputs]
    merged = np.unique(np.concatenate(arrays))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.save(stream, merged, allow_pickle=False)
    receipt = {
        "schema": "benchmark-monet-protected-source-rows-v2",
        "dataset_id": "monet-dino-full" if args.kind == "dino-paired" else "monet-clip",
        "protection_kind": args.kind,
        "inputs": [{"name": name, "path": path, "sha256": sha256(path),
                    "rows": int(len(array)), "dtype": str(array.dtype)}
                   for (name, path), array in zip(inputs, arrays)],
        "output": {"path": str(output), "sha256": sha256(output),
                   "rows": int(len(merged)), "dtype": "uint32", "bytes": output.stat().st_size},
        "protection_rationale": {
            "prior_registered_roles_and_queries": "Protects historical held-out/reserved roles and all prior development/confirmation queries by source row; identity closure applies over SSCD cluster, composite image identity, and current exact-vector digests.",
            "prior_references": "The 32 prior regional reference selectors are excluded conservatively. The prior regional contract permitted native training rows among references, so this is not a claim that every reference was sealed or held out.",
            "pca_fit": ("The prior 6M PCA-fit and validation/test source rows are excluded from both paired DINO representations." if args.kind == "dino-paired" else None),
        },
        "checks": {"vector_values_read": False, "inference_or_scoring_performed": False,
                   "sealed_role_vectors_extracted_for_evaluation": False, "test_outcomes_read": False},
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
