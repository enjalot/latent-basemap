"""Audit the frozen MONET DINO PCA fit identities and protected source rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def audit(fit_pos_path: Path, draw6_manifest: Path, pca_manifest: Path,
          pca_model: Path, draw12_pos_path: Path, member_mask_path: Path,
          val_pos_path: Path, test_pos_path: Path, output_dir: Path) -> dict:
    # These are row identity arrays only. PCA/DINO vector values, sealed role
    # vectors, and all outcome/result files remain unopened.
    fit = np.load(fit_pos_path, mmap_mode="r", allow_pickle=False)
    all12 = np.load(draw12_pos_path, mmap_mode="r", allow_pickle=False)
    member = np.load(member_mask_path, mmap_mode="r", allow_pickle=False)
    val = np.load(val_pos_path, mmap_mode="r", allow_pickle=False)
    test = np.load(test_pos_path, mmap_mode="r", allow_pickle=False)
    if fit.dtype.kind not in "iu" or all12.dtype.kind not in "iu":
        raise ValueError("full_pos row identity arrays must be integer typed")
    if member.dtype != np.dtype(bool) or member.shape != all12.shape:
        raise ValueError("12M nested member mask must align with full_pos")
    if len(fit) != 6_000_000 or len(all12) != 12_000_000:
        raise ValueError("unexpected registered 6M/12M draw sizes")
    if len(val) != 200_000 or len(test) != 200_000:
        raise ValueError("unexpected registered val/test identity sizes")
    nested = np.asarray(all12[member], dtype=np.uint32)
    fit32 = np.asarray(fit, dtype=np.uint32)
    if len(nested) != len(fit32) or not np.array_equal(nested, fit32):
        raise ValueError("PCA fit IDs differ from the declared nested 6M rows in 12M draw")
    if np.intersect1d(fit32, val).size or np.intersect1d(fit32, test).size:
        raise ValueError("PCA fit IDs overlap prior validation/test rows")
    if np.intersect1d(val, test).size:
        raise ValueError("prior validation and test identities overlap")
    protected = np.unique(np.concatenate((fit32, np.asarray(val, dtype=np.uint32),
                                          np.asarray(test, dtype=np.uint32))))
    output_dir.mkdir(parents=True, exist_ok=True)
    protected_path = output_dir / "pca-fit-and-prior-valtest-source-rows.u32.npy"
    np.save(protected_path, protected, allow_pickle=False)
    paths = [fit_pos_path, draw6_manifest, pca_manifest, pca_model,
             draw12_pos_path, member_mask_path, val_pos_path, test_pos_path,
             protected_path]
    files = [{"path": str(p), "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns,
              "sha256": sha256(p)} for p in paths]
    receipt = {
        "schema": "monet-dino-pca768-fit-identity-audit-v1",
        "status": "verified",
        "dataset_id": "monet-dino-pca768",
        "pca_model_path": str(pca_model),
        "pca_fit_claim": "Frozen PCA model was fit only on the registered random-dino-6m draw; that fit exposure is excluded from all new roles in this role contract.",
        "fit_rows": len(fit32), "draw12_rows": len(all12),
        "fit_ids_equal_nested_6m_membership": True,
        "fit_val_test_disjoint": True, "val_test_disjoint": True,
        "protected_source_rows": int(len(protected)),
        "protected_rows_file": str(protected_path),
        "protected_rows_semantics": "union of all 6M PCA-fit full_pos identities and the prior 200K validation plus 200K test full_pos identities; exclude these rows from both paired DINO-full and DINO-PCA768 roles under the campaign's shared-source-ID policy. Do not apply this PCA fit exclusion to CLIP.",
        "vector_values_opened": False,
        "sealed_role_vectors_extracted_for_evaluation": False,
        "inference_or_scoring_performed": False,
        "test_outcomes_read": False,
        "files": files,
    }
    out = output_dir / "pca-fit-identity-audit.json"
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    base = Path("/data2/monet")
    d6, d12 = base / "random-dino-6m", base / "random-dino-12m"
    r = audit(d6 / "full_pos.npy", d6 / "manifest.json", d6 / "pca768-manifest.json",
              d6 / "pca768-model.npz", d12 / "full_pos.npy", d12 / "member_mask.npy",
              d12 / "val_pos.npy", d12 / "test_pos.npy", a.output_dir)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
