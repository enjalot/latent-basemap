"""Frozen neural-baseline recipe descriptions and conservative reuse audits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[2]
OPENALEX_CONTRACT = Path("/data/openalex-denseon/20261012T073823Z/training/uniform-2000000/native-2d/complete.json")


def _sha_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stable_sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def champion_recipe(dataset: str, rows: int, dimension: int,
                    input_dim: int, *, seed: int | None = None,
                    graph_edge_count: int | None = None) -> dict[str, Any]:
    """Resolve the common benchmark recipe, independent of dataset identity.

    Historical OpenAlex native runs remain separate evidence. Their shorter
    dose and different optimizer/sampling are not the common N2/N3 baseline.
    """
    if rows <= 0 or dimension not in (2, 3) or input_dim <= 0:
        raise ValueError("rows/input_dim must be positive and dimension must be 2 or 3")
    source_files = [
        REPO / "experiments/sandbox/image_map_pipeline.py",
        REPO / "experiments/sandbox/knobs_2m.py",
        REPO / "basemap/pumap/parametric_umap/core.py",
        REPO / "basemap/pumap/parametric_umap/models/mlp.py",
    ]
    config = {
        "recipe_id": "parametric-umap-image-map-champion-bs16k-v1",
        "applies_to": ["openalex-denseon", "monet-clip", "monet-dino-full", "monet-dino-pca768",
                       "jina-multilingual", "jina-fineweb-en", "minilm-mix",
                       "minilm-wikipedia-en"],
        "model": "ResidualBottleneckMLP", "input_dim": input_dim,
        "output_dim": dimension, "seed": int(seed if seed is not None else 42),
        "graph_edge_count_required_to_resolve_horizon": True,
        "graph_edge_count": graph_edge_count,
        "recipe_source": "experiments/sandbox/image_map_pipeline.py:_CHAMPION_500K",
        "base_kwargs_source": "experiments/sandbox/knobs_2m.py:BASE_KWARGS+MD",
        "model_input": "L2-normalized source vectors; fp16 or fp32 input as registered by dataset pipeline",
    }
    if graph_edge_count is not None:
        from experiments.benchmark_20261019.parametric_fit import champion_config
        resolved = champion_config(rows, graph_edge_count, dimension, input_dim,
                                   seed=int(seed if seed is not None else 42))
        config.update(resolved)
        config["optimizer"] = resolved["optimizer"]
        config["actual_positive_pairs"] = (
            resolved["horizon_updates"] * resolved["runtime_positive_rows_per_update"])
    else:
        config["horizon_updates"] = None
        config["n_epochs"] = None
    code = {str(path): _sha_file(path) for path in source_files}
    return {"dataset": dataset, "rows": rows, "dimension": dimension,
            "input_dim": input_dim, "config": config,
            "recipe_sha256": _stable_sha(config), "source_code_sha256": code,
            "reuse_rule": "training row IDs, preprocessing, graph, recipe, and history must all match"}


def audit_reuse(prior: dict[str, Any], required: dict[str, Any]) -> dict[str, Any]:
    """Fail closed unless all source identities needed for direct reuse are bound."""
    fields = ("training_ids_sha256", "preprocessing_sha256", "graph_sha256",
              "recipe_sha256", "auxiliary_support_sha256", "holdout_exposure_audit")
    missing = [field for field in fields if field not in prior]
    mismatches = {field: {"prior": prior.get(field), "required": required.get(field)}
                  for field in fields if field in prior and field in required
                  and prior[field] != required[field]}
    unresolved = [field for field in fields if field not in required]
    eligible = not missing and not unresolved and not mismatches
    return {"eligible": eligible,
            "decision": "reuse" if eligible else "retrain_or_audit_further",
            "missing_prior_identity_fields": missing,
            "unresolved_required_fields": unresolved,
            "mismatches": mismatches,
            "required_fields": list(fields)}


def load_summary(path: str | Path) -> dict[str, Any]:
    """Load and bind a prior champion summary without implying reuse eligibility."""
    path = Path(path).resolve()
    summary = json.loads(path.read_text())
    return {"summary_path": str(path), "summary_sha256": _sha_file(path),
            "arm": summary.get("arm"), "rung": summary.get("rung"),
            "seed": summary.get("seed"), "overrides": summary.get("overrides"),
            "trained_state_sha256": summary.get("trained_state_sha256"),
            "coordinates_sha256": _sha_file(path.parent / "coordinates.npy"),
            "model_sha256": _sha_file(path.parent / "model.pt"),
            "training_ids_sha256": summary.get("training_ids_sha256"),
            "preprocessing_sha256": summary.get("preprocessing_sha256"),
            "graph_sha256": summary.get("graph_sha256"),
            "auxiliary_support_sha256": summary.get("auxiliary_support_sha256"),
            "holdout_exposure_audit": summary.get("holdout_exposure_audit")}
