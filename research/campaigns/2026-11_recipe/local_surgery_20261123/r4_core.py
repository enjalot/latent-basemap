"""Round 4 — Shared audited local-surgery arrival engine (`r4_core.py`).

Supports:
  - `novelty_mode == "gated_ood_ratio"`: Round 1-3 gated novelty step using `novelty_ood_ratio_threshold`
    and `novelty_cos1_percentile` (exact match to R3 C6 logic, reading every setting from `frozen`).
  - `novelty_mode == "fit_all"`: Gate-free D2 novelty step fitting candidate centroids on ALL arriving
    rows (`k = max(16, round(n_arr / 64))`) and keeping candidate `j` iff it holds `>= min_group_size`
    rows (`c_sim >= cos1_existing`) whose mean cosine gain `mean(c_sim - cos1_existing) >= fit_all_margin`.
  - `c3_undersupply_variant == "top_up"` when pass-1 recruited `rows_per_new_fine > c3_trigger_rows_per_new_fine`.
  - `majority_side_placement` (optional one-sided placement for D3): places each arriving row using
    its top-15 centroids purely from whichever side (old vs new) holds the majority of its 15 nearest.
  - Strictly logs every runtime setting consumed (`settings_used`) so `verify_run_settings` catches
    any divergence immediately.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))  # this checkout's root
from experiments.local_surgery_20261123.common import (
    exact_topk_gpu,
    lease,
)
from experiments.local_surgery_20261123.surgery_core import (
    KS,
    chain_step,
    compute_ood_ratio,
    place_rows_ms10,
    push_outside_spheres,
    run_emeans_subproc,
)
from experiments.local_surgery_20261123.r2_b3_placement import _start_1c
from experiments.local_surgery_20261123.r3_c3_undersupply import _build_top_up_children
from experiments.local_surgery_20261123.r3_c4_whole_recipe import _gpu_emeans
from experiments.local_surgery_20261123.r4_settings import snapshot_settings_used


from basemap.recipe import update as _recipe_update  # noqa: E402
from basemap.recipe.update import compute_fit_all_candidates_stats, idx_arr, slice_arr  # noqa: E402,F401  (moved to basemap/recipe/update.py)


def place_rows_majority_side(
    I15_app: np.ndarray,
    I15_old_only: np.ndarray,
    X_arr: np.ndarray,
    C_next: np.ndarray,
    W_next: np.ndarray,
    is_new_centroid: np.ndarray,
    tag: str,
    threads: int = 12,
) -> tuple[np.ndarray, dict[str, float]]:
    """basemap.recipe.update.place_rows_majority_side on the GPU, under the lease."""
    return _recipe_update.place_rows_majority_side(
        I15_app, I15_old_only, X_arr, C_next, W_next, is_new_centroid, tag=tag, threads=threads, device='cuda', lease=lease,
    )


def c5_bucket_scores(sc: dict, q_group: np.ndarray, tt_full: np.ndarray, N0: int, target_gid: int = 1) -> dict:
    """Split queries in `q_group == target_gid` by how many of their true top-100 are existing rows (`< N0`):
    none (`0`), lightly mixed (`1..20`), heavily mixed (`> 20`), plus `all`."""
    nov_q = np.flatnonzero(q_group == target_gid)
    n_exist = (tt_full[nov_q, :100] < N0).sum(axis=1)
    buckets = {
        'all': np.ones(len(nov_q), dtype=bool),
        'none_0': n_exist == 0,
        'mixed_1_20': (n_exist >= 1) & (n_exist <= 20),
        'mixed_gt20': n_exist > 20,
    }
    out = {}
    for bname, bm in buckets.items():
        idx = nov_q[bm]
        if len(idx) == 0:
            out[bname] = {'n': 0}
            continue
        d = {'n': int(len(idx))}
        for i, k in enumerate(KS):
            d[f'wide{k}'] = round(100.0 * float(sc['wide'][idx, i].mean()), 2)
        d['B15'] = round(100.0 * float(sc['b15'][idx].mean()), 2)
        out[bname] = d
    return out


def apply_arrival_r4(
    X_arr: np.ndarray,
    C_cur: np.ndarray,
    W_cur: np.ndarray,
    rad_cur: np.ndarray,
    C15_t0: np.ndarray,
    W15_t0: np.ndarray,
    obs_cen: np.ndarray,
    obs_rad: np.ndarray,
    frozen: dict[str, Any],
    cos1_p01: float,
    seed: int,
    tag: str,
    I15_cur_pre: np.ndarray | None = None,
    S15_cur_pre: np.ndarray | None = None,
    emeans_epochs: int = 5,
    majority_side_override: bool | None = None,
    old_centroid_cutoff: int | None = None,
    use_subproc_emeans_threshold: int = 500_000,
    tmp_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one single-batch arrival using the exact parameters from `frozen`.

    The engine now lives in basemap/recipe/update.py (`apply_arrival`); this wrapper runs it on the GPU
    under the campaign's lease, with the subprocess e-means path for large candidate fits when
    `tmp_dir` is given (as before).
    """
    big_fit = None
    if tmp_dir is not None:
        def big_fit(X_sub: np.ndarray, k_c: int, km_seed: int, km_tag: str) -> np.ndarray:
            tmp_dir.mkdir(parents=True, exist_ok=True)
            xp = tmp_dir / f'{km_tag}_x.f16.npy'
            cp = tmp_dir / f'{km_tag}_c.npy'
            np.save(xp, np.asarray(X_sub, np.float16))
            try:
                C_out = run_emeans_subproc({'mode': 'npy', 'path': str(xp), 'indices_path': None}, k_c, cp, seed=km_seed, epochs=emeans_epochs, tag=km_tag)
            finally:
                xp.unlink(missing_ok=True)
                cp.unlink(missing_ok=True)
                cp.with_suffix('.spec.json').unlink(missing_ok=True)
                cp.with_suffix('.fit.json').unlink(missing_ok=True)
            return C_out
    return _recipe_update.apply_arrival(
        X_arr, C_cur, W_cur, rad_cur, C15_t0, W15_t0, obs_cen, obs_rad, frozen, cos1_p01, seed, tag,
        I15_cur_pre=I15_cur_pre, S15_cur_pre=S15_cur_pre, emeans_epochs=emeans_epochs,
        majority_side_override=majority_side_override, old_centroid_cutoff=old_centroid_cutoff,
        use_subproc_emeans_threshold=use_subproc_emeans_threshold, big_fit=big_fit,
        device='cuda', lease=lease, threads=12,
    )
