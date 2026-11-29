"""One real arrival through the promoted update engine, on the GPU (about a minute, under the lease).

Replays step 1 of round 4's final forward sequence (British Library 250K onto the 19.3M MONET map, seed 0,
frozen-settings-final.json) through experiments.local_surgery_20261123.r4_core.apply_arrival_r4 (now a wrapper
around basemap.recipe.update.apply_arrival) and basemap.recipe.update.update_rooms, and compares with the saved
run: r4/d4_final_run/sequence_forward_final.json and forward_end_state/. The candidate k-means is not
bit-reproducible on CUDA (round 5 measured it), so counts and positions are compared, not hashes.
No scoring is done here (truth over 19.3M rows is a longer GPU job).
"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from basemap.recipe import config as cfg  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsv_paths as gp  # noqa: E402  (workstation paths, moved out of the package)
from basemap.recipe.update import update_rooms  # noqa: E402
from experiments.local_surgery_20261123.common import lease  # noqa: E402
from experiments.local_surgery_20261123.r3_c6_holdouts_and_sequence import _dataset_paths  # noqa: E402
from experiments.local_surgery_20261123.r4_core import apply_arrival_r4  # noqa: E402
from experiments.local_surgery_20261123.r4_d1_rerun import load_t0_19m_data  # noqa: E402
from experiments.local_surgery_20261123.r4_settings import FINAL_FROZEN, load_frozen_settings  # noqa: E402

SURG = gp.RESEARCH_ROOT / 'local-surgery-20261123'
D4 = SURG / 'r4/d4_final_run'

if __name__ == '__main__':
    frozen, sha = load_frozen_settings(FINAL_FROZEN)
    saved = json.loads((D4 / 'sequence_forward_final.json').read_text()); st = saved['steps'][0]; assert st['arrived'] == 'bl250k' and saved['settings_sha256'] == sha
    t0 = load_t0_19m_data(); X = np.asarray(np.load(_dataset_paths('bl250k')[0], mmap_mode='r'), dtype=np.float16); n = len(X)
    t = time.monotonic()
    arr = apply_arrival_r4(X, t0['C18_t0'].copy(), t0['W18_t0'].copy(), t0['rad_t0'].copy(), t0['C15_t0'], t0['W15_t0'], t0['rcen_t0'].copy(), t0['rrad_t0'].copy(),
                           frozen, t0['cos1_p01'], seed=0, tag='recipe-canonical-check-1-bl250k')
    K0 = len(t0['C18_t0']); c0 = arr['I15_app'][:, 0]
    rm = update_rooms(arr['W_next'], c0, K0, t0['c18_mass_t0'], t0['node_room_t0'], t0['rspaced_t0'], t0['rspaced_t0'], {**frozen, 'new_room_balance_enabled': False},
                      seed=0, step=1, device='cuda', lease=lambda _t: lease('c4-space-rooms'))
    wall = time.monotonic() - t
    # control: the same call again in this process; any difference between the two is run-to-run CUDA jitter
    arr2 = apply_arrival_r4(X, t0['C18_t0'].copy(), t0['W18_t0'].copy(), t0['rad_t0'].copy(), t0['C15_t0'], t0['W15_t0'], t0['rcen_t0'].copy(), t0['rrad_t0'].copy(),
                            frozen, t0['cos1_p01'], seed=0, tag='recipe-canonical-check-1-bl250k-repeat')
    es = D4 / 'forward_end_state'; pos_s = np.load(es / 'pos_arrivals.f32.npy', mmap_mode='r')[:n]; c0_s = np.load(es / 'c0_arrivals.i32.npy', mmap_mode='r')[:n]
    d = np.linalg.norm(arr['pos_arr'].astype(np.float64) - np.asarray(pos_s, np.float64), axis=1); med_r = float(np.median(t0['rrad_t0']))
    on_old = (c0 < K0) & (np.asarray(c0_s) < K0)
    res = {
        'settings_sha256': sha, 'rows': n, 'wall_s': round(wall, 1), 'timings': arr['timings'],
        'arrival_meta_now': arr['meta'], 'arrival_meta_saved': st['arrival_meta'],
        'rooms_added_now': rm['new_rooms'][1] - rm['new_rooms'][0], 'rooms_added_saved': st['rooms_added'],
        'rows_on_new_centroids_now': float((c0 >= K0).mean()), 'rows_on_new_centroids_saved': float((np.asarray(c0_s) >= K0).mean()),
        'rows_on_same_side_as_saved': float(((c0 >= K0) == (np.asarray(c0_s) >= K0)).mean()),
        'rows_on_old_centroids_in_both': int(on_old.sum()), 'of_those_same_centroid': float((c0[on_old] == np.asarray(c0_s)[on_old]).mean()),
        'of_those_position_bitwise_equal': float((arr['pos_arr'][on_old] == np.asarray(pos_s)[on_old]).all(1).mean()),
        'position_distance_to_saved_in_median_room_radii': {'median': float(np.median(d) / med_r), 'p95': float(np.percentile(d, 95) / med_r), 'max': float(d.max() / med_r)},
        'median_room_radius': med_r,
        'share_of_rows_further_than_radii_from_saved': {str(x): float((d / med_r > x).mean()) for x in (0.001, 0.01, 0.1, 1.0)},
        'repeat_run_control': (lambda d2: {
            'new_centroids_bitwise_equal_share': float((arr2['C_nf'] == arr['C_nf']).all(1).mean()) if arr2['C_nf'].shape == arr['C_nf'].shape else None,
            'position_distance_in_median_room_radii': {'median': float(np.median(d2) / med_r), 'p95': float(np.percentile(d2, 95) / med_r), 'max': float(d2.max() / med_r)},
            'share_of_rows_further_than_radii': {str(x): float((d2 / med_r > x).mean()) for x in (0.001, 0.01, 0.1, 1.0)},
        })(np.linalg.norm(arr2['pos_arr'].astype(np.float64) - arr['pos_arr'].astype(np.float64), axis=1)),
        'existing_tables_untouched': bool(np.array_equal(arr['C_next'][:K0], t0['C18_t0']) and np.array_equal(arr['W_next'][:K0], t0['W18_t0'])
                                          and np.array_equal(rm['node_room'][:K0], t0['node_room_t0'])),
        'existing_room_disp_max_radii': float((np.linalg.norm(rm['rspaced'][:len(t0['rspaced_t0'])] - t0['rspaced_t0'], axis=1) / t0['rrad_t0']).max()),
    }
    out = gp.MACHINE_DEFAULTS['scratch'] / 'arrival-check.json'; out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
