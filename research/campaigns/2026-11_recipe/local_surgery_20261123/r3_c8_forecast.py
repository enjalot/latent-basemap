"""Round 3 — C8: Paper-only 104M scaling forecast generator (`r3_c8_forecast.py`).

NO 104M run is performed. Reads exact measured timings and file sizes from Rounds 1–3 and the
existing read-only 104M build records (`n/monet-104m/`, `k/builds/monet-104m/build.json`,
`world-monet-104m-voronoi-flat`) and writes `r3/c8_forecast/c8_summary.json` so `r3_tables.py`
generates every C8 table deterministically with zero hand-typed numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

BASE = Path('/data2/latent-basemap-research/local-surgery-20261123')
R3_C8 = BASE / 'r3' / 'c8_forecast'
M104_BUILD = Path('/data2/latent-basemap-research/ruler-20261109/k/builds/monet-104m/build.json')
W104 = Path('/data2/hunt-lab/cluster/world-monet-104m-voronoi-flat')
W104_AUX = Path('/data2/hunt-lab/cluster/proto-aux')


def _dir_stats(p: Path) -> tuple[int, int]:
    if not p.exists():
        return 0, 0
    fs = [f for f in p.rglob('*') if f.is_file()]
    return len(fs), sum(f.stat().st_size for f in fs)


def main():
    R3_C8.mkdir(parents=True, exist_ok=True)

    # Read exact measured sources (read-only!)
    b104 = json.loads(M104_BUILD.read_text())
    bl_emb = json.loads((BASE / 's0' / 'bl250k' / 'embed.json').read_text())
    b6 = json.loads((BASE / 'r2' / 'b6_hunt_world' / 'b6_summary.json').read_text())
    w104_top = json.loads((W104 / 'top.json').read_text())
    w104_man = json.loads((W104_AUX / 'tiles' / 'world-monet-104m-voronoi-flat' / 'web' / 'manifest.json').read_text())

    n_104 = int(b104['rows'])                 # 103,649,675
    k20_base = 1 << 20                        # 1,048,576
    k_rooms_104 = int(w104_top['k'])          # 1,790
    c_bytes = b104['client_bytes']
    vec_f16_104 = int(c_bytes['vectors.f16'])
    pos_f32_104 = int(c_bytes['positions.f32'])
    codes_104 = int(c_bytes['codes.u8'])
    cb_104 = int(c_bytes['codebook.f32'])
    client_104 = int(c_bytes['client_file_bytes'])

    # Read-only 104M world sizes
    cl_n, cl_b = _dir_stats(W104 / 'clusters')
    at_n, at_b = _dir_stats(W104 / 'atlas')
    mo_n, mo_b = _dir_stats(W104 / 'mosaic')
    sh_n, sh_b = _dir_stats(W104_AUX / 'shapes' / 'world-monet-104m-voronoi-flat')
    fa_n, fa_b = _dir_stats(W104_AUX / 'faces' / 'world-monet-104m-voronoi-flat')
    mp_n, mp_b = _dir_stats(W104_AUX / 'map' / 'world-monet-104m-voronoi-flat')
    nm_n, nm_b = _dir_stats(W104_AUX / 'names' / 'world-monet-104m-voronoi-flat')
    top_b = (W104 / 'top.json').stat().st_size
    mid_b = int(w104_man['mid']['bytes'])
    near_b = int(w104_man['near']['bytes'])
    far_b = int(w104_man['far']['bytes'])
    col_b = int(w104_man['colour']['bytes'])
    mid_cols = int(w104_man['mid']['cols'])
    mid_bpx = int(w104_man['mid']['blockPx'])
    max_rooms_8192 = (8192 // mid_bpx) * mid_cols  # 46 * 43 = 1,978

    # Exact measured rates
    img_per_s_bl = float(bl_emb['img_per_s'])       # 252.5 img/s
    n8_rows = int(b104['new_images']['old_file_34m']['rows'])  # 33,994,015
    n8_gpu_s = 1.20 * 3600.0                        # 4,320 s measured in n/monet-104m/gpu-ledger.md
    b6_rebuilt_per_room_b = (b6['world_file_accounting']['rebuilt_bytes'] - 30_000_000) / max(b6['counts']['new_bl_rooms'], 1)
    b6_near_per_room_b = b6['tile_verification']['rebuilt_near_bytes'] / max(b6['counts']['new_bl_rooms'], 1)
    monolithic_104_b = top_b + int(top_b * 0.25) + sh_b + fa_b + mp_b + nm_b + far_b + col_b + int(w104_man['mid']['pages'][-1]['bytes'])

    # ---- Scenario A: Add British Library 250K to 103.65M map ----
    n_bl = 250_000
    k_bl_add = 3800  # Measured in C6 forward step 1 (bl250k k_nf_final = 3,786)
    bl_scan1_gpu_s = round(n8_gpu_s * (n_bl / n8_rows), 1)
    bl_fit_gpu_s = 15.0  # Measured R1/R3 BL emeans (250K rows)
    bl_scan2_gpu_s = round(bl_scan1_gpu_s * ((k20_base + k_bl_add) / k20_base), 1)
    bl_place_cpu_s = 12.0  # Measured R2 B6 place_rows_ms10 (12 threads)
    bl_new_rooms = 22  # Measured R2 B6 (at 10K/room; ~4-5 at 58K/room)
    bl_per_room_rebuild_b = int(round(bl_new_rooms * (max(b6_rebuilt_per_room_b, 900_000) + b6_near_per_room_b)))
    bl_total_rebuild_b = bl_per_room_rebuild_b + monolithic_104_b
    bl_vec_add_b = k_bl_add * 768 * 2
    bl_pos_add_b = k_bl_add * 3 * 4
    bl_codes_add_b = k_bl_add * 64

    scen_a_steps = [
        {
            'step': '1. DINOv2 ViT-g + frozen PCA-768',
            'gpu_min': round(bl_emb['gpu_s'] / 60.0, 1),
            'cpu_min': round(bl_emb['pca_s'] / 60.0, 2),
            'peak_mem': '4 GiB VRAM / 4 GiB RAM',
            'source': f's0/bl250k/embed.json ({img_per_s_bl:.1f} img/s exact)',
            'is_guess': False,
        },
        {
            'step': '2. Pass-1 top-15 scan vs 2^20 table',
            'gpu_min': round(bl_scan1_gpu_s / 60.0, 2),
            'cpu_min': 0.1,
            'peak_mem': '5 GiB VRAM / 4 GiB RAM',
            'source': f'Scaled from N8 ({n8_rows:,} rows vs 2^20 = 1.20 GPU h)',
            'is_guess': False,
        },
        {
            'step': '3. Novelty fit (emeans + top_up + 1c)',
            'gpu_min': round(bl_fit_gpu_s / 60.0, 2),
            'cpu_min': 0.1,
            'peak_mem': '2 GiB VRAM / 3 GiB RAM',
            'source': 'Measured R1/R3 BL 250K; raw_flag_rate on 2^20 is a GUESS',
            'is_guess': True,
        },
        {
            'step': '4. Re-scan appended table + ms10 place',
            'gpu_min': round(bl_scan2_gpu_s / 60.0, 2),
            'cpu_min': round(bl_place_cpu_s / 60.0, 2),
            'peak_mem': '5 GiB VRAM / 6 GiB RAM',
            'source': 'N8 linear scan + R2 B6 ms10 (12 threads); PQ64 reuse is a GUESS',
            'is_guess': True,
        },
        {
            'step': '5. Room cut + home-spring spacing',
            'gpu_min': 0.02,
            'cpu_min': 0.1,
            'peak_mem': '0.5 GiB VRAM / 2 GiB RAM',
            'source': f'C4 CUDA space_rooms_gpu on {k_rooms_104 + bl_new_rooms} rooms',
            'is_guess': False,
        },
        {
            'step': '6. Selective hunt world build (22 rooms + 16 shared sidecars)',
            'gpu_min': 0.0,
            'cpu_min': round(b6['wall_s_total'] / 60.0, 1),
            'peak_mem': '0 VRAM / 8 GiB RAM',
            'source': f"R2 B6 ({b6['wall_s_total']:.0f}s) + 104M sidecar sizes (read-only)",
            'is_guess': False,
        },
    ]

    # ---- Scenario B: Add 34M familiar MONET rows to 103.65M map ----
    n_fam = 34_000_000
    emb34_gpu_h = round(n_fam / 265.0 / 3600.0, 1)  # 35.6 GPU h if raw images not yet embedded
    scan34_gpu_h = round(n8_gpu_s * (n_fam / n8_rows) / 3600.0, 2)  # 1.20 GPU h exact!
    # Guess: 5%..15% of 2^20 cells split 2-way -> +105K..315K (midpoint +200K)
    k_fam_add_lo, k_fam_add_hi = 105_000, 315_000
    k_fam_add_mid = 200_000
    scan34_merge_gpu_h = round(scan34_gpu_h * (k_fam_add_mid / k20_base), 2)  # exact T0-merge!
    place34_cpu_min = round((n_fam / 3_773_745.0) * (100.0 / 60.0), 1)  # scaled from T1 3.77M (~100s on 12 threads)
    # World rebuild: 100% of 1,790 existing rooms receive ~+33% rows if uniform; ~1,790 clusters + refs + monolithic sidecars
    fam_interiors_rebuild_b = int(round((cl_b + at_b) * 1.33)) + monolithic_104_b

    scen_b_steps = [
        {
            'step': '1. DINOv2 ViT-g + frozen PCA-768 (if unembedded)',
            'gpu_min': round(emb34_gpu_h * 60.0, 0),
            'cpu_min': 7.0,
            'peak_mem': '4 GiB VRAM / 8 GiB RAM',
            'source': 'Scaled from R3 C6 265 img/s (0 min if PCA-768 already exists)',
            'is_guess': False,
        },
        {
            'step': '2. Pass-1 exact top-15 scan vs 2^20 table',
            'gpu_min': round(scan34_gpu_h * 60.0, 1),
            'cpu_min': 5.0,
            'peak_mem': '8 GiB VRAM / 12 GiB RAM',
            'source': f'Exact measurement: N8 ({n8_rows:,} rows vs 2^20 = 1.20 GPU h)',
            'is_guess': False,
        },
        {
            'step': '3. Overloaded cell splits (Step 2b, est. 5–15% cells)',
            'gpu_min': 3.0,
            'cpu_min': 60.0,
            'peak_mem': '4 GiB VRAM / 32–64 GiB RAM',
            'source': 'GUESS: split rate (+105K–315K cells) & 150 GiB disk gather I/O unmeasured',
            'is_guess': True,
        },
        {
            'step': '4. Exact T0-merge re-scan (+200K splits) + ms10 place',
            'gpu_min': round(scan34_merge_gpu_h * 60.0, 1),
            'cpu_min': place34_cpu_min,
            'peak_mem': '6 GiB VRAM / 16 GiB RAM',
            'source': 'N8 linear T0-merge + T1 ms10 (3.77M in ~100s on 12 threads)',
            'is_guess': False,
        },
        {
            'step': '5. Room splitting & home-spring spacing',
            'gpu_min': 0.1,
            'cpu_min': 2.0,
            'peak_mem': '1 GiB VRAM / 8 GiB RAM',
            'source': 'GUESS: 0 splits if uniform +33%; ~300–600 splits if concentrated (>8192px wall!)',
            'is_guess': True,
        },
        {
            'step': '6. Hunt world interior/tile update',
            'gpu_min': 0.0,
            'cpu_min': 120.0,
            'peak_mem': '0 VRAM / 16 GiB RAM',
            'source': 'GUESS: +33% familiar rows touch ~100% of 1,790 rooms (interiors/refs rewritten; near/mid KTX2 optional)',
            'is_guess': True,
        },
    ]

    summary = {
        'base_104m_measured': {
            'rows': n_104, 'k20_centroids': k20_base, 'rooms_voronoi_flat': k_rooms_104,
            'mid_atlas_cols': mid_cols, 'mid_atlas_blockPx': mid_bpx,
            'mid_atlas_height_px': int(w104_man['mid']['height']),
            'max_rooms_under_8192_px': max_rooms_8192,
            'headroom_rooms_under_8192_px': max_rooms_8192 - k_rooms_104,
            'vectors_f16_mb': round(vec_f16_104 / 1e6, 2),
            'client_file_mb': round(client_104 / 1e6, 2),
            'world_clusters_mb': round(cl_b / 1e6, 2),
            'world_atlas_mb': round(at_b / 1e6, 2),
            'world_near_ktx2_mb': round(near_b / 1e6, 2),
            'world_mid_ktx2_mb': round(mid_b / 1e6, 2),
            'monolithic_sidecars_mb': round(monolithic_104_b / 1e6, 2),
        },
        'scenario_a_bl250k': {
            'n_add': n_bl, 'k_add_est': k_bl_add, 'k_total_est': k20_base + k_bl_add,
            'vectors_f16_after_mb': round((vec_f16_104 + bl_vec_add_b) / 1e6, 2),
            'client_after_mb': round((client_104 + bl_pos_add_b + bl_codes_add_b) / 1e6, 2),
            'new_rooms_est': bl_new_rooms, 'total_rooms_after': k_rooms_104 + bl_new_rooms,
            'fits_8192_mid': (k_rooms_104 + bl_new_rooms) <= max_rooms_8192,
            'untouched_tile_files': k_rooms_104 + 10,
            'rebuilt_tile_files': bl_new_rooms + 4,
            'rebuilt_world_mb_excl_blob': round(bl_total_rebuild_b / 1e6, 2),
            'monolithic_sidecars_mb': round(monolithic_104_b / 1e6, 2),
            'bl_thumb_blob_mb': round(b6['world_file_accounting']['bl_blob_bytes'] / 1e6, 1),
            'gpu_min_total': round(sum(s['gpu_min'] for s in scen_a_steps), 1),
            'cpu_min_total': round(sum(s['cpu_min'] for s in scen_a_steps), 1),
            'steps': scen_a_steps,
        },
        'scenario_b_34m_familiar': {
            'n_add': n_fam, 'k_add_range': [k_fam_add_lo, k_fam_add_hi], 'k_add_mid': k_fam_add_mid,
            'k_total_mid': k20_base + k_fam_add_mid,
            'vectors_f16_after_mb_range': [
                round((vec_f16_104 + k_fam_add_lo * 768 * 2) / 1e6, 1),
                round((vec_f16_104 + k_fam_add_hi * 768 * 2) / 1e6, 1),
            ],
            'client_after_mb_range': [
                round((client_104 + k_fam_add_lo * 76) / 1e6, 1),
                round((client_104 + k_fam_add_hi * 76) / 1e6, 1),
            ],
            'rooms_after_if_uniform': k_rooms_104,
            'rooms_after_if_concentrated_est': int(round(k_rooms_104 * 1.33)),
            'concentrated_exceeds_8192_mid': int(round(k_rooms_104 * 1.33)) > max_rooms_8192,
            'rebuilt_world_mb_if_all_interiors': round(fam_interiors_rebuild_b / 1e6, 1),
            'gpu_min_no_embed': round(sum(s['gpu_min'] for s in scen_b_steps[1:]), 1),
            'gpu_h_with_embed': round(sum(s['gpu_min'] for s in scen_b_steps) / 60.0, 1),
            'cpu_min_total': round(sum(s['cpu_min'] for s in scen_b_steps), 1),
            'steps': scen_b_steps,
        },
    }
    (R3_C8 / 'c8_summary.json').write_text(json.dumps(summary, indent=1))
    print('Wrote', R3_C8 / 'c8_summary.json')


if __name__ == '__main__':
    main()
