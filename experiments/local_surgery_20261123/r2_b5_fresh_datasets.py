"""Round 2 — B5 Step 2: Pre-registered second-pass rule (> 100 rows per new fine centroid)
tested on fresh image datasets NOT used in Round 1:
  1. prelinger:           23,125 archival film frames from /data/moments/frames/ (label = film_id)
  2. bl_covers_disjoint:  ~47,312 British Library 'covers' disjoint from Round 1's bl250k
  3. bl_plates_disjoint:  50,000 British Library 'plates' disjoint from Round 1's bl250k (seed 0)

Protocol strictly enforced in code:
- Embed each dataset with cached facebook/dinov2-giant + frozen MONET PCA-768 (no downloads!).
- Run Pass 1 (rule 1b, 3 seeds: 0, 1, 2), compute exact pass-1 `rows_per_new_fine_centroid`,
  and WRITE `prediction.json` to disk BEFORE running or scoring Pass 2!
- Then run Pass 2 (rule 1b, 3 seeds: 0, 1, 2), score both against exact truth over 19.33M + fresh,
  and evaluate the pre-registered line (within 0.5 pt of the better version at 15 and 100 neighbors).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    BL_THUMBS,
    H2_MODEL,
    M1,
    OUT,
    S0,
    check_disk,
    check_gpu_free_min,
    exact_topk_gpu,
    lease,
    log,
    log_ledger,
    project_net,
    space_rooms,
    apply_frozen_pca,
    load_pca_model,
)
from experiments.local_surgery_20261123.surgery_core import (
    chain_step,
    compute_lab_frame,
    compute_ood_ratio,
    compute_truth_gpu,
    cut_rooms_kmeans,
    place_rows_ms10,
    push_outside_spheres,
    room_stats,
    run_emeans_subproc,
    score_map_gpu,
    stability_metrics,
    summarize_scores_by_group,
    voxel_purity_512,
)
from experiments.local_surgery_20261123.s0_embed import preprocess_pil
from experiments.local_surgery_20261123.s2b_s3_external import T0_19M, _concat_reader, _m1_slice_reader

R2_B5 = OUT / 'r2' / 'b5_fresh'
MODEL_DIR = S0 / 'models' / 'dinov2-giant'
PREREG_RPC_THRESHOLD = 100.0
SEEDS = (0, 1, 2)


def embed_image_list(tag: str, out_dir: Path, paths: list[str], extra_meta: dict[str, list]) -> tuple[Path, Path]:
    """Embed a list of image paths with cached DINOv2 ViT-g + frozen MONET PCA-768."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pca_p = out_dir / 'pca768.f16.npy'
    meta_p = out_dir / 'meta.parquet'
    if pca_p.exists() and meta_p.exists():
        log(f'B5 embed {tag} already cached ({len(paths):,} rows)')
        return pca_p, meta_p

    import torch
    from transformers import AutoModel

    n = len(paths)
    log(f'B5 embed {tag}: embedding {n:,} images with cached DINOv2 ViT-g...')
    mean, comps = load_pca_model()
    dino1536 = np.empty((n, 1536), dtype=np.float32)

    def load_one(p):
        try:
            with Image.open(p) as im:
                return preprocess_pil(im.convert('RGB'))
        except Exception:
            return np.zeros((3, 224, 224), dtype=np.float32)

    g = lease(f'b5-embed-{tag}')
    t0 = time.monotonic()
    try:
        check_gpu_free_min(4096, f'b5-embed-{tag}')
        torch.cuda.set_per_process_memory_fraction(26 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
        model = AutoModel.from_pretrained(str(MODEL_DIR), torch_dtype=torch.bfloat16, local_files_only=True).cuda().eval()
        bs = 128
        with ThreadPoolExecutor(max_workers=8) as ex, torch.inference_mode():
            for a in range(0, n, bs):
                b = min(n, a + bs)
                batch_arr = np.stack(list(ex.map(load_one, paths[a:b])), axis=0)
                x = torch.from_numpy(batch_arr).cuda(non_blocking=True).to(torch.bfloat16)
                out = model(pixel_values=x).last_hidden_state[:, 0, :].float()
                out = out / out.norm(dim=1, keepdim=True).clamp(min=1e-12)
                dino1536[a:b] = out.cpu().numpy()
                if a % (bs * 50) == 0:
                    log(f'  embed {tag}: {b:,}/{n:,} ({b / max(time.monotonic() - t0, 1e-3):.1f} img/s)')
        del model
        torch.cuda.empty_cache()
        wall = time.monotonic() - t0
    finally:
        g.release()

    pca768, ret = apply_frozen_pca(dino1536, mean, comps)
    np.save(pca_p, pca768.astype(np.float16))
    df = pd.DataFrame({'path': paths, **extra_meta})
    df.to_parquet(meta_p, index=False)
    info = {
        'tag': tag, 'n': n, 'wall_s': round(wall, 1), 'img_per_s': round(n / max(wall, 1e-3), 1),
        'pca_unit_subspace_ret_mean': round(float(ret.mean()), 4),
    }
    (out_dir / 'embed.json').write_text(json.dumps(info, indent=1))
    log_ledger('gpu', f'r2-b5-embed-{tag}', wall, n=n, ret=info['pca_unit_subspace_ret_mean'])
    log(f'B5 embed {tag} DONE:', json.dumps(info))
    return pca_p, meta_p


def prepare_fresh_datasets() -> list[dict]:
    """Prepare 3 fresh datasets already on disk (zero downloads):
    1. prelinger: /data/moments/frames (all 23,125 archival film frames; label = film_id)
    2. bl_covers_disjoint: all BL covers NOT in Round 1's bl250k (~47,312 single-subcollection images)
    3. bl_plates_disjoint: 50,000 BL plates NOT in Round 1's bl250k (seed 0, single-subcollection)
    """
    r1_bl_paths = set(pd.read_parquet(S0 / 'bl250k' / 'meta.parquet')['path'].tolist())
    specs = []

    # 1. Prelinger film frames
    prel_root = Path('/data/moments/frames')
    prel_paths, prel_films = [], []
    for fdir in sorted(prel_root.iterdir()):
        if not fdir.is_dir():
            continue
        for img in sorted(fdir.iterdir()):
            if img.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp'):
                prel_paths.append(str(img))
                prel_films.append(fdir.name)
    specs.append({
        'tag': 'prelinger',
        'description': 'Prelinger archive film frames (/data/moments/frames), completely unseen visual domain',
        'paths': prel_paths, 'extra_meta': {'film_id': prel_films}, 'label_cols': ['film_id'],
    })

    # 2. Disjoint BL covers (single sub-collection)
    cov_all = sorted(str(p) for p in (BL_THUMBS / 'covers').iterdir() if p.is_file())
    cov_disj = [p for p in cov_all if p not in r1_bl_paths]
    specs.append({
        'tag': 'bl_covers_disjoint',
        'description': 'British Library covers sub-collection only, 100% disjoint from Round 1 bl250k',
        'paths': cov_disj, 'extra_meta': {'subset': ['covers'] * len(cov_disj)}, 'label_cols': [],
    })

    # 3. Disjoint BL plates (50,000 sample, seed 0, single sub-collection)
    plt_all = sorted(str(p) for p in (BL_THUMBS / 'plates').iterdir() if p.is_file())
    plt_disj = [p for p in plt_all if p not in r1_bl_paths]
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(plt_disj), min(50_000, len(plt_disj)), replace=False))
    plt_sel = [plt_disj[i] for i in pick]
    specs.append({
        'tag': 'bl_plates_disjoint',
        'description': 'British Library plates sub-collection only (50K sample, seed 0), 100% disjoint from Round 1 bl250k',
        'paths': plt_sel, 'extra_meta': {'subset': ['plates'] * len(plt_sel)}, 'label_cols': [],
    })

    for sp in specs:
        pca_p, meta_p = embed_image_list(sp['tag'], R2_B5 / sp['tag'], sp['paths'], sp['extra_meta'])
        sp['pca_path'] = pca_p
        sp['meta_path'] = meta_p
        sp['n'] = len(sp['paths'])
    return specs


def evaluate_fresh_dataset(spec: dict, ds_idx: int) -> dict:
    """Run Arm 0, Pass 1 (3 seeds) -> WRITE PRE-REGISTERED PREDICTION -> Pass 2 (3 seeds) on 19.33M MONET + fresh."""
    tag = spec['tag']
    ddir = R2_B5 / tag
    out_p = ddir / 'b5_eval.json'
    if out_p.exists():
        log(f'B5 eval {tag} already done')
        return json.loads(out_p.read_text())

    frozen = json.loads((OUT / 'frozen-settings.json').read_text())
    ratio_thr = float(frozen['novelty_ood_ratio_threshold'])
    min_grp = int(frozen['min_group_size'])
    spr = float(frozen['spring_weight'])
    target_room_size = int(frozen['target_room_size'])

    X0_mm = np.load(M1 / 'pca768.f16.npy', mmap_mode='r')
    X1_mm = np.load(spec['pca_path'], mmap_mode='r')
    N0, N1 = len(X0_mm), len(X1_mm)
    N_all = N0 + N1
    meta = pd.read_parquet(spec['meta_path'])

    C18_t0 = np.load(M1 / 'levels' / '18' / 'centroids.npy')
    K18_0 = len(C18_t0)
    W18_t0 = np.load(T0_19M / 'w18_t0.npy')
    pos_t0 = np.load(T0_19M / 'pos_t0.f32.npy')
    row_room_t0 = np.load(T0_19M / 'row_room_t0.i32.npy')
    rz0 = np.load(T0_19M / 'rooms_t0.npz')
    node_room_t0, c18_mass_t0 = rz0['node_room'], rz0['c18_mass']
    rcen_t0, rrad_t0, rspaced_t0 = rz0['rcen'], rz0['rrad'], rz0['rspaced']
    n_r0 = len(rcen_t0)
    cos1_p01 = float(json.loads((T0_19M / 't0_summary.json').read_text())['cos1_t0_p01'])
    c18_radii_t0 = np.load(T0_19M / 'c18_radii.f32.npy')

    # Queries + exact truth over 19.33M + fresh
    rng = np.random.default_rng(0)
    q_old = np.load(T0_19M / 'q_old.i32.npy')
    q_new_loc = np.sort(rng.choice(N1, min(1536, N1), replace=False)).astype(np.int32)
    q_pos = np.concatenate([q_old, N0 + q_new_loc]).astype(np.int32)
    q_group = np.concatenate([np.zeros(len(q_old), np.uint8), np.ones(len(q_new_loc), np.uint8)])
    q_vecs = np.concatenate([np.asarray(X0_mm[q_old], np.float32), np.asarray(X1_mm[q_new_loc], np.float32)], 0)

    tt_p = ddir / 'truth_full.i32.npy'
    if not tt_p.exists():
        tt_full, _ = compute_truth_gpu(_concat_reader(X0_mm, X1_mm), N_all, q_pos, q_vecs, tag=f'b5-{tag}')
        np.save(tt_p, tt_full)
    tt_full = np.load(tt_p)

    dom_labels = np.concatenate([np.zeros(N0, np.int32), np.ones(N1, np.int32)])
    extra_labels = {}
    for col in spec['label_cols']:
        vals = meta[col].fillna('__NA__').astype(str).to_numpy()
        _, codes = np.unique(vals, return_inverse=True)
        fl = np.full(N_all, -1, np.int32); fl[N0:] = codes.astype(np.int32)
        extra_labels[col] = fl

    # Search fresh dataset against T0's C18
    g = lease(f'b5-{tag}-on-t0')
    try:
        I15_t1_0, S15_t1_0 = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C18_t0, k=15, tag=f'b5-{tag}-on-t0')
    finally:
        g.release()
    cos1_t1 = S15_t1_0[:, 0].astype(np.float32)
    ood_t1 = compute_ood_ratio(S15_t1_0, I15_t1_0, c18_radii_t0)
    raw_nov_mask = (cos1_t1 < cos1_p01) | (ood_t1 > ratio_thr)
    raw_nov_idx = np.flatnonzero(raw_nov_mask).astype(np.int32)
    raw_p = ddir / 'raw_nov_idx.i32.npy'
    np.save(raw_p, raw_nov_idx)

    def eval_run(rtag: str, pos_t1_new: np.ndarray, W_app: np.ndarray, C_app: np.ndarray, c0_t1: np.ndarray, seed: int, extra: dict):
        pos_all = np.concatenate([pos_t0, pos_t1_new], 0)
        app_mass = np.zeros(len(C_app), np.int64); app_mass[:K18_0] = c18_mass_t0; np.add.at(app_mass, c0_t1, 1)
        nr = np.full(len(C_app), -1, np.int32); nr[:K18_0] = node_room_t0
        nov_mass = int(app_mass[K18_0:].sum())
        kn = max(4, int(round(nov_mass / target_room_size)))
        nl, _ = cut_rooms_kmeans(W_app[K18_0:], np.maximum(app_mass[K18_0:], 1), kn, seed=seed) if len(C_app) > K18_0 else (np.zeros(0, np.int32), None)
        if len(C_app) > K18_0:
            nr[K18_0:] = n_r0 + nl
        n_r_after = int(nr.max()) + 1
        _, rcen_a, rrad_a = room_stats(W_app, app_mass, nr, n_r_after)
        untouched = np.arange(n_r0, dtype=np.int32)
        init_p = rcen_a.copy(); init_p[untouched] = rspaced_t0[untouched]
        fm = np.zeros(n_r_after, bool); fm[untouched] = True
        rsp_a = space_rooms(init_p, rrad_a, scale=1.5, gap=1.3, fixed_mask=fm, spring_weight=spr)
        rr_all = np.concatenate([row_room_t0, nr[c0_t1].astype(np.int32)])

        sc = score_map_gpu(pos_all, q_pos, tt_full, tag=f'b5-{tag}-{rtag}')
        by_g = summarize_scores_by_group(sc, q_group, {0: 'old', 1: 'new_novel'}, labels=dom_labels, q_pos=q_pos)
        nm = q_group == 1
        for col, larr in extra_labels.items():
            ql, nl_ = larr[q_pos[nm]], larr[sc['top15'][nm]]
            v = ql >= 0
            if v.any(): by_g['new_novel'][f'purity15_{col}'] = round(100.0 * float((nl_[v] == ql[v, None]).mean()), 2)
        stab = stability_metrics(pos_t0, pos_all[:N0], rspaced_t0, rrad_t0, rsp_a, untouched)
        _, near_r = cKDTree(rcen_t0).query(pos_t1_new, k=1)
        in_sph = float((np.linalg.norm(pos_t1_new - rcen_t0[near_r], axis=1) < rrad_t0[near_r]).mean())
        return {
            'scores': by_g, 'stability': stab,
            'containment': {
                'novel_in_new_rooms': round(float((rr_all[N0:] >= n_r0).mean()), 4),
                'novel_inside_t0_sphere': round(in_sph, 4),
                **extra,
            },
        }

    # Arm 0 (frozen append)
    pos_t1_0 = place_rows_ms10(I15_t1_0, _m1_slice_reader(X1_mm), W18_t0, C18_t0, threads=12)
    arm0 = eval_run('arm0', pos_t1_0, W18_t0, C18_t0, I15_t1_0[:, 0], 0, {'pass': 0})

    # ---- PHASE 1: Run Pass 1 across all 3 seeds & compute rows_per_new_fine_centroid ----
    p1_results = {}
    recruited_by_seed = {}
    rpcs = []
    for s in SEEDS:
        sd = ddir / f's{s}'; sd.mkdir(exist_ok=True)
        k_cand = max(16, int(round(len(raw_nov_idx) / 64.0)))
        spec_raw = {'mode': 'npy', 'path': str(spec['pca_path']), 'indices_path': str(raw_p)}
        C_cand = run_emeans_subproc(spec_raw, k_cand, sd / 'c_cand.npy', seed=20265000 + ds_idx * 100 + s, epochs=5, tag=f'b5-{tag}-p1f-s{s}')
        g = lease(f'b5-{tag}-filt-s{s}')
        try:
            Ic, Sc = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[raw_nov_idx[a:b]], np.float32), len(raw_nov_idx), C_cand, k=1, tag=f'b5-{tag}-fa-s{s}')
        finally:
            g.release()
        beats = Sc[:, 0] >= cos1_t1[raw_nov_idx]
        cnt = np.bincount(Ic[beats, 0], minlength=len(C_cand))
        keep_c = np.flatnonzero(cnt >= min_grp)
        if len(keep_c) < 8:
            keep_c = np.flatnonzero(cnt >= 10)
        C_nf = C_cand[keep_c]
        km = np.zeros(len(C_cand), bool); km[keep_c] = True
        kept_idx = raw_nov_idx[beats & km[Ic[:, 0]]]
        kept_p = sd / 'kept_idx.i32.npy'; np.save(kept_p, kept_idx)

        k_nc = max(8, int(round(len(C_nf) / 32.0)))
        C_nc = run_emeans_subproc({'mode': 'npy', 'path': str(spec['pca_path']), 'indices_path': str(kept_p)},
                                  k_nc, sd / 'c_nc.npy', seed=20265030 + ds_idx * 100 + s, epochs=5, tag=f'b5-{tag}-p1c-s{s}')
        C_app = np.concatenate([C18_t0, C_nf], 0)
        g = lease(f'b5-{tag}-p1app-s{s}')
        try:
            par_fc, _ = exact_topk_gpu(C_nf, len(C_nf), C_nc, k=min(15, len(C_nc)), tag=f'b5-{tag}-p1par-s{s}')
            I15_app, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app, k=15, tag=f'b5-{tag}-p1app-s{s}')
        finally:
            g.release()

        recruited = np.flatnonzero(I15_app[:, 0] >= K18_0).astype(np.int32)
        rpc = float(len(recruited) / max(len(C_nf), 1))
        rpcs.append(rpc)
        recruited_by_seed[s] = recruited

        W_nc = project_net(H2_MODEL, C_nc)
        W_nc, pushed = push_outside_spheres(W_nc, rcen_t0, rrad_t0, margin=1.2)
        W_nf = chain_step(C_nf, C_nc, W_nc, par_fc, rfrac=0.45, K=min(15, len(C_nc)))
        W_app = np.concatenate([W18_t0, W_nf], 0)
        pos_t1_p1 = place_rows_ms10(I15_app, _m1_slice_reader(X1_mm), W_app, C_app, threads=12)
        p1_results[f's{s}'] = eval_run(f'p1_s{s}', pos_t1_p1, W_app, C_app, I15_app[:, 0], s, {
            'pass': 1, 'raw_flag_rate': round(float(raw_nov_mask.mean()), 4),
            'k_new_fine': int(len(C_nf)), 'k_new_coarse': int(len(C_nc)),
            'recruited_rows': int(len(recruited)), 'rows_per_new_fine': round(rpc, 2),
        })

    # ---- PRE-REGISTERED PREDICTION WRITTEN BEFORE PASS 2 IS EVEN RUN! ----
    mean_rpc = float(np.mean(rpcs))
    predicted_choice = '2-pass' if mean_rpc > PREREG_RPC_THRESHOLD else '1-pass'
    pred_doc = {
        'dataset': tag, 'n': N1,
        'recorded_utc_before_pass2': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'preregistered_rule': f'run 2-pass iff pass-1 rows_per_new_fine_centroid > {PREREG_RPC_THRESHOLD}',
        'pass1_rows_per_new_fine_by_seed': [round(x, 2) for x in rpcs],
        'pass1_rows_per_new_fine_mean': round(mean_rpc, 2),
        'predicted_choice': predicted_choice,
    }
    (ddir / 'prediction.json').write_text(json.dumps(pred_doc, indent=1))
    log(f'B5 [{tag}] PRE-REGISTERED PREDICTION WRITTEN (BEFORE PASS 2): rpc={mean_rpc:.2f} -> predicts {predicted_choice}')

    # ---- PHASE 2: Now run Pass 2 across all 3 seeds and score! ----
    p2_results = {}
    for s in SEEDS:
        sd = ddir / f's{s}'
        recruited = recruited_by_seed[s]
        rec_p = sd / 'recruited_idx.i32.npy'; np.save(rec_p, recruited)
        k_f2 = max(16, int(round(len(recruited) / 64.0)))
        k_c2 = max(8, int(round(k_f2 / 32.0)))
        spec_r = {'mode': 'npy', 'path': str(spec['pca_path']), 'indices_path': str(rec_p)}
        C_nf2 = run_emeans_subproc(spec_r, k_f2, sd / 'c_nf2.npy', seed=20265060 + ds_idx * 100 + s, epochs=5, tag=f'b5-{tag}-p2f-s{s}')
        C_nc2 = run_emeans_subproc(spec_r, k_c2, sd / 'c_nc2.npy', seed=20265080 + ds_idx * 100 + s, epochs=5, tag=f'b5-{tag}-p2c-s{s}')
        C_app2 = np.concatenate([C18_t0, C_nf2], 0)
        g = lease(f'b5-{tag}-p2app-s{s}')
        try:
            par2, _ = exact_topk_gpu(C_nf2, len(C_nf2), C_nc2, k=min(15, len(C_nc2)), tag=f'b5-{tag}-p2par-s{s}')
            I15_app2, _ = exact_topk_gpu(lambda a, b: np.asarray(X1_mm[a:b], np.float32), N1, C_app2, k=15, tag=f'b5-{tag}-p2app-s{s}')
        finally:
            g.release()
        W_nc2 = project_net(H2_MODEL, C_nc2)
        W_nc2, _ = push_outside_spheres(W_nc2, rcen_t0, rrad_t0, margin=1.2)
        W_nf2 = chain_step(C_nf2, C_nc2, W_nc2, par2, rfrac=0.45, K=min(15, len(C_nc2)))
        W_app2 = np.concatenate([W18_t0, W_nf2], 0)
        pos_t1_p2 = place_rows_ms10(I15_app2, _m1_slice_reader(X1_mm), W_app2, C_app2, threads=12)
        p2_results[f's{s}'] = eval_run(f'p2_s{s}', pos_t1_p2, W_app2, C_app2, I15_app2[:, 0], s, {
            'pass': 2, 'k_new_fine': int(len(C_nf2)), 'k_new_coarse': int(len(C_nc2)), 'recruited_rows': int(len(recruited)),
        })

    # Evaluate pre-registered line: within 0.5 pt of the better version at 15 and 100 neighbors!
    p1_15 = float(np.mean([p1_results[f's{s}']['scores']['new_novel']['wide15'] for s in SEEDS]))
    p1_100 = float(np.mean([p1_results[f's{s}']['scores']['new_novel']['wide100'] for s in SEEDS]))
    p2_15 = float(np.mean([p2_results[f's{s}']['scores']['new_novel']['wide15'] for s in SEEDS]))
    p2_100 = float(np.mean([p2_results[f's{s}']['scores']['new_novel']['wide100'] for s in SEEDS]))
    chosen_15 = p2_15 if predicted_choice == '2-pass' else p1_15
    chosen_100 = p2_100 if predicted_choice == '2-pass' else p1_100
    gap_15 = chosen_15 - max(p1_15, p2_15)
    gap_100 = chosen_100 - max(p1_100, p2_100)
    passed_line = (gap_15 >= -0.5) and (gap_100 >= -0.5)

    doc = {
        'dataset': tag, 'description': spec['description'], 'n': N1,
        'embed': json.loads((ddir / 'embed.json').read_text()),
        'prediction': pred_doc,
        'arm0': arm0, 'pass1': p1_results, 'pass2': p2_results,
        'comparison': {
            'p1_mean_w15_w100': [round(p1_15, 2), round(p1_100, 2)],
            'p2_mean_w15_w100': [round(p2_15, 2), round(p2_100, 2)],
            'chosen_gap_vs_best_w15': round(gap_15, 2),
            'chosen_gap_vs_best_w100': round(gap_100, 2),
            'passed_0p5_line': bool(passed_line),
        },
    }
    out_p.write_text(json.dumps(doc, indent=1))
    log(f'B5 [{tag}] DONE: pred={predicted_choice} (rpc={mean_rpc:.1f}) | p1={p1_15:.2f}/{p1_100:.2f} vs p2={p2_15:.2f}/{p2_100:.2f} | pass={passed_line}')
    return doc


def main():
    R2_B5.mkdir(parents=True, exist_ok=True)
    check_disk(forecast_gib=3.0, tag='r2_b5_fresh')
    t0 = time.monotonic()
    specs = prepare_fresh_datasets()
    all_res = {}
    for idx, sp in enumerate(specs):
        all_res[sp['tag']] = evaluate_fresh_dataset(sp, idx)
    (R2_B5 / 'b5_fresh_summary.json').write_text(json.dumps({'wall_s': round(time.monotonic() - t0, 1), 'datasets': all_res}, indent=1))
    log(f'B5 STEP 2 ALL FRESH DATASETS COMPLETE in {time.monotonic() - t0:.1f}s')


if __name__ == '__main__':
    main()
