"""S0.4 & S0.5:
1. Build deterministic 3-ch RGB composites (256px WebP) for RxRx3-core (6-ch JP2 -> Recursion RGB_MAP,
   1st-99.5th percentile clipping per channel) and verify RxRx1 RGBs.
2. Select 250,000 stratified British Library thumbs (seed 0 across covers, embellishments, medium, plates).
3. Embed BL 250K, RxRx1 (125,510), and RxRx3-core (222,601) with facebook/dinov2-giant (1536-d CLS,
   short256 + center_crop 224, exact BitImageProcessor match to MONET's dino1536).
4. Keep 1536-d f16 and apply frozen MONET PCA-768 -> pca768.f16.npy.
5. Run S0.5 PCA Check: norm^2 retention & 15-NN overlap (1536-d vs PCA-768) for held-out MONET, BL 250K,
   RxRx1, and RxRx3-core, plus RxRx3-core label purity vs shipped OpenPhenom embeddings.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    BL_THUMBS,
    M1,
    PCA_MODEL,
    S0,
    apply_frozen_pca,
    check_disk,
    check_gpu_free_min,
    exact_topk_gpu,
    lease,
    load_pca_model,
    log,
    log_ledger,
)

# Recursion published Cell Painting channel colors (recursionpharma/rxrx1-utils/rxrx/io.py RGB_MAP)
RECURSION_RGB = np.array([
    [19, 0, 249],    # ch1: Hoechst (nuclei, blue)
    [42, 255, 31],   # ch2: ConA (ER, green)
    [255, 0, 25],    # ch3: Phalloidin (actin, red)
    [45, 255, 252],  # ch4: Syto14 (nucleoli/RNA, cyan)
    [250, 0, 253],   # ch5: MitoTracker (mitochondria, magenta)
    [254, 255, 40],  # ch6: WGA (Golgi/plasma membrane, yellow)
], dtype=np.float32)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess_pil(im: Image.Image) -> np.ndarray:
    """Exact match to facebook/dinov2-giant BitImageProcessor: short edge 256 bicubic -> center crop 224."""
    if im.mode != 'RGB':
        im = im.convert('RGB')
    w, h = im.size
    if w < h:
        nw, nh = 256, max(224, int(round(h * 256 / w)))
    else:
        nh, nw = 256, max(224, int(round(w * 256 / h)))
    if (w, h) != (nw, nh):
        im = im.resize((nw, nh), Image.BICUBIC)
    left = (nw - 224) // 2
    top = (nh - 224) // 2
    im = im.crop((left, top, left + 224, top + 224))
    arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) * (1.0 / 255.0)
    return (arr - MEAN) / STD


def composite_6ch_to_rgb(ch_imgs: list[np.ndarray], out_size: int = 256) -> Image.Image:
    """Convert 6 grayscale channels -> 1 RGB image using Recursion's published RGB_MAP with
    per-channel 1st-99.5th percentile clipping (plan-local-surgery-map-updates-20261123.md).
    """
    h, w = ch_imgs[0].shape[:2]
    acc = np.zeros((h, w, 3), dtype=np.float32)
    for c_idx in range(6):
        ch = ch_imgs[c_idx].astype(np.float32)
        if ch.ndim == 3:
            ch = ch[:, :, 0]
        lo = float(np.percentile(ch, 1.0))
        hi = float(np.percentile(ch, 99.5))
        if hi > lo + 1e-6:
            norm = np.clip((ch - lo) / (hi - lo), 0.0, 1.0)
        else:
            norm = np.zeros_like(ch)
        acc += norm[:, :, None] * RECURSION_RGB[c_idx][None, None, :]
    rgb = np.clip(acc, 0.0, 255.0).astype(np.uint8)
    im = Image.fromarray(rgb, mode='RGB')
    if out_size and im.size != (out_size, out_size):
        im = im.resize((out_size, out_size), Image.BICUBIC)
    return im


def embed_paths_gpu(paths: list[str], out_dir: Path, tag: str, batch_size: int = 128, workers: int = 8):
    """Embed a list of RGB image paths with facebook/dinov2-giant -> dino1536.f16.npy + pca768.f16.npy."""
    import torch
    from transformers import AutoModel

    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'pca768.f16.npy').exists() and (out_dir / 'embed.json').exists():
        log(f'embed {tag} already done')
        return

    n = len(paths)
    dino_path = out_dir / 'dino1536.f16.npy'
    pca_path = out_dir / 'pca768.f16.npy'
    ret_path = out_dir / 'pca_ret.f32.npy'

    dino_mm = np.lib.format.open_memmap(dino_path, mode='w+', dtype=np.float16, shape=(n, 1536))
    mean, comps = load_pca_model()

    def load_one(p: str) -> np.ndarray:
        try:
            with Image.open(p) as im:
                return preprocess_pil(im)
        except Exception:
            return np.zeros((3, 224, 224), dtype=np.float32)

    g = lease(f'embed-{tag}')
    t0 = time.monotonic()
    try:
        mdir = S0 / 'models' / 'dinov2-giant'
        model = AutoModel.from_pretrained(str(mdir), dtype=torch.bfloat16).cuda().eval()
        check_gpu_free_min(1024, f'embed-{tag}')
        with ThreadPoolExecutor(max_workers=workers) as ex, torch.no_grad():
            for a in range(0, n, batch_size):
                b = min(n, a + batch_size)
                batch = np.stack(list(ex.map(load_one, paths[a:b])), axis=0)
                x = torch.from_numpy(batch).to('cuda', dtype=torch.bfloat16, non_blocking=True)
                out = model(pixel_values=x).last_hidden_state[:, 0].float()
                out = torch.nn.functional.normalize(out, dim=1)
                dino_mm[a:b] = out.cpu().numpy().astype(np.float16)
                if (a // batch_size) % 200 == 0:
                    el = time.monotonic() - t0
                    log(f'embed {tag}: {b:,}/{n:,} ({b / max(el, 1e-3):.0f} img/s)')
        torch.cuda.synchronize()
        gpu_s = time.monotonic() - t0
        del model
        torch.cuda.empty_cache()
    finally:
        g.release()

    dino_mm.flush()
    del dino_mm

    # Apply frozen MONET PCA-768 in chunks
    t1 = time.monotonic()
    dino_r = np.load(dino_path, mmap_mode='r')
    pca_mm = np.lib.format.open_memmap(pca_path, mode='w+', dtype=np.float16, shape=(n, 768))
    ret = np.empty(n, dtype=np.float32)
    for a in range(0, n, 50000):
        b = min(n, a + 50000)
        y, r = apply_frozen_pca(dino_r[a:b], mean, comps)
        pca_mm[a:b] = y.astype(np.float16)
        ret[a:b] = r
    pca_mm.flush()
    del pca_mm
    np.save(ret_path, ret)

    rec = {
        'tag': tag,
        'n': int(n),
        'gpu_s': round(gpu_s, 2),
        'pca_s': round(time.monotonic() - t1, 2),
        'img_per_s': round(n / max(gpu_s, 1e-3), 1),
        'pca_unit_subspace_ret_mean': round(float(ret.mean()), 4),
        'pca_unit_subspace_ret_p10_p50_p90': [round(float(x), 4) for x in np.percentile(ret, [10, 50, 90])],
    }
    (out_dir / 'embed.json').write_text(json.dumps(rec, indent=1))
    log_ledger('gpu', f'embed-{tag}', gpu_s, n=n, img_per_s=rec['img_per_s'])
    log(f'embed {tag} DONE:', json.dumps(rec))


def prep_bl250k():
    """Select 250,000 stratified British Library thumbs (seed 0) and embed them."""
    out = S0 / 'bl250k'
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / 'meta.parquet'
    if not meta_path.exists():
        rng = np.random.default_rng(0)
        subsets = ('covers', 'embellishments', 'medium', 'plates')
        all_rows = []
        for sub in subsets:
            files = sorted((BL_THUMBS / sub).glob('*.webp'))
            for f in files:
                all_rows.append((sub, f.stem, str(f)))
        df = pd.DataFrame(all_rows, columns=['subset', 'thumb_id', 'path'])
        # Stratified proportional sample of 250,000
        n_total = len(df)
        target = 250_000
        parts = []
        rem = target
        for i, sub in enumerate(subsets):
            sdf = df[df['subset'] == sub]
            k = rem if i == len(subsets) - 1 else int(round(target * len(sdf) / n_total))
            idx = np.sort(rng.choice(len(sdf), size=k, replace=False))
            parts.append(sdf.iloc[idx])
            rem -= k
        sel = pd.concat(parts, ignore_index=True)
        assert len(sel) == target
        sel.to_parquet(meta_path, index=False)
        log('bl250k selected:', sel['subset'].value_counts().to_dict())
    sel = pd.read_parquet(meta_path)
    embed_paths_gpu(sel['path'].tolist(), out, 'bl250k', batch_size=128)


def prep_rxrx1():
    """Verify WILDS RxRx1 125,510 RGB images and embed them."""
    out = S0 / 'rxrx1'
    out.mkdir(parents=True, exist_ok=True)
    r1_dir = S0 / 'raw' / 'rxrx1'
    meta_path = out / 'meta.parquet'
    if not meta_path.exists():
        df = pd.read_csv(r1_dir / 'metadata.csv')
        # Path format: images/<experiment>/Plate<plate>/<well>_s<site>.png
        paths = []
        for exp, plate, well, site in zip(df['experiment'], df['plate'], df['well'], df['site']):
            paths.append(str(r1_dir / 'images' / str(exp) / f'Plate{plate}' / f'{well}_s{site}.png'))
        df['path'] = paths
        # Verify first 100 and last 100 exist
        assert all(os.path.exists(p) for p in paths[:100] + paths[-100:]), 'RxRx1 image path mismatch'
        df.to_parquet(meta_path, index=False)
        log('rxrx1 meta saved:', len(df))
    df = pd.read_parquet(meta_path)
    embed_paths_gpu(df['path'].tolist(), out, 'rxrx1', batch_size=128)


def prep_rxrx3_rgb():
    """Stream RxRx3-core's 35 parquet shards, build deterministic 256px RGB WebP composites using
    Recursion's RGB_MAP + 1st-99.5th percentile clipping, save well metadata aligned with RGB paths,
    and delete raw parquet shards once verified to stay within disk ceiling (CPU only).
    """
    out = S0 / 'rxrx3'
    out.mkdir(parents=True, exist_ok=True)
    r3_dir = S0 / 'raw' / 'rxrx3-core'
    rgb_dir = out / 'rgb256'
    rgb_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out / 'meta.parquet'

    if meta_path.exists():
        log('rxrx3 RGB composites already done')
        return

    t0 = time.monotonic()
    shards = sorted((r3_dir / 'data').glob('train-*.parquet'))
    assert len(shards) == 35, f'Expected 35 rxrx3-core shards, found {len(shards)}'
    meta_csv = pd.read_csv(r3_dir / 'metadata_rxrx3_core.csv', low_memory=False)
    log(f'rxrx3-core metadata rows: {len(meta_csv)}, shards: {len(shards)}')

    pf0 = pq.ParquetFile(shards[0])
    b0 = pf0.read_row_group(0).slice(0, 12)
    keys0 = b0['__key__'].to_pylist()
    log('rxrx3-core sample keys:', keys0[:6])

    pending: dict[str, dict[int, bytes]] = {}
    written_wells: list[tuple[str, str]] = []

    def flush_well(wid: str, ch_map: dict[int, bytes]):
        ch_imgs = []
        for ch in (1, 2, 3, 4, 5, 6):
            with Image.open(io.BytesIO(ch_map[ch])) as im:
                ch_imgs.append(np.asarray(im))
        rgb = composite_6ch_to_rgb(ch_imgs, out_size=256)
        sub = rgb_dir / wid.split('_')[0]
        sub.mkdir(exist_ok=True)
        dst = sub / f'{wid}.webp'
        rgb.save(dst, format='WEBP', quality=85)
        return wid, str(dst)

    def parse_key(k: str) -> tuple[str, int]:
        if '/' in k:
            exp, plate_str, tail = k.split('/')
            plate = plate_str.removeprefix('Plate')
            tparts = tail.split('_')
            well = tparts[0]
            ch = int(tparts[-1])
            return f'{exp}_{plate}_{well}', ch
        parts = k.rsplit('_', 1)
        last = parts[1]
        ch = int(last[1:]) if last.startswith(('w', 'c')) else int(last)
        base = parts[0]
        if base.endswith('_s1') or base.endswith('_s2'):
            base = base.rsplit('_', 1)[0]
        return base, ch

    well_set = set(meta_csv['well_id'].astype(str))
    test_wid, test_ch = parse_key(keys0[0])
    log(f'parse_key({keys0[0]}) -> ({test_wid}, {test_ch}), in metadata: {test_wid in well_set}')
    assert test_wid in well_set, f'Key mismatch: {test_wid} not in metadata well_id'

    with ThreadPoolExecutor(max_workers=12) as ex:
        futures = []
        for si, sf in enumerate(shards):
            pf = pq.ParquetFile(sf)
            for batch in pf.iter_batches(batch_size=600, columns=['__key__', 'jp2']):
                ks = batch['__key__'].to_pylist()
                imgs = batch['jp2'].to_pylist()
                for k, im_struct in zip(ks, imgs):
                    wid, ch = parse_key(k)
                    raw_bytes = im_struct['bytes'] if isinstance(im_struct, dict) else im_struct
                    d = pending.setdefault(wid, {})
                    d[ch] = raw_bytes
                    if len(d) == 6:
                        ch_map = pending.pop(wid)
                        futures.append(ex.submit(flush_well, wid, ch_map))
                if len(futures) >= 1000:
                    for fut in futures:
                        written_wells.append(fut.result())
                    futures.clear()
            for fut in futures:
                written_wells.append(fut.result())
            futures.clear()
            if (si + 1) % 5 == 0 or si == len(shards) - 1:
                log(f'rxrx3-core RGB composite: shard {si+1}/{len(shards)}, wells={len(written_wells):,}, pending={len(pending)}, {time.monotonic()-t0:.0f}s')

    assert len(pending) == 0, f'Incomplete wells remaining: {len(pending)}'
    wdf = pd.DataFrame(written_wells, columns=['well_id', 'path'])
    merged = meta_csv.merge(wdf, on='well_id', how='inner')
    log(f'rxrx3-core merged wells: {len(merged):,} (written {len(wdf):,}, meta {len(meta_csv):,})')
    assert len(merged) >= 200_000, f'Unexpectedly low merged well count: {len(merged)}'
    merged.to_parquet(meta_path, index=False)
    log_ledger('cpu', 'rxrx3-rgb-composite', time.monotonic() - t0, wells=len(merged))

    for sf in shards:
        sf.unlink()
    log('deleted raw rxrx3-core parquet shards after verified RGB composite build')


def prep_rxrx3_core():
    prep_rxrx3_rgb()
    out = S0 / 'rxrx3'
    df = pd.read_parquet(out / 'meta.parquet')
    embed_paths_gpu(df['path'].tolist(), out, 'rxrx3', batch_size=128)


def run_pca_check():
    """S0.5 PCA Check:
    For held-out MONET, BL 250K, RxRx1, and RxRx3-core:
    - Share of unit vector squared length kept by frozen PCA-768 (||x @ comps||^2 and centered variance ret)
    - 15-NN overlap between native 1536-d and PCA-768 (on 2,000 queries against full dataset or 100K sample)
    - For RxRx3-core: 15-NN label purity (perturbation_type, well_type_label, gene/treatment) comparing
      DINOv2 1536-d, DINOv2 PCA-768, and shipped OpenPhenom embeddings!
    """
    out_json = S0 / 'pca_check.json'
    if out_json.exists():
        log('pca_check already done')
        return
    t0 = time.monotonic()
    mean, comps = load_pca_model()
    rng = np.random.default_rng(0)
    results = {}

    # 1. Held-out MONET (use random-dino-6m/val-dino.f16.npy: 200K held-out MONET rows!)
    monet_val = np.load('/data2/monet/random-dino-6m/val-dino.f16.npy', mmap_mode='r')
    idx_m = np.sort(rng.choice(len(monet_val), 100_000, replace=False))
    X1536_m = np.asarray(monet_val[idx_m], np.float32)
    X1536_m /= np.maximum(np.linalg.norm(X1536_m, axis=1, keepdims=True), 1e-12)
    X768_m, ret_m = apply_frozen_pca(X1536_m, mean, comps)
    centered_ret_m = np.sum(((X1536_m - mean) @ comps) ** 2, axis=1) / np.maximum(np.sum((X1536_m - mean) ** 2, axis=1), 1e-12)

    datasets = {
        'monet_val_100k': (X1536_m, X768_m, ret_m, centered_ret_m, None),
    }
    for name in ('bl250k', 'rxrx1', 'rxrx3'):
        d = S0 / name
        X1536 = np.asarray(np.load(d / 'dino1536.f16.npy', mmap_mode='r'), np.float32)
        X1536 /= np.maximum(np.linalg.norm(X1536, axis=1, keepdims=True), 1e-12)
        X768 = np.asarray(np.load(d / 'pca768.f16.npy', mmap_mode='r'), np.float32)
        X768 /= np.maximum(np.linalg.norm(X768, axis=1, keepdims=True), 1e-12)
        ret = np.load(d / 'pca_ret.f32.npy')
        # Sample 50K for centered ret if large
        s_idx = np.arange(len(X1536)) if len(X1536) <= 100_000 else np.sort(rng.choice(len(X1536), 100_000, replace=False))
        c_ret = np.sum(((X1536[s_idx] - mean) @ comps) ** 2, axis=1) / np.maximum(np.sum((X1536[s_idx] - mean) ** 2, axis=1), 1e-12)
        meta = pd.read_parquet(d / 'meta.parquet')
        datasets[name] = (X1536, X768, ret, c_ret, meta)

    g = lease('pca-check')
    try:
        for name, (X1536, X768, ret, c_ret, meta) in datasets.items():
            n = len(X1536)
            q_idx = np.sort(rng.choice(n, min(2000, n), replace=False))
            # Top-16 to exclude self
            I1536, _ = exact_topk_gpu(X1536[q_idx], len(q_idx), X1536, k=16, tag=f'pca1536-{name}')
            I768, _ = exact_topk_gpu(X768[q_idx], len(q_idx), X768, k=16, tag=f'pca768-{name}')
            # Drop self if present
            def drop_self(I, qi):
                out = np.empty((len(qi), 15), dtype=np.int32)
                for r in range(len(qi)):
                    row = I[r][I[r] != qi[r]]
                    out[r] = row[:15]
                return out
            N1536 = drop_self(I1536, q_idx)
            N768 = drop_self(I768, q_idx)
            ov = np.mean([len(set(a) & set(b)) / 15.0 for a, b in zip(N1536, N768)])
            rec = {
                'n': int(n),
                'unit_subspace_ret_mean': round(float(ret.mean()), 4),
                'unit_subspace_ret_p10_p50_p90': [round(float(x), 4) for x in np.percentile(ret, [10, 50, 90])],
                'centered_var_ret_mean': round(float(c_ret.mean()), 4),
                'nn15_overlap_1536_vs_pca768': round(float(ov), 4),
            }
            # Label purity checks
            if name == 'rxrx1' and meta is not None:
                for col in ('cell_type', 'sirna_id', 'well_type'):
                    vals = meta[col].to_numpy()
                    p1536 = float((vals[N1536] == vals[q_idx][:, None]).mean())
                    p768 = float((vals[N768] == vals[q_idx][:, None]).mean())
                    rec[f'purity15_{col}_1536'] = round(p1536, 4)
                    rec[f'purity15_{col}_pca768'] = round(p768, 4)
            elif name == 'rxrx3' and meta is not None:
                for col in ('perturbation_type', 'well_type_label', 'treatment', 'gene'):
                    vals = meta[col].fillna('__NA__').astype(str).to_numpy()
                    valid = vals[q_idx] != '__NA__'
                    if valid.any():
                        p1536 = float((vals[N1536[valid]] == vals[q_idx[valid]][:, None]).mean())
                        p768 = float((vals[N768[valid]] == vals[q_idx[valid]][:, None]).mean())
                        rec[f'purity15_{col}_1536'] = round(p1536, 4)
                        rec[f'purity15_{col}_pca768'] = round(p768, 4)
                # Compare with shipped OpenPhenom embeddings!
                op_path = S0 / 'raw' / 'rxrx3-core' / 'OpenPhenom_rxrx3_core_embeddings.parquet'
                if op_path.exists():
                    op_df = pd.read_parquet(op_path)
                    log('OpenPhenom cols:', op_df.columns[:10].tolist(), 'shape:', op_df.shape)
                    id_col = 'well_id' if 'well_id' in op_df.columns else op_df.columns[0]
                    feat_cols = [c for c in op_df.columns if c.startswith('feature_') or (c != id_col and np.issubdtype(op_df[c].dtype, np.number))]
                    op_sub = meta[['well_id']].merge(op_df[[id_col] + feat_cols], left_on='well_id', right_on=id_col, how='inner')
                    if len(op_sub) > 10000:
                        Xop = op_sub[feat_cols].to_numpy(dtype=np.float32, copy=True)
                        Xop /= np.maximum(np.linalg.norm(Xop, axis=1, keepdims=True), 1e-12)
                        # Align meta
                        m_op = meta.merge(op_sub[['well_id']], on='well_id', how='inner')
                        qi_op = np.sort(rng.choice(len(Xop), min(2000, len(Xop)), replace=False))
                        Iop, _ = exact_topk_gpu(Xop[qi_op], len(qi_op), Xop, k=16, tag='openphenom-rxrx3')
                        Nop = drop_self(Iop, qi_op)
                        rec['openphenom_n'] = int(len(Xop))
                        rec['openphenom_dim'] = int(Xop.shape[1])
                        for col in ('perturbation_type', 'well_type_label', 'treatment', 'gene'):
                            vals = m_op[col].fillna('__NA__').astype(str).to_numpy()
                            valid = vals[qi_op] != '__NA__'
                            if valid.any():
                                rec[f'purity15_{col}_openphenom'] = round(float((vals[Nop[valid]] == vals[qi_op[valid]][:, None]).mean()), 4)
            results[name] = rec
            log(f'pca_check {name}:', json.dumps(rec))
    finally:
        g.release()

    # Check trigger: PCA drops > 35% of microscopy length (ret < 0.65) OR 15-NN overlap < 0.60
    trig = False
    for k in ('rxrx1', 'rxrx3'):
        r = results[k]
        if r['unit_subspace_ret_mean'] < 0.65 or r['centered_var_ret_mean'] < 0.65 or r['nn15_overlap_1536_vs_pca768'] < 0.60:
            trig = True
    out = {
        'results': results,
        'trigger_native_1536d_comparison': trig,
        'rule': 'trigger if microscopy PCA retention < 0.65 (drops >35% length) or 15-NN overlap < 0.60',
        'wall_s': round(time.monotonic() - t0, 2),
    }
    out_json.write_text(json.dumps(out, indent=1))
    log_ledger('gpu', 's0_pca_check', time.monotonic() - t0, trigger_1536d=trig)
    log('PCA CHECK COMPLETE:', json.dumps(out, indent=1))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd in ('bl', 'all'):
        prep_bl250k()
    if cmd in ('rxrx1', 'all'):
        prep_rxrx1()
    if cmd == 'rxrx3_rgb':
        prep_rxrx3_rgb()
    if cmd in ('rxrx3', 'all'):
        prep_rxrx3_core()
    if cmd in ('pca', 'all'):
        run_pca_check()
