"""Round 3 — C6 Holdout Dataset Preparation (`r3_c6_prepare_holdouts.py`).

Three public image holdout datasets unlike web photos and unlike Round 1's tiers,
each >= 50,000 images with labels, <= 25 GiB each, <= 60 GiB total:
  1. nct_crc  — NCT-CRC-HE-100K (DykeF/NCTCRCHE100K, 100,000 H&E histopathology patches, 9 classes,
                10.37 GB tar.gz, CC BY 4.0)
  2. gz2      — Galaxy Zoo 2 (mwalmsley/gz2, 172,377 SDSS galaxy images, morphology classes,
                2.27 GB across 5 parquets, CC BY-NC-SA 4.0 — NON-COMMERCIAL: stays strictly on gsv/LAN!)
  3. nih_cxr  — NIH ChestX-ray14 (BahaaEldin0/NIH-Chest-Xray-14, first 45/73 train shards -> ~55,290
                chest X-rays, 15 pathology labels + View Position, ~22.2 GB / 20.7 GiB, Public Domain)

Stages:
  --stage download : Download raw archives/shards, extract deterministic 256px RGB WebP thumbnails
                     + meta.parquet, verify image counts & readable samples, and delete raw files
                     immediately to keep disk usage well under ceiling. (ZERO GPU!)
  --stage embed    : Embed verified WebP thumbnails with facebook/dinov2-giant (via common.lease()),
                     project through MONET's frozen 768-d PCA, and run PCA-retention + 15-NN label
                     purity checks (recording whether DINOv2 separates each holdout's labels).

NOTE: This script ONLY prepares thumbnails, metadata, and frozen DINOv2+PCA embeddings.
      It NEVER runs or tunes the surgery recipe on the holdouts (holdouts are touched ONCE in
      r3_c6_holdouts_and_sequence.py after frozen-settings-r3.json is frozen from C1-C4).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.local_surgery_20261123.common import (
    OUT,
    check_disk,
    exact_topk_gpu,
    lease,
    load_pca_model,
    log,
    log_ledger,
)
from experiments.local_surgery_20261123.s0_embed import embed_paths_gpu

R3_HOLD = OUT / 'r3' / 'holdouts'
RAW_DIR = R3_HOLD / 'raw'

NIH_LABELS = [
    'No Finding', 'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation',
    'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia',
]


def _download_file(url: str, dst: Path, tag: str) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + '.part')
    if dst.exists() and dst.stat().st_size > 1024:
        return dst.stat().st_size
    t0 = time.monotonic()
    req = urllib.request.Request(url, headers={'User-Agent': 'local-surgery-r3/1.0'})
    total = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, 'wb') as f:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    os.replace(tmp, dst)
    el = time.monotonic() - t0
    log(f'downloaded {tag}: {total / 1e6:.1f} MB in {el:.1f}s ({total / 1e6 / max(el, 0.1):.1f} MB/s)')
    return total


def _save_webp_bytes(raw_bytes: bytes, dst: Path, max_side: int = 256) -> bool:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        if im.mode != 'RGB':
            im = im.convert('RGB')
        w, h = im.size
        if max(w, h) > max_side:
            im.thumbnail((max_side, max_side), Image.BICUBIC)
        im.save(dst, format='WEBP', quality=85)
    return True


def prep_download_nct_crc() -> dict:
    """Download NCT-CRC-HE-100K.tar.gz (10.37 GB, CC BY 4.0), convert 100,000 TIFs to WebP, delete tar."""
    out = R3_HOLD / 'nct_crc'
    meta_p = out / 'meta.parquet'
    info_p = out / 'download_info.json'
    if meta_p.exists() and info_p.exists():
        log('nct_crc download/extract already done')
        return json.loads(info_p.read_text())

    check_disk(forecast_gib=15.0, tag='r3_c6_dl_nct')
    t0 = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / 'img256'
    img_dir.mkdir(exist_ok=True)

    url = 'https://huggingface.co/datasets/DykeF/NCTCRCHE100K/resolve/main/NCT-CRC-HE-100K.tar.gz'
    tar_p = RAW_DIR / 'NCT-CRC-HE-100K.tar.gz'
    raw_bytes = _download_file(url, tar_p, 'nct_crc_tar')

    rows = []
    def _conv(item):
        cls_name, stem, data = item
        sub = img_dir / cls_name
        dst = sub / f'{stem}.webp'
        _save_webp_bytes(data, dst, max_side=256)
        return (cls_name, stem, str(dst))

    batch_items = []
    with ThreadPoolExecutor(max_workers=12) as ex, tarfile.open(tar_p, 'r:gz') as tf:
        for member in tf:
            if not member.isfile():
                continue
            name = member.name
            if not name.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg')):
                continue
            parts = Path(name).parts
            cls_name = parts[-2] if len(parts) >= 2 else 'UNK'
            stem = Path(name).stem
            (img_dir / cls_name).mkdir(exist_ok=True)
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            batch_items.append((cls_name, stem, fobj.read()))
            if len(batch_items) >= 2000:
                rows.extend(list(ex.map(_conv, batch_items)))
                batch_items.clear()
                if len(rows) % 20000 == 0:
                    log(f'nct_crc extracted {len(rows):,} images ({time.monotonic() - t0:.0f}s)')
        if batch_items:
            rows.extend(list(ex.map(_conv, batch_items)))
            batch_items.clear()

    df = pd.DataFrame(rows, columns=['label', 'image_id', 'path']).sort_values(['label', 'image_id']).reset_index(drop=True)
    assert len(df) >= 99_000, f'Unexpected nct_crc count: {len(df)}'
    assert all(os.path.exists(p) for p in df['path'].iloc[:50].tolist() + df['path'].iloc[-50:].tolist())
    df.to_parquet(meta_p, index=False)

    # Delete raw tar immediately after verifying extracted WebPs
    tar_p.unlink(missing_ok=True)
    info = {
        'dataset': 'nct_crc',
        'source': 'DykeF/NCTCRCHE100K (NCT-CRC-HE-100K.tar.gz)',
        'licence': 'CC BY 4.0',
        'commercial_ok': True,
        'raw_download_bytes': int(raw_bytes),
        'n_images': int(len(df)),
        'label_counts': {str(k): int(v) for k, v in df['label'].value_counts().items()},
        'wall_s': round(time.monotonic() - t0, 1),
    }
    info_p.write_text(json.dumps(info, indent=1))
    log_ledger('cpu', 'r3-c6-dl-nct_crc', info['wall_s'], n=len(df))
    log('nct_crc download/extract DONE:', json.dumps({k: v for k, v in info.items() if k != 'label_counts'}))
    return info


def prep_download_gz2() -> dict:
    """Download Galaxy Zoo 2 (5 train parquets, 2.27 GB, CC BY-NC-SA 4.0), extract 172,377 WebPs, delete parquets."""
    out = R3_HOLD / 'gz2'
    meta_p = out / 'meta.parquet'
    info_p = out / 'download_info.json'
    if meta_p.exists() and info_p.exists():
        log('gz2 download/extract already done')
        return json.loads(info_p.read_text())

    check_disk(forecast_gib=6.0, tag='r3_c6_dl_gz2')
    t0 = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / 'img256'
    img_dir.mkdir(exist_ok=True)
    for b in range(100):
        (img_dir / f'{b:02d}').mkdir(exist_ok=True)

    n_shards = 5
    raw_bytes_tot = 0
    all_rows = []
    idx_global = 0

    def _conv(item):
        gid, id_str, lbl, sm_f, ft_f, ar_f, eo_f, raw_b = item
        dst = img_dir / f'{gid % 100:02d}' / f'{id_str}.webp'
        _save_webp_bytes(raw_b, dst, max_side=256)
        return (id_str, lbl, float(sm_f), float(ft_f), float(ar_f), float(eo_f), str(dst))

    with ThreadPoolExecutor(max_workers=12) as ex:
        for si in range(n_shards):
            fname = f'all/train-{si:05d}-of-{n_shards:05d}.parquet'
            url = f'https://huggingface.co/datasets/mwalmsley/gz2/resolve/main/{fname}'
            pq_p = RAW_DIR / 'gz2' / f'train-{si:05d}.parquet'
            raw_bytes_tot += _download_file(url, pq_p, f'gz2_s{si}')

            pf = pq.ParquetFile(pq_p)
            cols = [
                'image',
                'smooth-or-featured-gz2_smooth',
                'smooth-or-featured-gz2_featured-or-disk',
                'smooth-or-featured-gz2_artifact',
                'disk-edge-on-gz2_yes',
                'disk-edge-on-gz2_no',
                'has-spiral-arms-gz2_yes',
                'has-spiral-arms-gz2_no',
                'bar-gz2_yes',
                'bar-gz2_no',
                'how-rounded-gz2_round',
                'how-rounded-gz2_in-between',
                'how-rounded-gz2_cigar',
            ]
            avail = set(pf.schema_arrow.names)
            read_cols = [c for c in cols if c in avail]
            for batch in pf.iter_batches(batch_size=2000, columns=read_cols):
                imgs = batch['image'].to_pylist()
                n_b = len(imgs)
                def _col(cn):
                    return batch[cn].to_pylist() if cn in avail else [0] * n_b
                v_sm = _col('smooth-or-featured-gz2_smooth')
                v_ft = _col('smooth-or-featured-gz2_featured-or-disk')
                v_ar = _col('smooth-or-featured-gz2_artifact')
                v_ey = _col('disk-edge-on-gz2_yes')
                v_en = _col('disk-edge-on-gz2_no')
                v_sy = _col('has-spiral-arms-gz2_yes')
                v_sn = _col('has-spiral-arms-gz2_no')
                v_by = _col('bar-gz2_yes')
                v_bn = _col('bar-gz2_no')
                v_rr = _col('how-rounded-gz2_round')
                v_ri = _col('how-rounded-gz2_in-between')
                v_rc = _col('how-rounded-gz2_cigar')
                items = []
                for im_s, sm, ft, ar, ey, en, sy, sn, by, bn, rr, ri, rc in zip(
                    imgs, v_sm, v_ft, v_ar, v_ey, v_en, v_sy, v_sn, v_by, v_bn, v_rr, v_ri, v_rc
                ):
                    tot = max(float(sm + ft + ar), 1.0)
                    sf_v, ff_v, af_v = float(sm) / tot, float(ft) / tot, float(ar) / tot
                    ef_v = float(ey) / max(float(ey + en), 1.0)
                    if af_v >= max(sf_v, ff_v):
                        lbl = 'artifact_or_star'
                    elif sf_v >= ff_v:
                        lbl = 'smooth_round' if rr >= (ri + rc) else 'smooth_elliptical'
                    elif ey > en:
                        lbl = 'disk_edge_on'
                    elif sy >= sn:
                        lbl = 'spiral_barred' if by > bn else 'spiral_unbarred'
                    else:
                        lbl = 'disk_featured_no_spiral'
                    id_s = f'gz2_{idx_global:06d}'
                    raw_b = im_s['bytes'] if isinstance(im_s, dict) else im_s
                    items.append((idx_global, id_s, lbl, sf_v, ff_v, af_v, ef_v, raw_b))
                    idx_global += 1
                all_rows.extend(list(ex.map(_conv, items)))
            pq_p.unlink(missing_ok=True)
            log(f'gz2 shard {si + 1}/{n_shards} extracted & raw deleted: total={len(all_rows):,} ({time.monotonic() - t0:.0f}s)')

    df = pd.DataFrame(all_rows, columns=[
        'image_id', 'label', 'smooth_frac', 'featured_frac', 'artifact_frac', 'edge_on_frac', 'path'
    ])
    assert len(df) >= 150_000, f'Unexpected gz2 count: {len(df)}'
    assert all(os.path.exists(p) for p in df['path'].iloc[:50].tolist() + df['path'].iloc[-50:].tolist())
    df.to_parquet(meta_p, index=False)

    info = {
        'dataset': 'gz2',
        'source': 'mwalmsley/gz2 (all/train-00000..00004-of-00005.parquet)',
        'licence': 'CC BY-NC-SA 4.0 (NON-COMMERCIAL: stays strictly local/LAN, never sent to external APIs)',
        'commercial_ok': False,
        'raw_download_bytes': int(raw_bytes_tot),
        'n_images': int(len(df)),
        'label_counts': {str(k): int(v) for k, v in df['label'].value_counts().items()},
        'wall_s': round(time.monotonic() - t0, 1),
    }
    info_p.write_text(json.dumps(info, indent=1))
    log_ledger('cpu', 'r3-c6-dl-gz2', info['wall_s'], n=len(df))
    log('gz2 download/extract DONE:', json.dumps(info))
    return info


def prep_download_nih_cxr(n_shards: int = 45) -> dict:
    """Stream first 45/73 train shards of NIH ChestX-ray14 (~22.2 GB / 20.7 GiB <= 25 GiB, Public Domain),
    extract ~55,290 256px WebP thumbnails, deleting each raw parquet shard immediately after extraction!"""
    out = R3_HOLD / 'nih_cxr'
    meta_p = out / 'meta.parquet'
    info_p = out / 'download_info.json'
    if meta_p.exists() and info_p.exists():
        log('nih_cxr download/extract already done')
        return json.loads(info_p.read_text())

    check_disk(forecast_gib=5.0, tag='r3_c6_dl_nih')
    t0 = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / 'img256'
    img_dir.mkdir(exist_ok=True)
    for b in range(100):
        (img_dir / f'{b:02d}').mkdir(exist_ok=True)

    raw_bytes_tot = 0
    all_rows = []
    idx_global = 0

    def _decode_label(lv) -> tuple[str, str]:
        if isinstance(lv, (list, tuple, np.ndarray)):
            if len(lv) == 0:
                return 'No Finding', 'No Finding'
            names = []
            for x in lv:
                if isinstance(x, (int, np.integer)) and 0 <= int(x) < len(NIH_LABELS):
                    names.append(NIH_LABELS[int(x)])
                else:
                    names.append(str(x))
            # Pick first pathology if multi-label, else No Finding
            prim = next((n for n in names if n != 'No Finding'), names[0])
            return prim, '|'.join(names)
        if isinstance(lv, (int, np.integer)) and 0 <= int(lv) < len(NIH_LABELS):
            nm = NIH_LABELS[int(lv)]
            return nm, nm
        s = str(lv)
        parts = [p.strip() for p in s.split('|') if p.strip()]
        prim = next((p for p in parts if p != 'No Finding'), parts[0] if parts else 'No Finding')
        return prim, s

    def _conv(item):
        gid, prim, all_l, vp, gender, age, pid, raw_b = item
        img_id = f'nih_{gid:06d}'
        dst = img_dir / f'{gid % 100:02d}' / f'{img_id}.webp'
        _save_webp_bytes(raw_b, dst, max_side=256)
        return (img_id, prim, all_l, vp, gender, age, pid, str(dst))

    with ThreadPoolExecutor(max_workers=12) as ex:
        for si in range(n_shards):
            fname = f'data/train-{si:05d}-of-00073.parquet'
            url = f'https://huggingface.co/datasets/BahaaEldin0/NIH-Chest-Xray-14/resolve/main/{fname}'
            pq_p = RAW_DIR / 'nih_cxr' / f'train-{si:05d}.parquet'
            raw_bytes_tot += _download_file(url, pq_p, f'nih_s{si:02d}')

            pf = pq.ParquetFile(pq_p)
            avail = set(pf.schema_arrow.names)
            for batch in pf.iter_batches(batch_size=1000):
                imgs = batch['image'].to_pylist()
                labs = batch['label'].to_pylist() if 'label' in avail else ['No Finding'] * len(imgs)
                vps = batch['View Position'].to_pylist() if 'View Position' in avail else ['UNK'] * len(imgs)
                gens = batch['Patient Gender'].to_pylist() if 'Patient Gender' in avail else ['U'] * len(imgs)
                ages = batch['Patient Age'].to_pylist() if 'Patient Age' in avail else [0] * len(imgs)
                pids = batch['Patient ID'].to_pylist() if 'Patient ID' in avail else [0] * len(imgs)
                items = []
                for im_s, lv, vp, gn, ag, pid in zip(imgs, labs, vps, gens, ages, pids):
                    prim, all_l = _decode_label(lv)
                    raw_b = im_s['bytes'] if isinstance(im_s, dict) else im_s
                    items.append((idx_global, prim, all_l, str(vp), str(gn), str(ag), str(pid), raw_b))
                    idx_global += 1
                all_rows.extend(list(ex.map(_conv, items)))
            pq_p.unlink(missing_ok=True)
            if (si + 1) % 5 == 0 or si == n_shards - 1:
                log(f'nih_cxr shard {si + 1}/{n_shards} extracted & raw deleted: total={len(all_rows):,}, raw_dl={raw_bytes_tot/1e9:.2f} GB ({time.monotonic() - t0:.0f}s)')

    df = pd.DataFrame(all_rows, columns=[
        'image_id', 'label', 'all_labels', 'view_position', 'patient_gender', 'patient_age', 'patient_id', 'path'
    ])
    assert len(df) >= 50_000, f'NIH CXR below 50K minimum: {len(df)}'
    assert all(os.path.exists(p) for p in df['path'].iloc[:50].tolist() + df['path'].iloc[-50:].tolist())
    df.to_parquet(meta_p, index=False)

    info = {
        'dataset': 'nih_cxr',
        'source': f'BahaaEldin0/NIH-Chest-Xray-14 (first {n_shards}/73 train shards)',
        'licence': 'NIH Clinical Center Public Domain',
        'commercial_ok': True,
        'raw_download_bytes': int(raw_bytes_tot),
        'n_images': int(len(df)),
        'label_counts': {str(k): int(v) for k, v in df['label'].value_counts().items()},
        'view_counts': {str(k): int(v) for k, v in df['view_position'].value_counts().items()},
        'wall_s': round(time.monotonic() - t0, 1),
    }
    info_p.write_text(json.dumps(info, indent=1))
    log_ledger('cpu', 'r3-c6-dl-nih_cxr', info['wall_s'], n=len(df))
    log('nih_cxr download/extract DONE:', json.dumps({k: v for k, v in info.items() if k not in ('label_counts',)}))
    return info


def run_embed_and_pca_check(datasets: list[str]) -> dict:
    """Embed holdouts with facebook/dinov2-giant + frozen MONET PCA-768 and check PCA retention + label purity."""
    check_disk(forecast_gib=3.0, tag='r3_c6_embed')
    mean, comps = load_pca_model()
    rng = np.random.default_rng(0)
    results = {}

    for name in datasets:
        d = R3_HOLD / name
        meta = pd.read_parquet(d / 'meta.parquet')
        embed_paths_gpu(meta['path'].tolist(), d, f'r3-hold-{name}', batch_size=128)

        # PCA retention + 15-NN overlap (1536 vs PCA-768) + DINOv2 label purity check
        X1536 = np.asarray(np.load(d / 'dino1536.f16.npy', mmap_mode='r'), np.float32)
        X1536 /= np.maximum(np.linalg.norm(X1536, axis=1, keepdims=True), 1e-12)
        X768 = np.asarray(np.load(d / 'pca768.f16.npy', mmap_mode='r'), np.float32)
        X768 /= np.maximum(np.linalg.norm(X768, axis=1, keepdims=True), 1e-12)
        ret = np.load(d / 'pca_ret.f32.npy')
        n = len(X1536)
        s_idx = np.arange(n) if n <= 100_000 else np.sort(rng.choice(n, 100_000, replace=False))
        c_ret = np.sum(((X1536[s_idx] - mean) @ comps) ** 2, axis=1) / np.maximum(np.sum((X1536[s_idx] - mean) ** 2, axis=1), 1e-12)
        q_idx = np.sort(rng.choice(n, min(2000, n), replace=False))

        g = lease(f'r3-hold-pca-{name}')
        try:
            I1536, _ = exact_topk_gpu(X1536[q_idx], len(q_idx), X1536, k=16, tag=f'r3-hold-1536-{name}')
            I768, _ = exact_topk_gpu(X768[q_idx], len(q_idx), X768, k=16, tag=f'r3-hold-768-{name}')
        finally:
            g.release()

        def drop_self(I, qi):
            out_a = np.empty((len(qi), 15), dtype=np.int32)
            for r in range(len(qi)):
                row = I[r][I[r] != qi[r]]
                out_a[r] = row[:15]
            return out_a

        N1536 = drop_self(I1536, q_idx)
        N768 = drop_self(I768, q_idx)
        ov = float(np.mean([len(set(a) & set(b)) / 15.0 for a, b in zip(N1536, N768)]))
        vals = meta['label'].astype(str).to_numpy()
        p1536 = float((vals[N1536] == vals[q_idx][:, None]).mean())
        p768 = float((vals[N768] == vals[q_idx][:, None]).mean())
        # Majority-class baseline for context
        vc = meta['label'].value_counts(normalize=True)
        chance_purity = float((vc ** 2).sum())

        rec = {
            'dataset': name,
            'n': int(n),
            'n_classes': int(meta['label'].nunique()),
            'chance_purity': round(chance_purity, 4),
            'unit_subspace_ret_mean': round(float(ret.mean()), 4),
            'centered_var_ret_mean': round(float(c_ret.mean()), 4),
            'nn15_overlap_1536_vs_pca768': round(ov, 4),
            'purity15_label_1536': round(p1536, 4),
            'purity15_label_pca768': round(p768, 4),
            'embed_info': json.loads((d / 'embed.json').read_text()),
            'download_info': json.loads((d / 'download_info.json').read_text()),
        }
        if name == 'nih_cxr' and 'view_position' in meta.columns:
            vp = meta['view_position'].astype(str).to_numpy()
            rec['purity15_view_position_1536'] = round(float((vp[N1536] == vp[q_idx][:, None]).mean()), 4)
            rec['purity15_view_position_pca768'] = round(float((vp[N768] == vp[q_idx][:, None]).mean()), 4)
        results[name] = rec
        log(f'holdout pca_check {name}:', json.dumps({k: v for k, v in rec.items() if k not in ('embed_info', 'download_info')}))

        # Remove 1536-d raw embeddings after PCA-768 and PCA check are verified to stay well within disk cap!
        # Wait: 327K * 1536 * 2 bytes is only ~1.0 GiB total! Keeping dino1536.f16.npy is super cheap (~1 GiB).

    (R3_HOLD / 'holdouts_prep_summary.json').write_text(json.dumps(results, indent=1))
    # Clean raw dir if empty
    if RAW_DIR.exists():
        shutil.rmtree(RAW_DIR, ignore_errors=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=('download', 'embed', 'all'))
    ap.add_argument('--datasets', nargs='+', default=['nct_crc', 'gz2', 'nih_cxr'])
    args = ap.parse_args()

    R3_HOLD.mkdir(parents=True, exist_ok=True)
    if args.stage in ('download', 'all'):
        dl_res = {}
        if 'nct_crc' in args.datasets:
            dl_res['nct_crc'] = prep_download_nct_crc()
        if 'gz2' in args.datasets:
            dl_res['gz2'] = prep_download_gz2()
        if 'nih_cxr' in args.datasets:
            dl_res['nih_cxr'] = prep_download_nih_cxr(n_shards=45)
        tot_gb = sum(v['raw_download_bytes'] for v in dl_res.values()) / 1e9
        log(f'ALL HOLDOUT DOWNLOADS COMPLETE: {tot_gb:.2f} GB total raw downloaded & cleaned')

    if args.stage in ('embed', 'all'):
        run_embed_and_pca_check(args.datasets)
        log('ALL HOLDOUT EMBEDDINGS & PCA CHECKS COMPLETE')


if __name__ == '__main__':
    main()
