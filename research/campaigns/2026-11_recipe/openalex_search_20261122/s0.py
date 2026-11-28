"""S0: inputs, disk forecast, and the rebuilt chain row positions (October env).

  disk      free space and the forecast of every output (writes s0/disk.json)
  rebuild   the OpenAlex chain c20-18-15's row positions from the kept Q25 artifacts (chain world = the 2^20 centroid
            positions, each row's saved 15 nearest 2^20 centroids, micro_source10 radius 0.45 through q19.place), then
            the d50 score and the wider score, checked against Q25's kept per-query chain scores
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
OUT = Path('/data2/latent-basemap-research/openalex-search-20261122'); S0 = OUT / 's0'; S0.mkdir(parents=True, exist_ok=True)
QC = Path('/data2/latent-basemap-research/ruler-20261109/q25/openalex-chain')
Q19 = Path('/data2/latent-basemap-research/ruler-20261109/i/q19')
N = 18273675


def disk():
    import shutil
    GB = 1024 ** 3; f = {p: shutil.disk_usage(p).free / GB for p in ('/data2', '/data')}
    fc = {  # GiB, forecast before building
        'S0 row positions (n x 3 float32)': N * 12 / GB,
        'S1 Lance table: vectors float16': N * 1536 / GB, 'S1 Lance table: metadata columns (titles, labels, doi, xyz, centroid)': 2.2,
        'S1 IVF_PQ default (LanceDB default PQ, about 48 B/row + ids)': N * 56 / GB, 'S1 IVF_PQ with our 2^15 partitions': N * 56 / GB,
        'S1 scalar + full-text indexes': 1.5, 'S4 own search: PQ32 codes + ids by centroid': N * 36 / GB,
        'S4 own search: rerank vectors int8 by centroid (fp16 would be 26 GiB, over the ceiling)': N * 768 / GB,
        'S5 sample, 2D map, prototype': 1.0, 'S5b clusters': 0.3, 'environment (CPU torch, Lance)': 1.8}
    rec = dict(free_gib=f, forecast_gib=fc, forecast_total_gib=sum(fc.values()), ceiling_gib=45, floor_data2_gib=150)
    (S0 / 'disk.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))


def _cap_workers(n=12):
    import scipy.spatial as ss
    if getattr(ss.cKDTree, '_cap', False):
        return
    class K(ss.cKDTree):
        _cap = True
        def query(self, *a, workers=1, **k):
            return super().query(*a, workers=min(int(workers), n), **k)
    ss.cKDTree = K


def rebuild():
    from experiments.ruler_20261109 import q19
    _cap_workers(); d = S0 / 'chain'; d.mkdir(exist_ok=True)
    for f in ('world-k20.npy', 'query-d50.npy', 'query-exact.npy', 'queries.json'):
        if not (d / f).exists():
            os.symlink(QC / f, d / f)
    for f in ('rows.i64.npy', 'top15-k20.i32.npy', 'context.npz', 'labels.npz', 'pq32.faiss', 'truth-stream.npz', 'search.json'):
        if not (d / f).exists():
            os.symlink(Q19 / f, d / f)
    q19.OUT = d; q19.KS = (15, 100, 400, 2000, 10000); t = time.monotonic(); q19.place(); tp = time.monotonic() - t
    q19.score('d50'); q19.wide('d50'); ts = time.monotonic() - t - tp
    a = np.load(d / 'wide-d50.npz'); b = np.load(QC / 'wide-d50.npz'); za = np.load(d / 'per-query' / 'd50' / 'full.npz'); zb = np.load(QC / 'per-query' / 'd50' / 'full.npz')
    wide = {k: (100 * float(a[f'top01_k{k}'].mean()), 100 * float(b[f'top01_k{k}'].mean())) for k in q19.KS}
    diff = {k: float(np.abs(a[k] - b[k]).max()) for k in a.files if k != 'outside'}
    dq = {k: float(np.nanmax(np.abs(za[k].astype(np.float64) - zb[k]))) for k in za.files if k != 'top15'}
    top15_same = float((za['top15'] == zb['top15']).mean())
    ok = all(abs(x - y) <= 0.1 for x, y in wide.values())
    rec = dict(wide_rebuilt_vs_q25=wide, max_abs_per_query_wide=diff, max_abs_per_query_scores=dq, top15_identical=top15_same, within_0p1=ok,
               place_seconds=tp, score_seconds=ts, place=json.loads((d / 'place.json').read_text()))
    (S0 / 'rebuild.json').write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1)); assert ok, 'rebuilt chain does not reproduce Q25 within 0.1'


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
