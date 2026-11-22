"""Paired differences with 95% intervals (mean +/- 1.96 x standard error of the per-query differences), any env with numpy.

  paired.py search <space> <k> <ref tag.variant>     Lance recall@10 per query (search/<s>/k<k>/<tag>.<variant>.npz)
  paired.py part <space> <k> <ref tag>               partition recall per query (cents/.../part-recall.npz, as returned)
  paired.py maps <space> <ref tag>                   I1 map scores per query, averaged over the UMAP seeds; and N1x
"""
import json, sys
from pathlib import Path

import numpy as np

OUT = Path('/data2/latent-basemap-research/centroid-trainers-20261121')


def ci(a, b):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64); return float(d.mean()), float(1.96 * d.std(ddof=1) / np.sqrt(len(d)))


def search(s, k, ref):
    d = OUT / 'search' / s / f'k{k}'; R = np.load(d / f'{ref}.npz'); out = {}
    for p in sorted(d.glob('*.npz')):
        if p.stem == ref or p.stem.endswith('codebook'):
            continue
        Z = np.load(p); out[p.stem] = {key: ci(Z[key], R[key]) for key in ('k10_refine20_np16', 'k10_refine20_np64', 'k10_norefine_np16', 'k10_norefine_np64') if key in Z}
    print(json.dumps(out, indent=1)); (d / f'paired-vs-{ref}.json').write_text(json.dumps(out, indent=1))


def part(s, k, ref):
    d = OUT / 'cents' / s / f'k{k}'; R = np.load(d / f'{ref}.s0' / 'part-recall.npz'); np_ = list(R['nprobes']); out = {}
    for p in sorted(d.glob('*.s0/part-recall.npz')):
        tag = p.parent.name[:-3]
        if tag == ref:
            continue
        Z = np.load(p); out[tag] = {f'np{n}': ci(Z['asis'][:, np_.index(n)], R['asis'][:, np_.index(n)]) for n in (16, 64)}
    print(json.dumps(out, indent=1)); (OUT / 'search' / s / f'part-paired-k{k}-vs-{ref}.json').write_text(json.dumps(out, indent=1))


def maps(s, ref):
    def per(tag):
        zs = [np.load(p) for p in sorted((OUT / 'maps' / s).glob(f'{tag}.u*/score.npz'))]
        return np.mean([z['wide'] for z in zs], 0) if zs else None
    R = per(ref); out = {}
    for d in sorted({p.parent.name.rsplit('.u', 1)[0] for p in (OUT / 'maps' / s).glob('*.u*/score.npz')}):
        if d == ref:
            continue
        W = per(d); out[d] = {str(kk): ci(100 * W[:, i], 100 * R[:, i]) for i, kk in enumerate((15, 100, 400, 2000, 10000))}
    m = OUT / 'lm-mirror' / 'maps' / s
    if (m / 'ct-lhr.umap.N1x.s0' / 'score.npz').exists() and (m / 'ct-ogpu.umap.N1x.s0' / 'score.npz').exists():
        A = np.load(m / 'ct-ogpu.umap.N1x.s0' / 'score.npz')['wide']; B = np.load(m / 'ct-lhr.umap.N1x.s0' / 'score.npz')['wide']
        out['N1x ogpu - lhr'] = {str(kk): ci(100 * A[:, i], 100 * B[:, i]) for i, kk in enumerate((15, 100, 400, 2000, 10000))}
    print(json.dumps(out, indent=1)); (OUT / 'maps' / s / f'paired-vs-{ref}.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
