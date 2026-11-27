"""Queue Q3: F4's container measures (e-means and the tree) at full population.

OpenAlex: the 18.27M rows F4's scale step assigned (proj_8m + universality clean references + F3's free training
rows, minus protected and held-out rows); the plan's "24M" includes protected rows, which are never read.
MONET: the first 19,000,000 universality clean references (the 4M R1 prefix is their first 4M), read once through
the byte-verified frozen PCA into f/q3/monet-ref19m.f16.npy by `read_monet` (CPU).

  read_monet          CPU: frozen-PCA read of the 19M MONET rows (float16, unit)
  run <ds>            GPU: exact truth (top 15 and top 0.1% per dev query) over the population, streamed; first and
                      second home for every row at e-means 150/512/2048/8192 (F4's centroids) and the tree levels;
                      shares, sizes, Gini (and OpenAlex field/subfield purity on proj_8m rows with labels)
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import f4 as F4

ROOT = F4.ROOT; OUT = ROOT / 'f' / 'q3'; NM = 19000000


def openalex_rows():
    Bm = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/openalex-denseon'); U = Path('/data2/latent-basemap-research/universality-capacity-20261028/data/openalex')
    rows = np.unique(np.concatenate([np.load(Bm / 'roles-rowwise-v1/proj_8m.source_rows.i64.npy'), np.load(U / 'roles/reference_clean.rows.u32.npy').astype(np.int64),
                                     np.load(ROOT / 'f/f3/train-rows.u32.npy').astype(np.int64)]))
    prot = np.load(Bm / 'identity/protected_store_rows.v3.u32.npy').astype(np.int64)
    held = np.concatenate([np.load(Bm / 'roles-rowwise-v1/dev_queries.source_rows.i64.npy')] + [np.load(U / f'roles/{r}.rows.u32.npy').astype(np.int64) for r in
                           ('alignment_check', 'alignment_fit', 'calibration', 'confirmation_sealed', 'dev', 'fitted_A', 'fitted_B', 'fitted_C')])
    return rows[~np.isin(rows, prot) & ~np.isin(rows, held) & (rows >= 260000)]


def read_monet():
    from experiments.universality_capacity_20261028 import sources
    OUT.mkdir(parents=True, exist_ok=True); p = OUT / 'monet-ref19m.f16.npy'
    if (OUT / 'monet-read.json').exists():
        return
    src = sources.Source('monet'); role = src.role('reference_clean'); assert len(role) >= NM
    head = np.load('/data2/latent-basemap-research/next-20261105/shared/monet-reference/scratch/canonical.npy', mmap_mode='r')
    out = np.lib.format.open_memmap(p, mode='w+', dtype=np.float16, shape=(NM, 768)); t = time.monotonic()
    for a in range(0, NM, 500000):
        b = min(a + 500000, NM); out[a:b] = role[np.arange(a, b)].astype(np.float16)
        if a < 4000000:  # the 4M R1 prefix must reproduce the canonical reference vectors
            assert np.abs(np.asarray(out[a:a + 4096], np.float32) - np.asarray(head[a:a + 4096], np.float32)).max() < 2e-3
        if (a // 500000) % 4 == 0:
            print('read', b, round(time.monotonic() - t), 's', flush=True); out.flush()
    out.flush(); del out
    (OUT / 'monet-read.json').write_text(json.dumps(dict(rows=NM, role='reference_clean prefix', frozen_pca_verified_rows=int(src.verified_rows), seconds=time.monotonic() - t), indent=1))
    src.close()


def chunks(ds):
    if ds == 'openalex':
        rows = openalex_rows(); store = np.load('/data/openalex-denseon/20261012T073823Z/candidate-pool/embeddings.f16.npy', mmap_mode='r'); n = len(rows)
        return n, (lambda a, b: F4.unit(store[rows[a:b]])), rows
    x = np.load(OUT / 'monet-ref19m.f16.npy', mmap_mode='r')
    return NM, (lambda a, b: F4.unit(x[a:b])), None


def run(ds):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    d = OUT / ds; d.mkdir(parents=True, exist_ok=True); n, get, rows = chunks(ds); Q = F4.load(ds, 'Q')
    sets = {f'emeans{k}': np.load(F4.odir(ds) / f'emeans-k{k}-s0.npz')['centroids'] for k in F4.TARGETS}
    tz = np.load(F4.odir(ds) / 'tree.npz')
    ntop = int(round(n * 0.001)); g = F4.lease(f'q3-{ds}'); t0 = time.monotonic()
    labs = {k: np.empty((n, 2), np.int32) for k in list(sets) + [f'tree{k}' for k in F4.TARGETS]}
    try:
        Qt = torch.from_numpy(Q).cuda(); C = {k: torch.from_numpy(v).cuda() for k, v in sets.items()}
        # tree: nearest leaf -> ancestor (first home), 2nd nearest node at the level (second home)
        if ds == 'openalex':
            z = np.load(F4.D3TREE); leaves = torch.from_numpy(z['l3']).cuda()
        else:
            leaves = torch.from_numpy(np.load(ROOT / 'e/e3-k262144/live.npz')['vectors']).float().cuda()
        # leaf -> ancestor per level, recovered from F4's 4M assignment: every leaf's ancestor is fixed, so read it off
        R4 = F4.load(ds, 'R'); anc = {}
        leaf4 = torch.cat([(torch.from_numpy(R4[a:a + 4096]).cuda() @ leaves.T).argmax(1) for a in range(0, len(R4), 4096)]).cpu().numpy(); del R4  # 4096 x 262K = 4 GB
        for k in F4.TARGETS:
            m = np.full(len(leaves), -1, np.int64); m[leaf4] = tz[f'ref{k}'][:, 0]; anc[k] = m
        nodes = {k: torch.from_numpy(tz[f'nodes{k}']).cuda() for k in F4.TARGETS}
        topv = torch.full((len(Q), ntop), -9.0, device='cuda'); topi = torch.zeros((len(Q), ntop), dtype=torch.int64, device='cuda')
        unseen_leaf = 0
        for a in range(0, n, 1 << 20):
            b = min(a + (1 << 20), n); x = torch.from_numpy(get(a, b)).cuda()
            for q0 in range(0, len(Q), 512):  # running top 0.1% per query, merged in query batches (512 x 1M scores = 2 GB)
                s = Qt[q0:q0 + 512] @ x.T; v, i = torch.topk(torch.cat([topv[q0:q0 + 512], s], 1), ntop, dim=1); del s
                old_i = torch.gather(topi[q0:q0 + 512], 1, i.clamp(max=ntop - 1))
                topi[q0:q0 + 512] = torch.where(i < ntop, old_i, a + (i - ntop)); topv[q0:q0 + 512] = v
            for k, Ck in C.items():
                labs[k][a:b] = torch.cat([torch.topk(x[c:c + 65536] @ Ck.T, 2, dim=1).indices for c in range(0, len(x), 65536)]).int().cpu().numpy()
            lf = torch.cat([(x[c:c + 4096] @ leaves.T).argmax(1) for c in range(0, len(x), 4096)]).cpu().numpy()
            for k in F4.TARGETS:
                first = anc[k][lf]; miss = first < 0
                sq = torch.cat([torch.topk(x[c:c + 65536] @ nodes[k].T, 2, dim=1).indices for c in range(0, len(x), 65536)]).cpu().numpy()
                first = np.where(miss, sq[:, 0], first); unseen_leaf += int(miss.sum()) if k == 150 else 0
                labs[f'tree{k}'][a:b] = np.c_[first, np.where(sq[:, 0] == first, sq[:, 1], sq[:, 0])]
            if (a >> 20) % 4 == 0:
                print(ds, 'streamed', b, n, round(time.monotonic() - t0), 's', flush=True)
        T = topi.cpu().numpy(); gpu_s = time.monotonic() - t0
        qlab = {k: torch.topk(Qt @ Ck.T, 2, dim=1).indices.int().cpu().numpy() for k, Ck in C.items()}
        lq = (Qt @ leaves.T).argmax(1).cpu().numpy()
        for k in F4.TARGETS:
            sq = torch.topk(Qt @ nodes[k].T, 2, dim=1).indices.cpu().numpy(); f = anc[k][lq]; f = np.where(f < 0, sq[:, 0], f)
            qlab[f'tree{k}'] = np.c_[f, f]
    finally:
        g.release()
    res = []
    for k, L in labs.items():
        cq = qlab[k][:, 0]; row = dict(method=k, population=n, top01_n=ntop)
        for tag, homes in (('one_home', [L[:, 0]]), ('two_homes', [L[:, 0], L[:, 1]])):
            hit = np.zeros(T.shape, bool)
            for h in homes:
                hit |= h[T] == cq[:, None]
            row[tag] = dict(true15_share=float(hit[:, :15].mean()), top01_share=float(hit.mean()))
        sz = np.bincount(L[:, 0]); occ = sz[sz > 0]
        row.update(k_live=int(len(occ)), median=float(np.median(occ)), largest=int(occ.max()), gini=F4.gini(occ)); res.append(row); print(json.dumps(row), flush=True)
    (d / 'q3.json').write_text(json.dumps(dict(rows=res, gpu_seconds=gpu_s, rows_whose_leaf_had_no_4m_reference=unseen_leaf), indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
