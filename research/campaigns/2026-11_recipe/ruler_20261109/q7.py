"""Queue Q7: evenness on the ruler, and F4's interior test again.

F4's 20 e-means containers at the 150 level per dataset. Interiors: fresh 3D UMAP of the members (cuML, cosine,
15 neighbors) with seeds 42/43/44 at min_dist 0.1 and 0.5; members' net3 positions (exact lookup); members'
UC_W2048_D3 positions. Scored two ways, among members only:
  queries   F4's rule: the dev queries that fall in the container (B15, top 0.1%, OpenAlex topic retention)
  members   hunt-lab's rule: 1,000 sampled members per container as queries, truth = exact cosine among the other
            members, score = share of the true 15 among the 15 nearest in 3D (self excluded)
Evenness (hunt-lab leaf rule): the smallest uniform grid over the container's bounding box whose mean occupied leaf
holds at most 74 members; share of members in leaves of more than 300, and the largest leaf.

  umap <ds>     cuML env, GPU: the six UMAP interiors per container (queries transformed)
  score <ds>    pinned env: every interior, both scores, evenness; paired intervals against fresh UMAP seed 42 md 0.1
"""
import json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
from experiments.ruler_20261109 import f4 as F4

OUT = F4.ROOT / 'f' / 'q7'; SEEDS = (42, 43, 44); MDS = (0.1, 0.5); NMEM = 1000


def leaves(Y, cap=74, gmax=256):
    """Hunt-lab leaf rule on coordinates Y: smallest grid G whose mean occupied leaf <= cap. Returns (G, counts per point's leaf)."""
    lo, hi = Y.min(0), Y.max(0); span = np.maximum(hi - lo, 1e-9)
    for G in range(1, gmax + 1):
        c = np.minimum(((Y - lo) / span * G).astype(np.int64), G - 1); key = (c[:, 0] * G + c[:, 1]) * G + c[:, 2]
        u, inv, n = np.unique(key, return_inverse=True, return_counts=True)
        if len(Y) / len(u) <= cap:
            return G, n[inv], n
    return gmax, n[inv], n


def umap(ds):
    from cuml.manifold import UMAP
    OUT.mkdir(parents=True, exist_ok=True); d = OUT / ds; d.mkdir(exist_ok=True)
    pick, lab, qlab, n = F4.picked(ds); R = F4.load(ds, 'R'); Q = F4.load(ds, 'Q'); g = F4.lease(f'q7-umap-{ds}'); rec = []
    try:
        for c in pick:
            m = np.flatnonzero(lab == c); qi = np.flatnonzero(qlab == c)
            for s in SEEDS:
                for md in MDS:
                    p = d / f'umap-c{c}-s{s}-md{md}.npz'
                    if p.exists():
                        continue
                    t = time.monotonic(); u = UMAP(n_components=3, n_neighbors=15, min_dist=md, metric='cosine', random_state=s, init='spectral')
                    Y = u.fit_transform(R[m]); Yq = u.transform(Q[qi]) if len(qi) else np.zeros((0, 3), np.float32)
                    np.savez(p, members=m, queries=qi, ref=np.asarray(Y, np.float32), query=np.asarray(Yq, np.float32)); rec.append(dict(c=int(c), s=s, md=md, seconds=time.monotonic() - t))
    finally:
        g.release()
    (d / 'umap.json').write_text(json.dumps(rec, indent=1)); print('umap', ds, len(rec), round(sum(r['seconds'] for r in rec)), 's', flush=True)


def score(ds):
    from collections import Counter
    from scipy.spatial import cKDTree
    d = OUT / ds; pick, lab, qlab, n = F4.picked(ds); R = F4.load(ds, 'R'); Q = F4.load(ds, 'Q')
    if ds == 'openalex':
        net3 = F4.ROOT / 'e/e2-net3-c'; uc = F4.ROOT / 'l0/coords/UC_W2048_D3'; z = np.load(F4.ROOT / 'l0/labels.npz'); rt, qt = z['r_topic'][:F4.N], z['q_topic']
    else:
        net3 = F4.ROOT / 'e/e3-net3-k262144-exact'; uc = Path('/data2/latent-basemap-research/coarse-20261109/coordinates/monet/UC_W2048_D3'); rt = qt = None
    glob = {'net3': (np.load(net3 / 'reference.npy', mmap_mode='r'), np.load(net3 / 'query.npy')), 'UC_W2048_D3': (np.load(uc / 'reference.npy', mmap_mode='r'), np.load(uc / 'query.npy')[:4096])}
    names = [f'umap-s{s}-md{md}' for s in SEEDS for md in MDS] + ['net3', 'UC_W2048_D3']
    vote = lambda L: Counter(L[L >= 0].tolist()).most_common(1)[0][0] if (L >= 0).any() else -2
    acc = {k: dict(q_b15=[], q_top01=[], q_vote=[], q_vote_emb=[], m_share=[], big_leaf_share=[], largest_leaf=[], leaf_grid=[]) for k in names}
    rng = np.random.default_rng(20261112)
    for c in pick:
        m = np.flatnonzero(lab == c); qi = np.flatnonzero(qlab == c); Rm = R[m]
        sm = np.sort(rng.choice(len(m), min(NMEM, len(m)), replace=False))
        Sm = Rm[sm] @ Rm.T; Sm[np.arange(len(sm)), sm] = -9; tm = np.argpartition(-Sm, 15, axis=1)[:, :15]; del Sm
        if len(qi):
            S = Q[qi] @ Rm.T; t15 = np.argsort(-S, axis=1)[:, :15]; ntop = max(1, int(round(len(m) * 0.001))); thr = -np.sort(-S, axis=1)[:, ntop - 1]
        for k in names:
            if k.startswith('umap'):
                z = np.load(d / f'umap-c{c}-{k[5:]}.npz'); rm, qm = z['ref'].astype(np.float64), z['query'].astype(np.float64)
            else:
                rm = np.asarray(glob[k][0][m], np.float64); qm = np.asarray(glob[k][1][qi], np.float64)
            tree = cKDTree(rm); _, I = tree.query(rm[sm], k=16); I = np.where(I[:, :1] == sm[:, None], I[:, 1:], I[:, :15])
            acc[k]['m_share'].append(float(np.mean([len(set(a) & set(b)) / 15 for a, b in zip(I, tm)])))
            G, occ, cnt = leaves(rm); acc[k]['big_leaf_share'].append(float((occ > 300).mean())); acc[k]['largest_leaf'].append(int(cnt.max())); acc[k]['leaf_grid'].append(G)
            if len(qi):
                _, Iq = tree.query(qm, k=15); sim = np.take_along_axis(S, Iq, 1)
                acc[k]['q_b15'] += [len(set(a) & set(b)) / 15 for a, b in zip(Iq, t15)]; acc[k]['q_top01'] += list((sim >= thr[:, None]).mean(1))
                if rt is not None:
                    L = rt[m]; acc[k]['q_vote'] += [float(vote(L[i]) == qt[q]) if qt[q] >= 0 else np.nan for i, q in zip(Iq, qi)]
                    acc[k]['q_vote_emb'] += [float(vote(L[i]) == qt[q]) if qt[q] >= 0 else np.nan for i, q in zip(t15, qi)]
    out = dict(containers=[int(c) for c in pick], sizes=[int(n[c]) for c in pick], member_queries_per_container=NMEM, leaf_rule='smallest grid with mean occupied leaf <= 74')
    base = 'umap-s42-md0.1'; boot = rng.integers(0, len(acc[base]['q_b15']), size=(2000, len(acc[base]['q_b15']))); cb = rng.integers(0, len(pick), size=(2000, len(pick)))
    for k in names:
        a = acc[k]; row = dict(queries=len(a['q_b15']), q_B15=100 * float(np.mean(a['q_b15'])), q_top01=100 * float(np.mean(a['q_top01'])),
                               member_share15=100 * float(np.mean(a['m_share'])), members_in_leaves_over_300=100 * float(np.mean(a['big_leaf_share'])),
                               largest_leaf_median=float(np.median(a['largest_leaf'])), largest_leaf_max=int(max(a['largest_leaf'])), leaf_grid_median=float(np.median(a['leaf_grid'])))
        if a['q_vote']:
            v, e = np.array(a['q_vote']), np.array(a['q_vote_emb']); ok = ~np.isnan(v); row['q_topic_retention'] = 100 * float(v[ok].mean() / e[ok].mean())
        if k != base:
            for key, unit in (('q_b15', boot), ('q_top01', boot)):
                dlt = (np.array(a[key]) - np.array(acc[base][key])) * 100; row[f'{key}_minus_base'] = [float(dlt.mean()), *map(float, np.quantile(dlt[unit].mean(1), [.025, .975]))]
            dlt = (np.array(a['m_share']) - np.array(acc[base]['m_share'])) * 100; row['member_share15_minus_base'] = [float(dlt.mean()), *map(float, np.quantile(dlt[cb].mean(1), [.025, .975]))]
        out[k] = row; print(k, json.dumps(row), flush=True)
    (d / 'q7.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
