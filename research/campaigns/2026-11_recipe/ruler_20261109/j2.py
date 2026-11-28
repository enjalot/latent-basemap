"""Part J, J2: EVoC with e-means. Q10's centroids (one per 500 rows) are the common unit.

Spaces: MiniLM 84.7M (g/q10/minilm), MONET 69.7M (h/h2/q10/monet), OpenAlex 18,273,675 (Q19's rows; Q10's centroids and
graph, with labels, masses and the query stream recomputed without the four rows below MIN_ROW, and R1's dev queries).

  prep <ds>         GPU: an 8M uniform sample of the population (seeded), each sampled row's nearest centroid at 2^13 and
                    2^15; OpenAlex: Q10's stream on Q19's rows
  evoc <ds> <arm>   env/cugraph: EVoC 0.3.2, three seeds; arms
                      q10cap    Q10's centroids, copies round(mass / median) capped at 8 (Q14's rule, the reference)
                      q10unc    the same, uncapped
                      c8192unc, c32768unc   2^13 / 2^15 centroids, uncapped copies (masses from the 8M sample)
                      raw2m, raw8m          uniform raw rows (the first 2M / 8M of the sample)
                    Labels are carried to Q10's centroids: a Q10 centroid takes its nearest 2^13 / 2^15 centroid's label,
                    or the majority label of its sampled rows (raw arms; a centroid with no sampled row is unlabeled).
  complete <ds>     env/cugraph: the best core set at about 150 and 2,048 clusters, completed three ways per seed
  score <ds>        shares, sizes, Gini, seed ARI (whole and core part), purity (OpenAlex), beside Q10's Leiden and k-means
  noise <ds>        the map's scores split by whether a query's centroid is core or noise
  nesting <ds>      whether EVoC's layers nest
  report
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
ROOT = Path('/data2/latent-basemap-research/ruler-20261109'); OUT = ROOT / 'j' / 'j2'; OUT.mkdir(parents=True, exist_ok=True)
DS = ('minilm', 'monet', 'openalex'); SEEDS = (0, 1, 2); TARGETS = (150, 2048); NS = 8000000
ARMS = ('q10cap', 'q10unc', 'c8192unc', 'c32768unc', 'raw2m', 'raw8m')
MIN_ROW = 2260008


def od(ds):
    p = OUT / ds; p.mkdir(exist_ok=True); return p


def q10dir(ds):
    return ROOT / 'h' / 'h2' / 'q10' / 'monet' if ds == 'monet' else ROOT / 'g' / 'q10' / ds


def C10(ds):
    C = np.load(q10dir(ds) / 'centroids.npy').astype(np.float32); return C / np.linalg.norm(C, axis=1, keepdims=True)


def labels10(ds):
    """Each population row's Q10 centroid (OpenAlex: Q19's rows)."""
    lab = np.load(q10dir(ds) / 'labels.npy', mmap_mode='r')
    if ds != 'openalex':
        return lab
    p = od(ds) / 'labels10.npy'
    if not p.exists():
        from experiments.ruler_20261109 import q3, q19
        r = q3.openalex_rows(); keep = r >= MIN_ROW; assert np.array_equal(r[keep], q19.rows()) and len(lab) == len(r); np.save(p, np.asarray(lab)[keep])
    return np.load(p, mmap_mode='r')


def stream(ds):
    """Q10's stream (true15_centroid, query_centroids, graph, graph_sim, mass, ntop, counts); OpenAlex's is recomputed (prep)."""
    return dict(np.load(od(ds) / 'stream.npz' if ds == 'openalex' else q10dir(ds) / 'stream.npz'))


def lease(tag):
    from experiments.ruler_20261109.t2 import lease as L
    return L(f'j2-{tag}')


# ---------------------------------------------------------------- prep (GPU)
def prep(ds):
    import torch
    from experiments.ruler_20261109 import j as J
    p = od(ds) / 'sample.npz'
    if p.exists() and (ds != 'openalex' or (od(ds) / 'stream.npz').exists()):
        print('done'); return
    pop = J.Pop(ds); n = pop.n; idx = np.random.default_rng(20261116).choice(n, NS, replace=False)  # order = draw order (first 2M = raw2m)
    C13 = J.centroids(ds, 13); C15 = J.centroids(ds, 15); lab = labels10(ds); g = lease(f'prep-{ds}'); t = time.monotonic(); torch.backends.cuda.matmul.allow_tf32 = False
    try:
        T13 = torch.from_numpy(C13).cuda(); T15 = torch.from_numpy(C15).cuda(); l13 = np.empty(NS, np.int16); l15 = np.empty(NS, np.int32); o = np.argsort(idx)
        for a in range(0, NS, 1 << 18):
            sel = o[a:a + (1 << 18)]; x = torch.from_numpy(pop[idx[sel]]).cuda()
            l13[sel] = torch.cat([(x[c:c + 32768] @ T13.T).argmax(1) for c in range(0, len(x), 32768)]).cpu().numpy()
            l15[sel] = torch.cat([(x[c:c + 16384] @ T15.T).argmax(1) for c in range(0, len(x), 16384)]).cpu().numpy()
        np.savez(p, idx=idx.astype(np.int64), l13=l13, l15=l15, l10=np.asarray(lab[np.sort(idx)])[np.argsort(np.argsort(idx))])
        if ds == 'openalex':
            _stream_openalex(pop, lab)
    finally:
        g.release()
    print('prep', ds, round(time.monotonic() - t), 's', flush=True)


def _stream_openalex(pop, lab):
    """Q10's stream for OpenAlex on Q19's rows and R1's dev queries: true 15 from Q19's truth, top-0.1% counts per centroid."""
    import torch
    from experiments.ruler_20261109 import q19
    z10 = np.load(q10dir('openalex') / 'stream.npz'); tr = np.load(ROOT / 'i' / 'q19' / 'truth-stream.npz'); Qv, _ = q19.queries(); C = C10('openalex'); k = len(C); n = pop.n
    lab = np.asarray(lab).astype(np.int64); thr = torch.from_numpy(tr['thr01'].astype(np.float32)).cuda(); Qt = torch.from_numpy(Qv).cuda(); Lt = torch.from_numpy(lab).cuda()
    counts = torch.zeros((len(Qv), k), dtype=torch.int32, device='cuda')
    for a in range(0, n, 1 << 20):
        x = torch.from_numpy(pop.read(a, min(a + (1 << 20), n))).cuda(); L = Lt[a:a + len(x)]
        for q0 in range(0, len(Qv), 512):
            s = Qt[q0:q0 + 512] @ x.T; r, c = torch.nonzero(s >= thr[q0:q0 + 512, None], as_tuple=True)
            counts[q0:q0 + 512].index_put_((r, L[c]), torch.ones_like(r, dtype=torch.int32), accumulate=True); del s
    qc = torch.topk(Qt @ torch.from_numpy(C).cuda().T, 2, dim=1).indices.cpu().numpy(); ntop = max(1, int(n * .001))
    np.savez(od('openalex') / 'stream.npz', true15_centroid=lab[tr['top_i'][:, :15]], query_centroids=qc, graph=z10['graph'], graph_sim=z10['graph_sim'],
             mass=np.bincount(lab, minlength=k), ntop=ntop, counts=counts.cpu().numpy())


# ---------------------------------------------------------------- EVoC
def _points(ds, arm):
    """(points for EVoC, owner: the unit each point belongs to, unit -> Q10 centroid map, unit masses)."""
    from experiments.ruler_20261109 import j as J
    z = stream(ds); mass10 = z['mass'].astype(float)
    if arm.startswith('q10') or arm.startswith('c'):
        if arm.startswith('q10'):
            V = C10(ds); mass = mass10; to10 = None
        else:
            b = 13 if arm.startswith('c8192') else 15; V = J.centroids(ds, b); sm = np.load(od(ds) / 'sample.npz'); mass = np.bincount(sm[f'l{b}'].astype(np.int64), minlength=len(V)).astype(float) * (mass10.sum() / NS)
            to10 = np.concatenate([(C10(ds)[a:a + 32768] @ V.T).argmax(1) for a in range(0, len(mass10), 32768)])  # each Q10 centroid's nearest unit
        live = np.flatnonzero(mass > 0); cop = np.round(mass[live] / np.median(mass[live])).clip(1, 8 if arm == 'q10cap' else None).astype(int); owner = np.repeat(live, cop)
        rng = np.random.default_rng(0); X = V[owner] + rng.normal(0, 1e-3, (len(owner), V.shape[1])).astype(np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True)
        return X, owner, to10, len(V), mass
    m = 2000000 if arm == 'raw2m' else NS; sm = np.load(od(ds) / 'sample.npz'); idx = sm['idx'][:m]; X = J.Pop(ds)[idx]
    return X, np.arange(m), None, m, None


def _majority(owner, Lc, n):
    lab = np.full(n, -1, np.int64); order = np.lexsort((Lc, owner)); oo, ll = owner[order], np.asarray(Lc)[order]; first = np.r_[0, np.flatnonzero(np.diff(oo)) + 1]
    for a, b in zip(first, np.r_[first[1:], len(oo)]):
        v, c = np.unique(ll[a:b], return_counts=True); lab[oo[a]] = v[np.argmax(c)]
    return lab


def evoc(ds, arm):
    import evoc as E
    p = od(ds) / f'evoc-{arm}.npz'
    if p.exists():
        print('done'); return
    if arm == 'raw8m':  # run on OpenAlex on November 17, stopped at 68 GB resident with 3 GB free (G3's fit and J1's placements share the machine)
        (od(ds) / 'evoc-raw8m.json').write_text(json.dumps(dict(skipped='memory: EVoC over 8M x 768 raw rows reached 68 GB resident after 19 minutes of its first seed and left 3 GB free beside G3 and J1; stopped to protect them. raw2m stands.'))); return
        r2 = od(ds) / 'evoc-raw2m.json'
        if r2.exists() and max(json.loads(r2.read_text())['seconds']) > 1200:
            (od(ds) / 'evoc-raw8m.json').write_text(json.dumps(dict(skipped='raw2m took over 20 minutes (the plan runs 8M only when 2M runs in under 20)'))); return
    X, owner, to10, nunit, mass = _points(ds, arm); k10 = len(stream(ds)['mass']); out = {}; secs = []
    sm = np.load(od(ds) / 'sample.npz') if arm.startswith('raw') else None
    for seed in SEEDS:
        t = time.monotonic(); m = E.EVoC(random_state=seed); m.fit(X); secs.append(time.monotonic() - t)
        for li, Lc in enumerate(m.cluster_layers_):
            Lc = np.asarray(Lc, np.int64)
            if arm.startswith('raw'):
                l10 = sm['l10'][:len(X)].astype(np.int64); keep = Lc >= 0
                lab = _majority(l10, Lc, k10)  # majority over all sampled rows, noise rows included as label -1
                out[f's{seed}-l{li}-unit'] = Lc.astype(np.int32)
            else:
                lu = _majority(owner, Lc, nunit); lab = lu if to10 is None else lu[to10]; out[f's{seed}-l{li}-unit'] = lu.astype(np.int32)
            out[f's{seed}-l{li}'] = lab.astype(np.int32)
        print('evoc', ds, arm, seed, [int(np.asarray(L).max()) + 1 for L in m.cluster_layers_], round(secs[-1]), 's', flush=True)
    np.savez_compressed(p, **out)
    (od(ds) / f'evoc-{arm}.json').write_text(json.dumps(dict(points=int(len(X)), seconds=secs, units=int(nunit), evoc=E.__version__ if hasattr(E, '__version__') else '0.3.2'), indent=1))


def layers(ds, arm):
    z = np.load(od(ds) / f'evoc-{arm}.npz'); n = min(sum(1 for k in z.files if k.startswith(f's{s}-l') and not k.endswith('unit')) for s in SEEDS)
    return [[z[f's{s}-l{li}'].astype(np.int64) for s in SEEDS] for li in range(n)], z


def ari_pairs(Ls, mask=None):
    from sklearn.metrics import adjusted_rand_score as ARI
    out = []
    for a, b in ((0, 1), (0, 2), (1, 2)):
        m = np.ones(len(Ls[a]), bool) if mask is None else mask(a, b); out.append(float(ARI(Ls[a][m], Ls[b][m])))
    return out


def noise_table(ds):
    """Per arm and layer: clusters, noise share of mass (on Q10's centroids) and of the arm's own units, core ARI."""
    z10 = stream(ds); mass = z10['mass'].astype(float); live = mass > 0; rec = {}
    for arm in ARMS:
        if not (od(ds) / f'evoc-{arm}.npz').exists():
            continue
        L, z = layers(ds, arm); rows = []
        for li, Ls in enumerate(L):
            unit = [z[f's{s}-l{li}-unit'] for s in SEEDS]
            rows.append(dict(layer=li, clusters=[int(x.max()) + 1 for x in Ls], noise_mass_share=[100 * float(mass[x < 0].sum() / mass.sum()) for x in Ls],
                             noise_unit_share=[100 * float((u < 0).mean()) for u in unit],
                             core_ari=ari_pairs(Ls, lambda a, b: live & (Ls[a] >= 0) & (Ls[b] >= 0)), ari_noise_as_label=ari_pairs(Ls, lambda a, b: live)))
        rec[arm] = rows
    return rec


# ---------------------------------------------------------------- completing the partition
def graph(ds):
    import scipy.sparse as sp
    z = stream(ds); G, W = z['graph'], z['graph_sim'].astype(float); k = len(G); src = np.repeat(np.arange(k), G.shape[1])
    A = sp.coo_matrix((W.ravel(), (src, G.ravel())), shape=(k, k)).tocsr(); A = A.maximum(A.T); return A


def best_set(ds, nt):
    """Per target: among (arm, layer) whose mean cluster count is within a factor 1.5 of the target and whose mean core ARI
    is at least 0.8, the one holding the most mass in cores; if none, the nearest count among the most stable."""
    pick = {}
    for T in TARGETS:
        c = [(a, r) for a, rows in nt.items() for r in rows]
        near = [(a, r) for a, r in c if abs(np.log(np.mean(r['clusters']) / T)) <= np.log(1.5)]
        ok = [(a, r) for a, r in near if np.mean(r['core_ari']) >= .8]
        a, r = max(ok, key=lambda x: 100 - np.mean(x[1]['noise_mass_share'])) if ok else max(near or c, key=lambda x: (np.mean(x[1]['core_ari']), -abs(np.log(np.mean(x[1]['clusters']) / T))))
        pick[T] = (a, r['layer'])
    return pick


def complete(ds, arm=None):
    """Nearest core, spread along Q10's graph, and seeded Leiden (F4's balance), per seed, for the chosen layers."""
    import igraph as ig, leidenalg as la
    from scipy.sparse.csgraph import dijkstra
    from experiments.ruler_20261109.f4 import balance
    p = od(ds) / 'complete.npz'
    if p.exists():
        print('done'); return
    nt = noise_table(ds); (od(ds) / 'noise-table.json').write_text(json.dumps(nt, indent=1))
    pick = best_set(ds, nt); z = stream(ds); C = C10(ds); mass = z['mass'].astype(float); live = mass > 0; idx = np.flatnonzero(live); k = len(C)
    A = graph(ds); D = A.copy(); D.data = np.clip(1 - D.data, 1e-6, None); res10 = json.loads((q10dir(ds) / 'leiden.json').read_text())
    G = A.tocoo(); keep = G.row < G.col; gr = ig.Graph(n=k, edges=np.c_[G.row[keep], G.col[keep]].tolist()); wts = G.data[keep].tolist(); sizes = (mass / mass[live].mean()).tolist()
    out = {}; info = dict(pick={str(T): [a_, int(l)] for T, (a_, l) in pick.items()}, chosen_by='per target: (arm, layer) within a factor 1.5 of the count with mean core ARI >= 0.8, most core mass')

    def cmeans(Lb, n):
        S = np.zeros((n, C.shape[1])); np.add.at(S, Lb, C[idx] * mass[idx, None]); return S / np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)

    def csplit(m, parts):
        Xs = C[idx[m]]; wt = mass[idx[m]]; rng = np.random.default_rng(1); Cc = Xs[rng.choice(len(m), parts, replace=False, p=wt / wt.sum())].copy()
        for _ in range(25):
            asg = (Xs @ Cc.T).argmax(1); Sx = np.zeros_like(Cc); np.add.at(Sx, asg, Xs * wt[:, None]); nr = np.linalg.norm(Sx, axis=1); lv = nr > 0; Cc[lv] = Sx[lv] / nr[lv, None]
        return (Xs @ Cc.T).argmax(1)

    def near(mv, M):
        return np.concatenate([(C[idx[mv[a:a + 65536]]] @ M.T).argmax(1) for a in range(0, len(mv), 65536)])

    for T, (arm, li) in pick.items():
        L, _ = layers(ds, arm); gamma = res10[f'leiden-k{T}-s0']['resolution']; info[f'gamma{T}'] = gamma
        for si, s in enumerate(SEEDS):
            core = L[li][si].copy(); core[~live] = -1; isc = core >= 0; nc = int(core.max()) + 1; t = time.monotonic()
            # nearest core: the core with the nearest mass-weighted mean
            S = np.zeros((nc, C.shape[1])); np.add.at(S, core[isc], C[isc] * mass[isc, None]); S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-12)
            nz = np.flatnonzero(live & ~isc); a = core.copy(); a[nz] = np.concatenate([(C[nz[u:u + 65536]] @ S.T).argmax(1) for u in range(0, len(nz), 65536)]); out[f'nearest-k{T}-s{s}'] = a
            # spread: the label that reaches a noise centroid first by weighted shortest path (1 - similarity)
            dist, _, srcs = dijkstra(D, directed=False, indices=np.flatnonzero(isc), min_only=True, return_predecessors=True)
            b = core.copy(); ok = live & ~isc & np.isfinite(dist) & (srcs >= 0); b[ok] = core[srcs[ok]]; un = live & (b < 0); b[un] = a[un]; out[f'spread-k{T}-s{s}'] = b
            info[f'spread-unreached-k{T}-s{s}'] = int(un.sum())
            # seeded Leiden: cores fixed, noise starts as singletons, CPM at Q10's resolution for this target, then F4's balance
            init = core.copy(); free = np.flatnonzero(init < 0); init[free] = nc + np.arange(len(free))
            part = la.CPMVertexPartition(gr, initial_membership=init.tolist(), weights=wts, node_sizes=sizes, resolution_parameter=float(gamma))
            opt = la.Optimiser(); opt.set_rng_seed(s + 1); opt.optimise_partition(part, n_iterations=-1, is_membership_fixed=isc.tolist())
            lab = np.asarray(part.membership, np.int64); _, sub = np.unique(lab[live], return_inverse=True); bl, binfo = balance(sub, mass[idx], near, cmeans, csplit)
            c = np.full(k, -1, np.int64); c[idx] = bl; out[f'leiden-k{T}-s{s}'] = c; info[f'leiden-k{T}-s{s}'] = dict(raw_k=int(sub.max()) + 1, **{u: v for u, v in binfo.items() if u != 'labels'})
            out[f'core-k{T}-s{s}'] = core
            print('complete', ds, arm, T, s, nc, 'cores', round(time.monotonic() - t), 's', flush=True)
        info[f'arm{T}'] = arm
    np.savez_compressed(p, **out); (od(ds) / 'complete.json').write_text(json.dumps(info, indent=1, default=float))


# ---------------------------------------------------------------- scores
def purity(ds, part):
    """OpenAlex: share of population mass whose field / subfield is its container's majority (mass-weighted over centroids)."""
    p = od(ds) / 'centroid-labels.npz'
    if not p.exists():
        lz = np.load(ROOT / 'i' / 'q19' / 'labels.npz'); lab = np.asarray(labels10(ds)).astype(np.int64); k = len(stream(ds)['mass']); rec = {}
        for key in ('field', 'subfield'):
            v = lz[f'r_{key}'].astype(np.int64); ok = v >= 0; nv = int(v.max()) + 1; rec[key] = np.bincount(lab[ok] * nv + v[ok], minlength=k * nv).reshape(k, nv).astype(np.int32)
        np.savez_compressed(p, **rec)
    z = np.load(p); out = {}
    for key in ('field', 'subfield'):
        M = z[key]; ok = part >= 0; nc = int(part.max()) + 1; agg = np.zeros((nc, M.shape[1])); np.add.at(agg, part[ok], M[ok]); out[key] = 100 * float(agg.max(1).sum() / agg.sum())
    return out


def score(ds):
    from experiments.ruler_20261109.q10 import score_partition
    p = od(ds) / 'score.json'
    z = stream(ds); cp = np.load(od(ds) / 'complete.npz'); res10 = json.loads((q10dir(ds) / 'leiden.json').read_text()); mass = z['mass'].astype(float); live = mass > 0; rec = {}
    for T in TARGETS:
        for rule in ('nearest', 'spread', 'leiden'):
            P = [cp[f'{rule}-k{T}-s{s}'] for s in SEEDS]; sc = [score_partition(x, z) for x in P]
            r = {key: [x[key] for x in sc] for key in sc[0]}; r['seed_ari_whole'] = ari_pairs(P, lambda a, b: live)
            cores = [cp[f'core-k{T}-s{s}'] for s in SEEDS]; r['seed_ari_core_part'] = ari_pairs(P, lambda a, b: live & (cores[a] >= 0) & (cores[b] >= 0))
            if ds == 'openalex':
                r['purity'] = [purity(ds, x) for x in P]
            rec[f'{rule}-k{T}'] = r
        L = [np.load(q10dir(ds) / f'leiden-k{T}-s{s}.npy') for s in (0, 1)]; sc = [score_partition(x, z) for x in L]  # Q10's partitions, scored on this stream
        r = {key: [x[key] for x in sc] for key in sc[0]}
        from sklearn.metrics import adjusted_rand_score as ARI
        r['seed_ari_whole'] = [float(ARI(L[0][live], L[1][live]))]
        if ds == 'openalex':
            r['purity'] = [purity(ds, x) for x in L]
        rec[f'q10leiden-k{T}'] = r
        K = [_kmeans(ds, T, s, z) for s in (0, 1)]; sc = [score_partition(x, z) for x in K]
        r = {key: [x[key] for x in sc] for key in sc[0]}; r['seed_ari_whole'] = [float(ARI(K[0][live], K[1][live]))]
        if ds == 'openalex':
            r['purity'] = [purity(ds, x) for x in K]
        rec[f'q10kmeans-k{T}'] = r
    p.write_text(json.dumps(rec, indent=1)); print(json.dumps({k: {a: (np.round(np.mean(b), 2) if isinstance(b, list) and b and not isinstance(b[0], dict) else None) for a, b in v.items()} for k, v in rec.items()}, indent=0), flush=True)


def _kmeans(ds, T, s, z):
    """Q10's comparison: spherical k-means over the centroids weighted by mass (25 iterations, Q10's seeds), refitted here."""
    C = C10(ds); mass = z['mass'].astype(float); idx = np.flatnonzero(mass > 0); rng = np.random.default_rng(20261112 + s)
    Cc = C[idx[rng.choice(len(idx), T, replace=False, p=mass[idx] / mass[idx].sum())]].copy()
    for _ in range(25):
        asg = np.concatenate([(C[idx[a:a + 65536]] @ Cc.T).argmax(1) for a in range(0, len(idx), 65536)]); S = np.zeros_like(Cc); np.add.at(S, asg, C[idx] * mass[idx, None])
        nr = np.linalg.norm(S, axis=1); lv = nr > 0; Cc[lv] = S[lv] / nr[lv, None]
    full = np.full(len(C), -1, np.int64); full[idx] = asg; return full


# ---------------------------------------------------------------- is noise where the map is weak?
def noise(ds):
    p = od(ds) / 'noise.json'
    cp = np.load(od(ds) / 'complete.npz'); z = stream(ds); qc = z['query_centroids'][:, 0]; C = C10(ds); rec = {}
    if ds == 'openalex':
        from experiments.ruler_20261109 import q19
        Qv, _ = q19.queries(); W = np.load(ROOT / 'i' / 'q19' / 'wide-d50.npz'); Tb = np.load(ROOT / 'i' / 'q19' / 'per-query' / 'd50' / 'full.npz'); outside = np.ones(len(Qv), bool); ks = (15, 100, 400, 2000)
    else:
        m = 'flat21' if ds == 'minilm' else 'flat20'; d = ROOT / 'j' / ds / 'maps' / m; W = np.load(d / 'wide.npz'); Tb = np.load(d / 'table.npz'); outside = W['outside']; ks = (15, 100, 400, 2000, 10000)
        if ds == 'minilm':
            from experiments.ruler_20261109 import f5 as F5
            Qv = F5.Q()
        else:
            from experiments.ruler_20261109 import h2 as H2
            Qv = H2.queries_v()
    cos = np.einsum('qd,qd->q', np.asarray(Qv, np.float32), C[qc])
    for T in TARGETS:
        core = cp[f'core-k{T}-s0'][qc] >= 0; r = {}
        for name, msk in (('core', core & outside), ('noise', ~core & outside)):
            r[name] = dict(queries=int(msk.sum()), **{f'top01_k{k}': 100 * float(W[f'top01_k{k}'][msk].mean()) for k in ks}, B15=100 * float(np.nanmean(Tb['B15'][msk])),
                           cos_to_centroid=float(cos[msk].mean()), true15_same_centroid=100 * float((z['true15_centroid'][msk] == qc[msk, None]).mean()))
        rec[str(T)] = r
    p.write_text(json.dumps(rec, indent=1)); print('noise', ds, json.dumps(rec), flush=True)


def nesting(ds):
    """For each seed of the chosen arm, the share of each layer's clusters (over Q10 centroids) whose core centroids fall all
    (and 90%) inside one cluster of the next coarser layer, by count and by mass. EVoC's layer 0 is the finest."""
    info = json.loads((od(ds) / 'complete.json').read_text()); L, _ = layers(ds, info['pick']['2048'][0]); mass = stream(ds)['mass'].astype(float); rec = []
    for li in range(len(L) - 1):
        r = dict(fine=li, coarse=li + 1, all_in_one=[], ninety_in_one=[], mass_all_in_one=[])
        for si in range(len(SEEDS)):
            f, c = L[li][si], L[li + 1][si]; m = (f >= 0) & (c >= 0); u, inv = np.unique(f[m], return_inverse=True); cc = c[m]; mm = mass[m]
            key = inv.astype(np.int64) * (int(cc.max()) + 1) + cc; uk, cnt = np.unique(key, return_counts=True); fi = uk // (int(cc.max()) + 1)
            tot = np.bincount(inv); top = np.zeros(len(u)); np.maximum.at(top, fi, cnt); share = top / tot
            fm = np.bincount(inv, weights=mm)
            r['all_in_one'].append(100 * float((share == 1).mean())); r['ninety_in_one'].append(100 * float((share >= .9).mean())); r['mass_all_in_one'].append(100 * float(fm[share == 1].sum() / fm.sum()))
            r.setdefault('fine_cores_outside_coarse_cores', []).append(100 * float(((f >= 0) & (c < 0)).sum() / max((f >= 0).sum(), 1)))
        rec.append(r)
    (od(ds) / 'nesting.json').write_text(json.dumps(rec, indent=1)); print('nesting', ds, json.dumps(rec), flush=True)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
