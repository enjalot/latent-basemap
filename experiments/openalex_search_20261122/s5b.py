"""S5b: containers and sub-containers on the OpenAlex map, cut the way E3 found works (October env; E3's code imported
read-only from ~/code/latent-hunt-lab-tiles/pipeline/cluster, branch tiles-20261122).

Nodes are the 2^20 finest centroids the rows are placed around (the chain's world positions, mass = rows per centroid).
  micro       16,384 micro-cells: mass-weighted 3D k-means on the live nodes' positions (E3's M16K rule: sklearn KMeans,
              n_init=1, seed 0); cell mean vectors from mass-weighted unit centroid vectors
  level1      ~150 containers over the micro-cells: E3's L-skel-cos p1 q0 (Leiden CPM on the 3D 15-NN skeleton with cosine
              weights, map-aware balance) and its alternative D-map-bal (3D k-means with map-aware balance)
  level2 <l1> ~2,000 sub-containers: mass-weighted 3D k-means of the 2^20 nodes inside each container (E3's level-2 pick),
              max(2, round(2000 x mass / N)) per container
  score <nm>  E3's measures on the rows: fill, one-piece share and wrap (regroup.shape over each container's rows in the unit
              frame), home, true-15 and true-32 (4,096 dev queries; a query's container is that of its nearest 2^20
              centroid), size spread and Gini
  labels <nm> per container: shares by field / subfield / topic, majority and dominance, year spread, size, and a sign
  agree <nm>  label-cluster agreement
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap'); sys.path.append('/home/enjalot/code/latent-hunt-lab-tiles/pipeline/cluster')   # appended: its common.py must not shadow ours
os.environ.setdefault('E3_THREADS', '12')
from common import OUT, N, Q19, QC, CENT20, log, Cost, unit, qcache  # noqa: E402

S5B = OUT / 's5b'; S5B.mkdir(parents=True, exist_ok=True); K20 = 1 << 20; THREADS = 12


def e3():
    import regroup_c18 as R
    R.THREADS = THREADS; return R


def nodes():
    p = S5B / 'nodes.npz'
    if p.exists():
        z = np.load(p); return {k: z[k] for k in z.files}
    fine = np.ascontiguousarray(np.load(Q19 / 'top15-k20.i32.npy', mmap_mode='r')[:, 0]).astype(np.int64)
    mass = np.bincount(fine, minlength=K20).astype(np.float64); W = np.load(QC / 'world-k20.npy'); V = unit(np.load(CENT20))
    np.savez(p, fine=fine, mass=mass, pos=W, V=V); return dict(fine=fine, mass=mass, pos=W, V=V)


def frame():
    """Rows' 3D map positions to [0,1]^3 (0.1 / 99.9% quantile box, longest side, centred) for the shape and voxel measures."""
    p = S5B / 'P-unit.f32.npy'
    if not p.exists():
        P = np.load(OUT / 's0' / 'chain' / 'layer-k20.f32.npy').astype(np.float64); lo, hi = np.quantile(P, .001, 0), np.quantile(P, .999, 0); s = (hi - lo).max(); c = (lo + hi) / 2
        np.save(p, np.clip((P - c) / s + .5, 0, 1).astype(np.float32))
    return np.load(p).astype(np.float64)


def micro():
    R = e3(); Nd = nodes(); live = np.flatnonzero(Nd['mass'] > 0); c = Cost('s5b-micro')
    lab, _ = R.kmeans3d(Nd['pos'][live], Nd['mass'][live], 16384, n_init=1); cell = np.zeros(K20, np.int64); cell[live] = lab; k = int(lab.max()) + 1
    w = Nd['mass']; mass = np.bincount(cell[live], weights=w[live], minlength=k); pos = np.stack([np.bincount(cell[live], weights=Nd['pos'][live, j] * w[live], minlength=k) for j in range(3)], 1) / mass[:, None]
    V = R.groupsum(cell[live], Nd['V'][live], k, w[live]); V /= np.linalg.norm(V, axis=1, keepdims=True)
    np.savez(S5B / 'micro16k.npz', cell=cell, mass=mass, pos=pos, V=V.astype(np.float32)); log(c.done(cells=k, works_per_cell_median=float(np.median(mass))))


def _rows_of(node_lab):
    return node_lab[nodes()['fine']]


def level1():
    R = e3(); z = np.load(S5B / 'micro16k.npz'); Nm = dict(pos=z['pos'], V=z['V'].astype(np.float64), mass=z['mass']); out = {}
    for nm, rec in (('L-skel-cos-p1q0', dict(arm='L-skel-cos', p=1, q=0, bal=True)), ('D-map-bal', dict(arm='D', bal=True))):
        c = Cost(f's5b-{nm}'); lab, info = R.cut_nodes(rec, Nm, 150); node = lab[z['cell']]; np.save(S5B / f'l1-{nm}.nodes.npy', node.astype(np.int16))
        out[nm] = dict(recipe=rec, info={k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in info.items()}, k=int(lab.max()) + 1, **c.done()); log(nm, out[nm])
    (S5B / 'level1.json').write_text(json.dumps(out, indent=1, default=str))


def level2(l1, target=2000):
    R = e3(); Nd = nodes(); nl = np.load(S5B / f'l1-{l1}.nodes.npy').astype(np.int64); live = np.flatnonzero(Nd['mass'] > 0); total = Nd['mass'].sum(); c = Cost(f's5b-l2-{l1}')
    sub = np.full(K20, -1, np.int64); nxt = 0
    for k in range(int(nl.max()) + 1):
        m = live[nl[live] == k]; kc = min(max(2, int(round(target * Nd['mass'][m].sum() / total))), len(m)); a, _ = R.kmeans3d(Nd['pos'][m], Nd['mass'][m], kc, n_init=2); sub[m] = nxt + a; nxt += int(a.max()) + 1
    sub[sub < 0] = 0; np.save(S5B / f'l2-{l1}.nodes.npy', sub.astype(np.int32)); log(c.done(k=nxt))


_SH = {}


def _shape_job(i):
    import regroup
    Y = _SH['P'][_SH['order'][_SH['st'][i]:_SH['st'][i + 1]]]
    if len(Y) > 400000:
        Y = Y[np.random.default_rng(i).choice(len(Y), 400000, replace=False)]
    try:
        return regroup.shape(Y)
    except ValueError:
        return dict(fill=0.0, aspect=1.0, pieces=0, wrap=float('nan'), cells=0)


def _qnode():
    p = S5B / 'query-fine.npy'
    if not p.exists():
        Q, _ = qcache(); V = nodes()['V']; out = np.empty(len(Q), np.int64)
        for a in range(0, len(Q), 256):
            out[a:a + 256] = np.argmax(Q[a:a + 256] @ V.T, 1)
        np.save(p, out)
    return np.load(p)


def score(nm):
    from multiprocessing import get_context
    from scipy.spatial import cKDTree
    t = time.monotonic(); node = np.load(S5B / f'{nm}.nodes.npy').astype(np.int64); row = node[nodes()['fine']]; row = np.unique(row, return_inverse=True)[1]; K = int(row.max()) + 1
    nlab = np.full(K20, -1, np.int64); nlab[nodes()['fine']] = row; tt = np.load(Q19 / 'context.npz')['top_idx']; own = nlab[_qnode()]
    true15 = float((row[tt[:, :15]] == own[:, None]).mean()); true32 = float((row[tt] == own[:, None]).mean())
    P = frame(); order = np.argsort(row, kind='stable'); st = np.searchsorted(row[order], np.arange(K + 1)); size = np.diff(st)
    C = np.stack([np.median(P[order[st[i]:st[i + 1]]], axis=0) for i in range(K)]); _SH.update(P=P, order=order, st=st)
    with get_context('fork').Pool(THREADS) as pool:
        shp = pool.map(_shape_job, range(K), chunksize=max(1, K // (THREADS * 4)))
    home = float((cKDTree(C).query(P, k=1, workers=THREADS)[1] == row).mean()); s = np.sort(size).astype(np.float64); gini = float((2 * np.arange(1, K + 1) - K - 1) @ s / (K * s.sum()))
    fills = [x['fill'] for x in shp]; one = [x['pieces'] == 1 for x in shp]
    rec = dict(name=nm, k=K, true15=round(100 * true15, 2), true32=round(100 * true32, 2), home=round(100 * home, 2), fill_median=round(100 * float(np.median(fills)), 2),
               one_piece_share=round(100 * float(np.mean(one)), 1), wrap_median=round(float(np.nanmedian([x['wrap'] for x in shp])), 2),
               size_min=int(size.min()), size_median=int(np.median(size)), size_max=int(size.max()), gini=round(gini, 3), seconds=round(time.monotonic() - t, 1))
    p = S5B / 'scores.json'; sc = json.loads(p.read_text()) if p.exists() else {}; sc[nm] = rec; p.write_text(json.dumps(sc, indent=1)); np.save(S5B / f'{nm}.rows.npy', row.astype(np.int16 if K < 32767 else np.int32)); log(rec)


def labels(nm):
    """Label composition and a sign per container (no language model): the majority topic if it holds >= 50%, else the
    majority subfield if it holds >= 50%, else the two or three largest subfields (down to 15% each)."""
    row = np.load(S5B / f'{nm}.rows.npy').astype(np.int64); K = int(row.max()) + 1; z = np.load(OUT / 's3' / 'labels.npz'); names = json.loads((OUT / 's3' / 'label-names.json').read_text())
    yr = z['year'].astype(np.float64); yr[yr < 0] = np.nan; out = []
    comp = {}
    for lv in ('field', 'subfield', 'topic'):
        L_ = len(names[lv]); m = np.zeros((K, L_), np.int64); np.add.at(m, (row, z[lv]), 1); empty = [i for i, s in enumerate(names[lv]) if not s]; m[:, empty] = 0; comp[lv] = m
    order = np.argsort(row, kind='stable'); st = np.searchsorted(row[order], np.arange(K + 1))
    for k in range(K):
        r = dict(id=k, size=int(st[k + 1] - st[k])); y = yr[order[st[k]:st[k + 1]]]
        r['year'] = dict(p10=float(np.nanpercentile(y, 10)), median=float(np.nanmedian(y)), p90=float(np.nanpercentile(y, 90)))
        for lv in ('field', 'subfield', 'topic'):
            c = comp[lv][k]; tot = max(1, c.sum()); top = np.argsort(-c)[:5]
            r[lv] = [dict(label=names[lv][j], share=round(float(c[j] / tot), 3)) for j in top if c[j] > 0]
        t0, s0 = r['topic'][0], r['subfield'][0]
        if t0['share'] >= .5:
            sign, how = t0['label'], 'topic'
        elif s0['share'] >= .5:
            sign, how = s0['label'], 'subfield'
        else:
            parts = [x['label'] for x in r['subfield'][:3] if x['share'] >= .15] or [s0['label']]; sign, how = ' / '.join(parts[:3]), 'subfields'
        r['sign'] = sign; r['sign_from'] = how; out.append(r)
    (S5B / f'{nm}.labels.json').write_text(json.dumps(out, indent=1)); log(nm, K, 'signs', [x['sign'] for x in out[:5]])


def agree(nm):
    row = np.load(S5B / f'{nm}.rows.npy').astype(np.int64); K = int(row.max()) + 1; z = np.load(OUT / 's3' / 'labels.npz'); names = json.loads((OUT / 's3' / 'label-names.json').read_text()); rec = dict(name=nm, k=K)
    for lv in ('field', 'subfield', 'topic'):
        L_ = len(names[lv]); m = np.zeros((K, L_), np.int64); np.add.at(m, (row, z[lv]), 1); valid = np.array([bool(s) for s in names[lv]]); m[:, ~valid] = 0
        cs = m / np.maximum(m.sum(1, keepdims=True), 1); ls = m / np.maximum(m.sum(0, keepdims=True), 1); lab_n = m.sum(0); ok = valid & (lab_n >= 100)
        need80 = [int(np.searchsorted(np.cumsum(np.sort(ls[:, j])[::-1]), .8) + 1) for j in np.flatnonzero(ok)]
        # adjusted mutual information on a 2M-row sample
        from sklearn.metrics import adjusted_mutual_info_score
        smp = np.random.default_rng(0).choice(N, 2000000, replace=False); v = valid[z[lv][smp]]
        rec[lv] = dict(containers_mostly_one=int((cs.max(1) >= .5).sum()), containers_majority_share_median=round(float(np.median(cs.max(1))), 3),
                       labels_mostly_in_one_container=int((ls[:, ok].max(0) >= .5).sum()), labels_counted=int(ok.sum()),
                       containers_for_80pct_median=float(np.median(need80)), ami=round(float(adjusted_mutual_info_score(z[lv][smp][v], row[smp][v])), 3))
        if lv == 'field':
            rec['field']['most_split'] = sorted([dict(field=names[lv][j], works=int(lab_n[j]), containers_for_80pct=n80, largest_container_share=round(float(ls[:, j].max()), 3))
                                                  for j, n80 in zip(np.flatnonzero(ok), need80)], key=lambda r: -r['containers_for_80pct'])
    (S5B / f'{nm}.agree.json').write_text(json.dumps(rec, indent=1)); log({k: v for k, v in rec.items() if k != 'field'}, rec['field']['containers_mostly_one'])



def store():
    """(env) container / subcontainer columns on the Lance table (L-skel-cos level 1 and its level 2), by merge on i."""
    import lance, pyarrow as pa
    from common import TABLE
    c = Cost('s5b-store'); l1 = np.load(S5B / 'l1-L-skel-cos-p1q0.rows.npy').astype(np.int16); l2 = np.load(S5B / 'l2-L-skel-cos-p1q0.rows.npy').astype(np.int16)
    ds = lance.dataset(str(TABLE)); ds.merge(pa.table(dict(i=pa.array(np.arange(N, dtype=np.int32)), container=pa.array(l1), subcontainer=pa.array(l2))), left_on='i', right_on='i')
    ds = lance.dataset(str(TABLE)); t = ds.take([0, 1, N - 1], columns=['i', 'container', 'subcontainer']).to_pydict(); assert t['container'] == [int(l1[0]), int(l1[1]), int(l1[-1])], t
    log(c.done(version=ds.version, columns=ds.schema.names))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
