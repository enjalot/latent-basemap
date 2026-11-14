"""Part G, T1 population and T2 MiniLM rows: the minilm-mix roles-v5 eligibility recomputed, then the plan's rules.

The allocation (benchmark_20261019/data_rowwise.build_role_indices) kept no eligibility mask or component-owner
array, so this recomputes both from the same bound inputs: identity components (connected components over equal
stable ids, family keys and exact-vector digests; all-zero keys never join; each component labeled by its smallest
row) and the protected closure (components of the registered protected union, of rows matching the external
protected family keys and of the external shard-37 vector digests). Checks against the allocation's receipt: the
eligible count (343,306,976), the external match counts, and dev_queries' saved component ids.

Owner decision, November 14: the sealed test_queries role is opened as row ids only
(test_queries.source_rows and test_queries.identity_components), to exclude its components. No test vectors,
truth or results are read.

Writes g/t1/population.json, population-d2.u32.npy (d2 indices of the population, ascending),
tiers-d2.u32.npy (the tier permutation: proj_8m's rows inside the population in proj_8m order, then a seeded
shuffle of the rest), d2-global.i64.npy; g/t2/minilm/rows-6m.i64.npy (global rows) and manifest.json.
"""
import hashlib, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/enjalot/code/latent-basemap')
B = Path('/data2/latent-basemap-research/benchmark-20261019/datasets/minilm-mix')
I = B / 'identity'; RV = B / 'roles-v5'
G = Path('/data2/latent-basemap-research/ruler-20261109/g')
NG = 405547778; SEED = 20261114
t0 = time.monotonic(); rec = dict(inputs={}, test_queries_opened='row ids only (source_rows, identity_components); owner decision 2026-11-14')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def bind(p):
    rec['inputs'][str(p)] = sha(p); return p


def log(*a):
    print(f'{time.monotonic() - t0:7.0f}s', *a, flush=True)


def words(p):
    """A v16 key file as (n, 2) uint64 words, read into memory."""
    a = np.load(bind(p)); assert a.dtype.itemsize == 16, a.dtype
    return np.ascontiguousarray(a).view(np.uint64).reshape(-1, 2)


def dup_edges(k):
    """Consecutive pairs of equal, non-missing 16-byte keys in lexicographic order."""
    order = np.lexsort((k[:, 1], k[:, 0])); s0 = k[order, 0]; s1 = k[order, 1]
    eq = (s0[1:] == s0[:-1]) & (s1[1:] == s1[:-1]) & ((s0[1:] != 0) | (s1[1:] != 0))
    pos = np.flatnonzero(eq); return order[pos], order[pos + 1]


def isin16(k, ext):
    ext = ext[(ext[:, 0] != 0) | (ext[:, 1] != 0)]
    cand = np.flatnonzero(np.isin(k[:, 0], ext[:, 0]))
    es = {(int(a), int(b)) for a, b in ext}
    hit = np.array([(int(a), int(b)) in es for a, b in k[cand]], bool) if len(cand) else np.zeros(0, bool)
    m = np.zeros(len(k), bool); m[cand[hit]] = True; return m


def components():
    p = G / 't1' / 'components.i64.npy'
    if p.exists():
        return np.load(p, mmap_mode='r')
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ids = np.load(bind(I / 'source-row-ids.u64.npy'), mmap_mode='r'); assert len(ids) == NG
    ids_inc = bool(np.all(np.asarray(ids[1:]) > np.asarray(ids[:-1]))); rec['stable_ids_strictly_increasing'] = ids_inc
    E = []
    if not ids_inc:
        o = np.argsort(np.asarray(ids), kind='stable'); s = np.asarray(ids)[o]; pos = np.flatnonzero(s[1:] == s[:-1]); E.append((o[pos], o[pos + 1]))
    for name in ('family-keys.v16.npy', 'vector-digests.v16.npy'):
        k = words(I / name); a, b = dup_edges(k); rec[f'duplicate_pairs_{name}'] = int(len(a)); E.append((a, b)); del k; log('edges', name, len(a))
    a = np.concatenate([e[0] for e in E]); b = np.concatenate([e[1] for e in E]); del E
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(NG, NG)).tocsr(); del a, b
    nc, lab = connected_components(g, directed=False); del g; log('components', nc)
    _, first = np.unique(lab, return_index=True); comp = first[lab].astype(np.int64); del lab  # label = smallest row in the component
    p.parent.mkdir(parents=True, exist_ok=True); np.save(p, comp); rec['components'] = int(nc); return comp


def main():
    comp = np.asarray(components()); log('components loaded')
    prot = np.load(bind(I / 'protected-source-rows.i64.npy')).astype(np.int64)
    prior = np.load(bind(I / 'prior-protected-rows.i64.npy')).astype(np.int64)
    invalid = np.fromfile(bind(I / 'invalid-rows.u64.bin'), dtype=np.uint64).astype(np.int64)
    bad_root = np.zeros(NG, bool); bad_root[comp[prot]] = True
    fam = words(I / 'family-keys.v16.npy'); ext_f = words(I / 'shared-text-protection-union-v5d/shared-text-protected-family-keys-v5.v16.npy')
    mf = isin16(fam, ext_f); del fam; bad_root[np.unique(comp[mf])] = True; rec['external_family_source_rows'] = int(mf.sum()); del mf; log('external families')
    dig = words(I / 'vector-digests.v16.npy'); ext_v = words(I / 'shard37-protected-vector-digests.v16.npy')
    mv = isin16(dig, ext_v); del dig; bad_root[np.unique(comp[mv])] = True; rec['external_vector_source_rows'] = int(mv.sum()); del mv; log('external vectors')
    eligible = ~bad_root[comp]; rec['eligible_rows'] = int(eligible.sum())
    rec['check_receipt'] = dict(eligible=rec['eligible_rows'] == 343306976, external_family=rec['external_family_source_rows'] == 33150949,
                                external_vector=rec['external_vector_source_rows'] == 1002875)
    dev = np.load(bind(RV / 'dev_queries.source_rows.i64.npy')).astype(np.int64); devc = np.load(bind(RV / 'dev_queries.identity_components.source_rows.u64.npy')).astype(np.int64)
    test = np.load(bind(RV / 'test_queries.source_rows.i64.npy')).astype(np.int64); testc = np.load(bind(RV / 'test_queries.identity_components.source_rows.u64.npy')).astype(np.int64)
    rec['check_receipt'].update(dev_components=bool(np.array_equal(comp[dev], devc)), test_components=bool(np.array_equal(comp[test], testc)))
    log('checks', rec['check_receipt']); assert all(rec['check_receipt'].values()), rec['check_receipt']
    qcomp = np.zeros(NG, bool); qcomp[devc] = True; qcomp[testc] = True; in_q = qcomp[comp]; rec['rows_in_query_components'] = int(in_q.sum())

    # T1 population: D2's rows, in d2 order
    from experiments.ruler_20261109 import d2, f5
    recs = f5.records(); paths = [r[2] for r in recs]; gstart = {r[2]: r[0] for r in recs}
    rows = d2.Rows(); seg = []
    for s, m in rows.parts:
        fn = m.base.filename if getattr(m, 'base', None) is not None and hasattr(m.base, 'filename') else m.filename
        seg.append((s, len(m), gstart[str(fn)]))
    d2g = np.empty(d2.N, np.int64)
    for s, n, g0 in seg:
        d2g[s:s + n] = np.arange(g0, g0 + n)
    np.save(G / 't1' / 'd2-global.i64.npy', d2g)
    zero = np.zeros(d2.N, bool); zero[np.load(d2.OUT / 'd2-zero-rows.npy')] = True
    keep = ~zero; steps = {'D2 rows': int(d2.N), 'zero-norm rows (not in D2 fits)': int(zero.sum())}
    pm = np.zeros(NG, bool); pm[prot] = True; pr = np.zeros(NG, bool); pr[prior] = True; iv = np.zeros(NG, bool); iv[invalid] = True
    for name, m in (('invalid-vector quarantine', iv[d2g]), ('prior held-out registries', pr[d2g]), ('protected registry (other registered rows)', pm[d2g]),
                    ('protected component closure (eligibility)', ~eligible[d2g]), ('identity component shared with dev_queries or test_queries', in_q[d2g])):
        steps[name] = int((keep & m).sum()); keep &= ~m
    steps['population'] = int(keep.sum()); rec['t1_removed_in_order'] = steps
    popi = np.flatnonzero(keep).astype(np.uint32); np.save(G / 't1' / 'population-d2.u32.npy', popi)
    # dev queries inside D2's rows (seen by D2's centroid fits)
    pos_of = {int(g): i for i, g in enumerate(dev)}
    inside = np.isin(dev, d2g); np.save(G / 't1' / 'dev-inside-d2.npy', inside); rec['dev_queries_inside_d2_rows'] = int(inside.sum())
    rec['test_queries_inside_d2_rows'] = int(np.isin(test, d2g).sum())
    # tier permutation
    p8 = np.load(bind(RV / 'proj_8m.source_rows.i64.npy')).astype(np.int64)
    g2d = np.full(NG, -1, np.int64); g2d[d2g] = np.arange(d2.N)
    head = g2d[p8]; head = head[head >= 0]; head = head[keep[head]]
    rest = np.setdiff1d(popi.astype(np.int64), head); rest = np.random.default_rng(SEED).permutation(rest)
    tiers = np.concatenate([head, rest]).astype(np.uint32); assert len(tiers) == len(popi) and len(np.unique(tiers)) == len(tiers)
    np.save(G / 't1' / 'tiers-d2.u32.npy', tiers); rec['tier_permutation'] = dict(proj_8m_rows_in_population=int(len(head)), seed=SEED,
        rule='proj_8m rows inside the population in proj_8m order, then numpy default_rng(SEED).permutation of the rest')
    log('t1 population', steps)

    # T2 MiniLM rows: train_2m first, then 4M fresh rows outside every role and outside query / reference components
    roles = {k: np.load(bind(RV / f'{k}.source_rows.i64.npy')).astype(np.int64) for k in ('train_512k', 'train_2m', 'train_4m', 'proj_1m', 'proj_4m', 'proj_8m', 'ref_heldout')}
    roles['dev_queries'] = dev; roles['test_queries'] = test
    inrole = np.zeros(NG, bool)
    for v in roles.values():
        inrole[v] = True
    refc = np.zeros(NG, bool); refc[comp[roles['proj_8m']]] = True; refc[comp[roles['ref_heldout']]] = True
    pool = eligible & ~inrole & ~in_q & ~refc[comp]
    lab = np.load(bind(I / 'source-labels.u8.npy'), mmap_mode='r'); rng = np.random.default_rng(SEED + 6)
    want = {0: 1333334, 1: 1333333, 2: 1333333}; picks = []
    for s, n in want.items():
        cand = np.flatnonzero(pool & (np.asarray(lab) == s)); picks.append(rng.choice(cand, n, replace=False))
    fresh = rng.permutation(np.concatenate(picks)); rows6 = np.concatenate([roles['train_2m'], fresh])
    chk = dict(unique=bool(len(np.unique(rows6)) == len(rows6)), train_2m_first=bool(np.array_equal(rows6[:2000000], roles['train_2m'])),
               fresh_in_any_role=int(inrole[fresh].sum()), fresh_in_query_components=int(in_q[fresh].sum()), fresh_in_reference_components=int(refc[comp[fresh]].sum()),
               fresh_not_eligible=int((~eligible[fresh]).sum()), train_2m_in_query_components=int(in_q[roles['train_2m']].sum()),
               train_2m_in_reference_components=int(refc[comp[roles['train_2m']]].sum()), all_in_t1_population=float(np.isin(rows6, d2g[popi]).mean()),
               fresh_by_source={int(s): int((np.asarray(lab)[fresh] == s).sum()) for s in (0, 1, 2)}, pool_rows=int(pool.sum()))
    out = G / 't2' / 'minilm'; out.mkdir(parents=True, exist_ok=True); np.save(out / 'rows-6m.i64.npy', rows6)
    m = dict(rows=int(len(rows6)), order='train_2m (roles-v5 order) then 4M fresh: per-source default_rng(SEED+6).choice (1/3 each), shuffled together',
             pool='eligible, in no roles-v5 role, not in a dev/test query component, not in a proj_8m/ref_heldout component', checks=chk, seed=SEED + 6, inputs=rec['inputs'])
    (out / 'manifest.json').write_text(json.dumps(m, indent=1)); log('t2 minilm rows', chk)
    assert chk['unique'] and chk['train_2m_first'] and chk['fresh_in_any_role'] == 0 and chk['fresh_in_query_components'] == 0
    rec['seconds'] = time.monotonic() - t0
    (G / 't1' / 'population.json').write_text(json.dumps(rec, indent=1)); print(json.dumps({k: v for k, v in rec.items() if k != 'inputs'}, indent=1))


if __name__ == '__main__':
    main()
