"""Label agreement, similarity tolerance and recall for saved map coordinates.

Generalizes moonshine scripts/review-label-eval.py to any query/reference coordinates,
source rows and truth directory. Score definitions are the review's:

  vote[level]            15-NN majority-vote accuracy, unlabeled references ignored
  agree[level][k]        share of the k nearest labeled references with the query's label
  in_top[frac]           share of the map's 15 nearest inside the query's true top frac of
                         references by cosine similarity
  sim_retention          (mean cos of map 15 - mean cos random) / (true 15 - random)

Queries without a label are excluded from that level. Unlabeled references are excluded
from votes and from the agreement denominator, and counted. Development queries only.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from basemap.coarse.protocol import array_sha256
from basemap.coarse.scoring import METRICS, metric_matrix, score_coordinates

DEV = 4096
LEVELS = ('field', 'subfield', 'topic')
KS = (15, 250, 2000)
FRACS = (('0.1%', 0.001), ('1%', 0.01), ('10%', 0.1))
KMAX = max(KS)


# ------------------------------------------------------------------ truth helpers
def load_truth_dir(folder, n_queries=DEV):
    """A saved mass-15 truth directory restricted to the first development queries."""
    from basemap.coarse.io import sha
    folder = Path(folder)
    meta = json.loads((folder / 'truth.json').read_text())
    for name in ('offsets.i64.npy', 'ids.i64.npy', 'weights.f64.npy', 'eligible-counts.i64.npy', 'source-cutoff.f32.npy'):
        assert sha(folder / name) == meta['files_sha256'][name], name
    o = np.load(folder / 'offsets.i64.npy')[:n_queries + 1]
    return dict(offsets=o, ids=np.load(folder / 'ids.i64.npy')[:o[-1]], weights=np.load(folder / 'weights.f64.npy')[:o[-1]],
                eligible_counts=np.load(folder / 'eligible-counts.i64.npy')[:n_queries], cutoff=np.load(folder / 'source-cutoff.f32.npy')[:n_queries],
                meta={k: meta[k] for k in ('metric', 'tie_policy', 'k')})


def seal_truth(truth, query_ids, reference_ids):
    t = dict(truth)
    t['query_ids_sha256'] = array_sha256(np.asarray(query_ids, np.int64))
    t['reference_ids_set_sha256'] = array_sha256(np.sort(np.asarray(reference_ids, np.int64)))
    return t


def mass_truth_from_sims(sims, ids, k=15):
    """Mass-15 truth for one query from FP32 cosines, same tie policy as the saved truth."""
    p = np.argpartition(-sims, k - 1)[:k]
    cutoff = sims[p].min()
    strict = np.flatnonzero(sims > cutoff)
    tied = np.flatnonzero(sims == cutoff)
    mass = np.r_[np.ones(len(strict)), np.full(len(tied), (k - len(strict)) / len(tied))]
    return ids[np.r_[strict, tied]], mass, cutoff


# ------------------------------------------------------------------ embedding context
def build_context(Q, R, ref_ids, tiers, out, batch=64, threads=None, seed=0):
    """One pass of query-by-reference similarities: neighbors and thresholds per prefix tier."""
    threads = threads or int(os.environ.get("RULER_THREADS", 8))
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = len(tiers); nq = len(Q)
    top_idx = {N: np.empty((nq, KMAX), np.int32) for N in tiers}
    top_sim = {N: np.empty((nq, KMAX), np.float32) for N in tiers}
    thr = {N: np.empty((nq, len(FRACS)), np.float32) for N in tiers}
    rand = {N: np.empty(nq, np.float32) for N in tiers}
    rnd = {N: np.sort(rng.choice(N, 2000, replace=False)) for N in tiers}
    tru = {N: dict(offsets=[0], ids=[], weights=[], cutoff=np.empty(nq, np.float32)) for N in tiers}

    def one(i, s):
        res = {}
        for N in tiers:
            sN = s[:N]
            cs = tuple(int(N * f) - 1 for _, f in FRACS)
            p = np.argpartition(-sN, KMAX - 1)[:KMAX]
            o = p[np.argsort(-sN[p], kind='stable')]
            part = -np.partition(-sN, cs)
            ti, tw, cut = mass_truth_from_sims(sN, ref_ids[:N])
            res[N] = (o.astype(np.int32), sN[o], part[list(cs)], sN[rnd[N]].mean(), ti, tw, cut)
        return i, res

    with ThreadPoolExecutor(threads) as ex:
        for a in range(0, nq, batch):
            S = Q[a:a + batch] @ R.T
            for i, res in ex.map(lambda t: one(t[0], t[1]), [(a + j, S[j]) for j in range(len(S))]):
                for N in tiers:
                    o, v, c, r, ti, tw, cut = res[N]
                    top_idx[N][i] = o; top_sim[N][i] = v; thr[N][i] = c; rand[N][i] = r
                    tru[N]['ids'].append(ti); tru[N]['weights'].append(tw); tru[N]['offsets'].append(tru[N]['offsets'][-1] + len(ti)); tru[N]['cutoff'][i] = cut
            print('context', a + len(S), flush=True)
    for N in tiers:
        np.savez_compressed(out / f'context-{N}.npz', top_idx=top_idx[N], top_sim=top_sim[N], thr=thr[N], rand=rand[N],
                            truth_offsets=np.array(tru[N]['offsets'], np.int64), truth_ids=np.concatenate(tru[N]['ids']).astype(np.int64),
                            truth_weights=np.concatenate(tru[N]['weights']).astype(np.float64), cutoff=tru[N]['cutoff'], random_rows=rnd[N])


def check_context_against_truth(ctx, saved):
    """Fraction of saved truth ids reproduced by the CPU pass, and max mass difference on shared ids."""
    o, ids, w = saved['offsets'], saved['ids'], saved['weights']
    co, cids, cw = ctx['truth_offsets'], ctx['truth_ids'], ctx['truth_weights']
    match = total = 0; dmax = 0.0
    for i in range(len(o) - 1):
        a = dict(zip(ids[o[i]:o[i + 1]].tolist(), w[o[i]:o[i + 1]].tolist()))
        b = dict(zip(cids[co[i]:co[i + 1]].tolist(), cw[co[i]:co[i + 1]].tolist()))
        total += len(a)
        for k, v in a.items():
            if k in b:
                match += 1; dmax = max(dmax, abs(v - b[k]))
    return match / total, dmax


# ------------------------------------------------------------------ map scores
def knn(qm, rm, k=KMAX, workers=None):
    workers = workers or int(os.environ.get("RULER_THREADS", 8))
    tree = cKDTree(np.asarray(rm, np.float64), balanced_tree=False)
    _, idx = tree.query(np.asarray(qm, np.float64), k=k, workers=workers)
    return idx


def per_query_scores(I, ctx, Qv, Rv, ql, rl):
    """I: reference rows nearest first [q, KMAX]. Saves per-query arrays so nothing needs refitting."""
    nq = len(I)
    res = {}
    for lv in rl:
        L = rl[lv]; q = ql[lv]; ok = q >= 0
        nl = L[I[:, :15]]
        pred = np.array([Counter(r[r >= 0].tolist()).most_common(1)[0][0] if (r >= 0).any() else -2 for r in nl], np.int32)
        res[f'vote_{lv}'] = np.where(ok, (pred == q).astype(np.float32), np.nan)
        for k in KS:
            sel = L[I[:, :k]]
            good = (sel >= 0).sum(1); agree = (sel == q[:, None]).sum(1)
            res[f'agree_{lv}_{k}'] = np.where(ok & (good > 0), agree / np.maximum(good, 1), np.nan).astype(np.float32)
    top = I[:, :15]
    sims = np.einsum('qd,qkd->qk', Qv, np.asarray(Rv[top.ravel()]).reshape(nq, 15, -1)).astype(np.float32)
    for i, (name, _) in enumerate(FRACS):
        res[f'in_top_{name}'] = (sims >= ctx['thr'][:, i, None]).mean(1).astype(np.float32)
    true15 = ctx['top_sim'][:, :15].mean(1)
    res['sim_retention'] = ((sims.mean(1) - ctx['rand']) / (true15 - ctx['rand'])).astype(np.float32)
    res['mean_cos15'] = sims.mean(1).astype(np.float32)
    return res


def embedding_scores(ctx, truth, Qv, ql, rl):
    """Ceiling: label scores of the true neighbors, voting with truth masses."""
    res = {}
    o, ids_rows, w = truth['offsets'], truth['positions'], truth['weights']
    for lv in rl:
        L = rl[lv]; q = ql[lv]; ok = q >= 0
        pred = np.empty(len(q), np.int32)
        for i in range(len(q)):
            c = Counter()
            for r, m in zip(L[ids_rows[o[i]:o[i + 1]]].tolist(), w[o[i]:o[i + 1]].tolist()):
                if r >= 0:
                    c[r] += m
            pred[i] = c.most_common(1)[0][0] if c else -2
        res[f'vote_{lv}'] = np.where(ok, (pred == q).astype(np.float32), np.nan)
        for k in KS:
            sel = L[ctx['top_idx'][:, :k]]
            good = (sel >= 0).sum(1); agree = (sel == q[:, None]).sum(1)
            res[f'agree_{lv}_{k}'] = np.where(ok & (good > 0), agree / np.maximum(good, 1), np.nan).astype(np.float32)
    return res


def bootstrap_ratio(a, b, reps=2000, seed=20261109):
    """Paired family bootstrap: interval of mean(a)/mean(b) for rows valid in both. Rows are query families."""
    keep = ~(np.isnan(a) | np.isnan(b)); a, b = a[keep], b[keep]
    n = len(a); rng = np.random.Generator(np.random.PCG64(seed))
    ix = rng.integers(0, n, size=(reps, n))
    ratios = a[ix].mean(1) / b[ix].mean(1)
    return float(a.mean()), float(b.mean()), float(a.mean() / b.mean()), *map(float, np.quantile(ratios, [.025, .975])), int(n)


def score_map(qm, rm, ref_ids, query_ids, truth, ctx, Qv, Rv, ql=None, rl=None):
    """Everything R1 needs for one map and tier: rank metrics, kNN label and tolerance scores."""
    t = seal_truth(truth, query_ids, ref_ids)
    arrays, dispatch = score_coordinates(qm, rm, query_ids, ref_ids, t, allow_float64=np.asarray(qm).dtype == np.float64)
    I = knn(qm, rm)
    res = per_query_scores(I, ctx, Qv, Rv, ql or {}, rl or {})
    res.update({m: metric_matrix(arrays)[:, i].astype(np.float32) for i, m in enumerate(METRICS)})
    return res, I
