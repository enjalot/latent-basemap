"""R4 preparation: 24 OpenAlex map tasks (3 kinds), scoring keys and materials for two conditions.

Uses development queries (first 4096) and clean references only. Stops at materials: people run it.
"""
import glob, json, sys, time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.manifold import TSNE

from basemap.ruler import score as S
from experiments.ruler_20261109 import r1

R4 = Path('/data2/latent-basemap-research/ruler-20261109/r4')
ARM = 'UC_W2048_D2'
NVIEW = 2000000
NADD = 4000000
OVERVIEW = 100000
LOCAL = 3000
SEED = 20261109
MIN_SHARE = .4


def load():
    q, r = r1.coordinates('openalex', ARM, NADD)
    Qv, qi, qrows, fam = r1.queries('openalex')
    rrows = np.load(r1.UC / 'openalex/roles/reference_clean.rows.u32.npy', mmap_mode='r')[:NADD]
    ql, rl = r1.labels('openalex')
    ctx = dict(np.load(r1.OUT / 'context/openalex/context-2000000.npz'))
    return q, r, Qv, qi, np.asarray(qrows), np.asarray(rrows).astype(np.int64), ql, {k: v[:NADD] for k, v in rl.items()}, ctx


def titles(rows):
    want = np.unique(rows); out = {}
    for f in sorted(glob.glob(r1.META)):
        t = pq.read_table(f, columns=['store_row', 'title'], filters=[('store_row', '>=', r1.MIN_ROW)])
        r = t.column('store_row').to_numpy().astype(np.int64)
        hit = np.flatnonzero(np.isin(r, want))
        if len(hit):
            sub = t.column('title').take(hit).to_pylist()
            out.update(zip(r[hit].tolist(), sub))
    return out


def tsne_local(vectors):
    return TSNE(n_components=2, perplexity=30, init='pca', max_iter=500, random_state=SEED, metric='cosine').fit_transform(np.asarray(vectors, np.float32)).astype(np.float32)


def nearest_local(center, rm, k):
    idx = np.argpartition(np.sum((rm - center) ** 2, axis=1), k)[:k]
    return np.sort(idx)


def prepare():
    t0 = time.monotonic()
    R4.mkdir(parents=True, exist_ok=True); (R4 / 'local').mkdir(exist_ok=True)
    q, r, Qv, qi, qrows, rrows, ql, rl, ctx = load()
    rng = np.random.default_rng(SEED)
    Rv = np.load(r1.NEXT / 'shared/openalex-reference/scratch/canonical.npy', mmap_mode='r')
    field_names = np.load(r1.OUT / 'labels-openalex.npz', allow_pickle=False)['field_names']
    sub_names = np.load(r1.OUT / 'labels-openalex.npz', allow_pickle=False)['subfield_names']
    fields = ql['field']

    tasks = []; key = {}
    # A: five related papers, stratified across labeled fields
    candidates = np.flatnonzero(fields >= 0)
    chosen = []
    for f in rng.permutation(np.unique(fields[candidates])):
        pool = candidates[fields[candidates] == f]
        chosen.append(int(rng.choice(pool)))
        if len(chosen) == 8:
            break
    for i, qi_row in enumerate(chosen):
        center = q[qi_row]
        local = nearest_local(center, r[:NVIEW], LOCAL)
        tasks.append(dict(id=f'A{i+1}', kind='find5', query_row=int(qi_row), center=[float(center[0]), float(center[1])], local=local.tolist(), view=NVIEW))
        top = ctx['top_idx'][qi_row, :1000]
        key[f'A{i+1}'] = dict(query_store_row=int(qrows[qi_row]), query_id=int(qi[qi_row]), topic_label=int(ql['topic'][qi_row]),
                              rule='Score = |clicked ∩ true top-1000 cosine neighbors among the 2M view|/5; secondary: fraction of clicks with the query topic label.',
                              related_positions=top.tolist())
    # B: re-find after 2M more points (targets drawn from the 2M view that keep a distinct location)
    picks = rng.choice(NVIEW, 2000, replace=False)
    dens = np.sum((r[picks][:, None] - r[rng.choice(NVIEW, 2000)][None]) ** 2, axis=2).min(1)
    sparse = picks[np.argsort(dens)[-64:]]
    sel = rng.choice(sparse, 8, replace=False)
    for i, ref in enumerate(sel.tolist()):
        center = r[ref]
        local = nearest_local(center, r[:NADD], LOCAL)
        tasks.append(dict(id=f'B{i+1}', kind='refind', target_position=int(ref), center=[float(center[0]), float(center[1])], local=local.tolist(), view=NADD))
        key[f'B{i+1}'] = dict(target_position=int(ref), target_store_row=int(rrows[ref]), rule='Score 1 if the clicked point is the exact target id, else 0; secondary: rank of the clicked point by map distance to the target.')
    # C: name the boxed region, among 8 subfield options (one is the dominant label of the points in the box)
    bins = 64
    xy = r[:NVIEW]
    lo, hi = xy.min(0), xy.max(0)
    cell = np.floor((xy - lo) / (hi - lo + 1e-9) * bins).astype(np.int32)
    code = cell[:, 0] * bins + cell[:, 1]
    sub = rl['subfield'][:NVIEW]
    cells, inv, counts = np.unique(code, return_inverse=True, return_counts=True)
    overall = Counter(sub[sub >= 0].tolist())
    dense = np.flatnonzero(counts >= 2000)
    order = rng.permutation(dense); found = 0
    for c in order.tolist():
        idx = np.flatnonzero(inv == c)
        lab = sub[idx]; lab = lab[lab >= 0]
        if len(lab) < 1500:
            continue
        counter = Counter(lab.tolist()); top, n = counter.most_common(1)[0]
        if n / len(lab) < MIN_SHARE:
            continue
        rare = {k for k, v in counter.items() if v / len(lab) >= .01}  # distractors must be under 1% of the box
        others = [k for k, _ in overall.most_common(120) if k != top and k not in rare]
        distractors = rng.choice(others, 7, replace=False).tolist()
        options = [int(top)] + [int(d) for d in distractors]
        rng.shuffle(options)
        cx, cy = (cells[c] // bins + .5) / bins * (hi[0] - lo[0]) + lo[0], (cells[c] % bins + .5) / bins * (hi[1] - lo[1]) + lo[1]
        tasks.append(dict(id=f'C{found+1}', kind='name_region', box=[float(lo[0] + cells[c] // bins * (hi[0] - lo[0]) / bins), float(lo[1] + cells[c] % bins * (hi[1] - lo[1]) / bins), float(lo[0] + (cells[c] // bins + 1) * (hi[0] - lo[0]) / bins), float(lo[1] + (cells[c] % bins + 1) * (hi[1] - lo[1]) / bins)],
                          center=[float(cx), float(cy)], local=nearest_local(np.array([cx, cy], np.float32), xy, LOCAL).tolist(), options=[str(sub_names[o]) for o in options], view=NVIEW))
        key[f'C{found+1}'] = dict(dominant_subfield=str(sub_names[top]), dominant_share=float(n / len(lab)), labeled_points=int(len(lab)), rule='Score 1 if the chosen option is the dominant OpenAlex subfield of labeled references in the box (share reported), else 0.')
        found += 1
        if found == 8:
            break
    assert found == 8 and len(tasks) == 24

    # overview sample and titles for hover
    over = np.sort(rng.choice(NVIEW, OVERVIEW, replace=False))
    all_local = np.unique(np.concatenate([np.array(t['local']) for t in tasks]))
    rows = np.unique(np.r_[rrows[np.union1d(over, all_local)], qrows[[t['query_row'] for t in tasks if t['kind'] == 'find5']]])
    assert rows.min() >= r1.MIN_ROW
    print('titles for', len(rows), flush=True)
    ttl = titles(rows)
    print('titles loaded', len(ttl), round(time.monotonic() - t0), flush=True)

    ov = dict(xy=np.round(r[over], 3).tolist(), title=[ttl.get(int(x), '') for x in rrows[over]], positions=over.tolist())
    (R4 / 'overview.json').write_text(json.dumps(ov))
    add = np.sort(rng.choice(np.arange(NVIEW, NADD), 100000, replace=False))
    (R4 / 'overview-added.json').write_text(json.dumps(dict(xy=np.round(r[add], 3).tolist(), positions=add.tolist())))

    for t in tasks:
        loc = np.asarray(t['local'])
        data = dict(id=t['id'], kind=t['kind'], center=t['center'], positions=loc.tolist(), xy=np.round(r[loc], 3).tolist(), title=[ttl.get(int(x), '') for x in rrows[loc]],
                    relayout=np.round(tsne_local(Rv[loc]), 3).tolist())
        for k in ('box', 'options', 'target_position', 'view'):
            if k in t:
                data[k] = t[k]
        if t['kind'] == 'find5':
            data['query_title'] = ttl.get(int(qrows[t['query_row']]), '')
            data['query_xy'] = np.round(q[t['query_row']], 3).tolist()
        if t['kind'] == 'refind':
            data['target_title'] = ttl.get(int(rrows[t['target_position']]), '')
        (R4 / 'local' / f"{t['id']}.json").write_text(json.dumps(data))
        print('task', t['id'], round(time.monotonic() - t0), flush=True)
    (R4 / 'tasks.json').write_text(json.dumps([{k: v for k, v in t.items() if k != 'local'} for t in tasks], indent=1))
    (R4 / 'key.json').write_text(json.dumps(key, indent=1))

    ids = [t['id'] for t in tasks]
    # counterbalanced schedule: each pair of participants swaps condition for each task; order Latin-squared per kind
    n = 12; schedule = []
    for p in range(n):
        order = []
        for kind in 'ABC':
            ks = [i for i in ids if i.startswith(kind)]
            rot = p % len(ks)
            order += ks[rot:] + ks[:rot]
        cond = {t: ('O' if (i + p) % 2 == 0 else 'L') for i, t in enumerate(order)}
        schedule.append(dict(participant=p + 1, order=order, condition=cond))
    (R4 / 'schedule.json').write_text(json.dumps(schedule, indent=1))
    print('prepared', round(time.monotonic() - t0))


if __name__ == '__main__':
    prepare()
