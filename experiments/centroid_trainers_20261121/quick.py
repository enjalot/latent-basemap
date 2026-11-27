"""quick look: per (space, k, tag): median train s, QE (mean cos, unit) mean over seeds, partition recall@16 asis, largest/mean asis"""
import json, glob, statistics as st, sys
from collections import defaultdict
O = '/data2/latent-basemap-research/centroid-trainers-20261121'
T = defaultdict(list)
for l in open(f'{O}/timing2.jsonl'):
    r = json.loads(l)
    if r['valid'] and r.get('train_wall_s') is not None:
        T[(r['space'], r['k'], r['tag'])].append(r['train_wall_s'])
E = defaultdict(list)
for p in glob.glob(f'{O}/cents/*/k*/*.s*/eval2.json'):
    parts = p.split('/'); s = parts[-4]; k = int(parts[-3][1:]); tag, seed = parts[-2].rsplit('.s', 1)
    if not seed.isdigit(): continue
    E[(s, k, tag)].append(json.load(open(p)))
sp, kk = sys.argv[1], int(sys.argv[2])
rows = []
for key in sorted(set(T) | set(E)):
    if key[0] != sp or key[1] != kk: continue
    t = T.get(key, []); e = E.get(key, [])
    qe = [x['qe_mean_cos_unit'] for x in e]; pr = [x['part_recall10_asis']['16'] for x in e]
    ba = [x['balance_asis']['largest_over_mean'] for x in e if 'balance_asis' in x]; gi = [x['balance_asis']['gini'] for x in e if 'balance_asis' in x]
    rows.append((st.median(t) if t else float('nan'), key[2], len(t), st.mean(qe) if qe else float('nan'), (max(qe) - min(qe)) if len(qe) > 1 else 0, st.mean(pr) if pr else float('nan'), st.mean(ba) if ba else float('nan'), st.mean(gi) if gi else float('nan')))
print(f'{"tag":14} {"n":>2} {"wall_s":>8} {"QEcos":>7} {"QEspr":>6} {"pr16":>6} {"L/mean":>6} {"gini":>5}')
for w, tag, n, q, qs, pr, ba, gi in sorted(rows):
    print(f'{tag:14} {n:2d} {w:8.2f} {q:7.4f} {qs:6.4f} {pr:6.3f} {ba:6.2f} {gi:5.3f}')
