"""Tables from the records (system python): timing.jsonl (valid runs only), cents/*/eval.json, search/*.json, maps/*/score.json.

  report.py tables      -> OUT/tables.md (one table per space and centroid count) and OUT/summary.json
  report.py ledgers     -> GPU / CPU / disk totals against the ceilings
"""
import json, statistics as st, subprocess, sys
from collections import defaultdict
from pathlib import Path

OUT = Path('/data2/latent-basemap-research/centroid-trainers-20261121')
NAMES = {'lhrel': 'L-h (pylance 14.0.3)', 'lh': 'L-h', 'lhr': 'L-hr (refine 2)', 'lflat': 'L-flat', 'lem': 'L-em (PR #11300)', 'fem': 'F-em', 'oemp': 'O-emp', 'ogpu': 'O-gpu (GPU)'}


def timings():
    T = defaultdict(list)
    for l in (OUT / 'timing2.jsonl').read_text().splitlines():
        r = json.loads(l)
        if r.get('valid') and r.get('train_wall_s') is not None:
            T[(r['space'], r['k'], r['tag'])].append(r)
    return T


def evals():
    E = defaultdict(dict)
    for p in (OUT / 'cents').glob('*/k*/*.s*/eval2.json'):
        s = p.parts[-4]; k = int(p.parts[-3][1:]); tag, seed = p.parent.name.rsplit('.s', 1)
        if not seed.isdigit():
            continue
        r = json.loads(p.read_text())
        if (p.parent / 'eval2-mean.json').exists():
            r['mean'] = json.loads((p.parent / 'eval2-mean.json').read_text())
        E[(s, k, tag)][int(seed)] = r
    return E


def search():
    S = {}
    for p in (OUT / 'search').glob('*/k*/*.json'):
        r = json.loads(p.read_text())
        if 'results' not in r:
            continue
        S[(r['space'], r['k'], r['tag'], r['variant'])] = {(x['mode'], x['nprobes']): x for x in r['results']}
    return S


def mapsc():
    M = defaultdict(list)
    for p in (OUT / 'maps').glob('*/*/score.json'):
        r = json.loads(p.read_text()); tag = r['map'].rsplit('.u', 1)[0]; M[(r['space'], tag)].append(r)
    return M


def fmt(x, d=1):
    return '' if x is None else (f'{x:.{d}f}' if isinstance(x, (int, float)) else str(x))


ORDER = ['lhrel', 'lh', 'lh-b0', 'lh-x', 'lhr', 'lhr-b0', 'lhr-x', 'lhr-r1', 'lhr-r5', 'lflat', 'lflat-x', 'lem', 'lem-e1', 'lem-e2', 'lem-e3', 'fem', 'fem-e1', 'fem-e2', 'fem-e3',
         'fem-l2', 'fem-l2-e1', 'fem-l2-e3', 'oemp', 'oemp-e1', 'oemp-e2', 'oemp-e5', 'ogpu']


def tables():
    T, E, S, M = timings(), evals(), search(), mapsc(); lines = []; summ = []
    keys = sorted({(s, k) for s, k, _ in list(T) + list(E)}, key=lambda x: (['wiki', 'monet', 'm128'].index(x[0]), x[1]))
    for s, k in keys:
        lines += [f'\n### {s}, {k:,} centroids\n',
                  '| Arm | runs | train s median (min to max) | CPU core-s | anon GiB | QE cos (unit) | QE sq. dist (as returned) | largest / mean, empty, Gini (as returned) | part. recall@10 np16 / np64 | Lance R@10 np16 / np64 (limit 10, refine 20) | map 15 / 100 / 400 / 2,000 / 10,000 (UMAP seeds) |',
                  '| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |']
        tags = sorted({t for (a, b, t) in list(T) + list(E) if (a, b) == (s, k)}, key=lambda t: (ORDER.index(t) if t in ORDER else 99, t))
        for t in tags:
            runs = T.get((s, k, t), []); w = [r['train_wall_s'] for r in runs]; cpu = [r['train_cpu_s'] for r in runs if r.get('train_cpu_s')]
            ev = E.get((s, k, t), {}); qe = [v['qe_mean_cos_unit'] for v in ev.values()]; l2 = [v['qe_mean_sqdist_asis'] for v in ev.values()]; e0 = ev.get(0, {})
            ba = e0.get('balance_asis'); pr = e0.get('part_recall10_asis', {})
            sr = S.get((s, k, t, 'asis')); srm = S.get((s, k, t, 'mean'))
            lr = (f"{sr[('k10_refine20', 16)]['recall10']:.3f} / {sr[('k10_refine20', 64)]['recall10']:.3f}" if sr else '') + (f" (mean: {srm[('k10_refine20', 16)]['recall10']:.3f} / {srm[('k10_refine20', 64)]['recall10']:.3f})" if srm else '')
            ms = M.get((s, t), []); mtxt = ''
            if ms:
                mtxt = ' / '.join(f"{st.mean(m[f'wide{x}'] for m in ms):.1f}" for x in (15, 100, 400, 2000, 10000)) + f" ({len(ms)}; spread at 15 {max(m['wide15'] for m in ms) - min(m['wide15'] for m in ms):.1f})"
            row = dict(space=s, k=k, tag=t, runs=len(w), train_s_median=st.median(w) if w else None, train_s_min=min(w) if w else None, train_s_max=max(w) if w else None,
                       cpu_s_median=st.median(cpu) if cpu else None, anon_gib=max([r.get('peak_tree_rss_anon_gib') or 0 for r in runs] or [0]) or None,
                       qe=st.mean(qe) if qe else None, qe_min=min(qe) if qe else None, qe_max=max(qe) if qe else None, qe_l2=st.mean(l2) if l2 else None,
                       balance_asis=ba, balance_unit=e0.get('balance_unit'), part_recall_asis=pr, part_recall_unit=e0.get('part_recall10_unit'),
                       lance=({f'{a}_np{b}': v['recall10'] for (a, b), v in sr.items()} if sr else None), lance_mean=({f'{a}_np{b}': v['recall10'] for (a, b), v in srm.items()} if srm else None),
                       maps=[{x: m[x] for x in m if x not in ('cost',)} for m in ms] or None, flags=sorted({r.get('flag') for r in runs if r.get('flag')}) or None)
            summ.append(row)
            lines.append(f"| {t} | {len(w)} | {fmt(row['train_s_median'], 2)} ({fmt(row['train_s_min'], 2)} to {fmt(row['train_s_max'], 2)}) | {fmt(row['cpu_s_median'], 0)} | {fmt(row['anon_gib'], 1)} | "
                         f"{fmt(row['qe'], 4)} | {fmt(row['qe_l2'], 4)} | {(fmt(ba['largest_over_mean'], 1) + ', ' + str(ba['empty']) + ', ' + fmt(ba['gini'], 3)) if ba else ''} | "
                         f"{(fmt(pr.get('16'), 3) + ' / ' + fmt(pr.get('64'), 3)) if pr and pr.get('16') == pr.get('16') else ''} | {lr} | {mtxt} |")
    (OUT / 'tables.md').write_text('\n'.join(lines) + '\n'); (OUT / 'summary.json').write_text(json.dumps(summ, indent=1)); print('\n'.join(lines))


def _secs(txt):
    import re
    t = 0.0
    for v, u in re.findall(r'([\d.]+)(h|min|ms|s)', txt):
        t += float(v) * {'h': 3600, 'min': 60, 's': 1, 'ms': 0.001}[u]
    return t


def ledgers():
    """GPU: lease-held stage hours (gpu-ledger.jsonl, failures included). CPU: systemd's 'Consumed ... CPU time' for every
    finished trainers-* unit (journal), plus the live units' CPUUsageNSec. Disk: the output folder."""
    import re
    g = sum(json.loads(l)['gpu_stage_h'] for l in (OUT / 'gpu-ledger.jsonl').read_text().splitlines()) if (OUT / 'gpu-ledger.jsonl').exists() else 0
    mg = OUT / 'lm-mirror' / 'gpu-ledger.md'          # the Lance run's reused code (N1x) writes its own ledger in the mirror
    if mg.exists():
        g += sum(float(l.split('|')[3]) for l in mg.read_text().splitlines() if l.startswith('|'))
    j = subprocess.run(['journalctl', '--user', '--since', '2026-11-21 13:50', '--no-pager', '-o', 'cat'], capture_output=True, text=True).stdout
    units = {}
    for line in j.splitlines():
        m = re.match(r'(trainers-[\w.-]+)\.service: Consumed (.+?) CPU time', line)
        if m:
            units.setdefault(m.group(1), []).append(_secs(m.group(2)))
    done = sum(sum(v) for v in units.values()) / 3600
    live = subprocess.run(['bash', '-c', "systemctl --user list-units 'trainers-*' --no-legend --plain | awk '{print $1}'"], capture_output=True, text=True).stdout.split(); lc = 0.0
    for u in live:
        r = subprocess.run(['systemctl', '--user', 'show', u, '-p', 'CPUUsageNSec', '--value'], capture_output=True, text=True).stdout.strip(); lc += int(r) / 3.6e12 if r.isdigit() else 0
    du = int(subprocess.run(['du', '-sb', str(OUT)], capture_output=True, text=True).stdout.split()[0])
    rec = dict(gpu_stage_h=round(g, 3), cpu_core_h_finished_units=round(done, 2), cpu_core_h_live_units=round(lc, 2), output_gib=round(du / 2**30, 2), finished_units={k: round(sum(v) / 3600, 3) for k, v in units.items()}, live=live)
    (OUT / 'ledgers.json').write_text(json.dumps(rec, indent=1)); print(json.dumps({k: v for k, v in rec.items() if k != 'finished_units'}, indent=1))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
