"""Repair narrow-figure scope captions without changing results or inference."""
import argparse
import csv
import os
from pathlib import Path
from threadpoolctl import threadpool_limits
from common import H, now, read, sha, write
from report_policy_comparisons import CONFIG, specification, plots


def run(group, report):
    out, source = Path(os.environ['TRANSFER_OUT']), H/report
    terminal = read(source/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['summary_sha256'] == sha(source/'summary.json')
    r = read(source/'summary.json')
    special = group in ['hierarchy_wide_extension', 'backbone_wide_blend']
    if special:
        if group == 'hierarchy_wide_extension':
            from hierarchy_wide_math import PREFIX, INTENT, CORE, SEED, columns
            CONFIG[group] = (PREFIX+'evaluation-v2', INTENT, 20, SEED)
            assert r['cases'] == 8 and r['contrasts'] == 160
        else:
            from backbone_wide_blend import PREFIX, INTENT, SEED, columns
            CONFIG[group] = (PREFIX+'evaluation-v1', INTENT, 56, SEED)
            assert r['cases'] == 8 and r['contrasts'] == 448
        count = r['contrasts']
        bindings = read(source/'bindings.json')
        assert sha(source/'bindings.json') == r['bindings_sha256']
    else:
        assert r['group'] == group
        count, bindings = r['contrast_count'], r['bindings']
    path = source/'all-fixed-contrasts.csv'
    assert sha(path) == r['files'][path.name]
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == count
    for row in rows:
        for field in ['dimension', 'budget']:
            row[field] = int(row[field])
        for field in ['delta_pp', 'CI_low_pp', 'CI_high_pp']:
            row[field] = float(row[field])
    intent_path = H/CONFIG[group][1]
    assert bindings[str(intent_path)] == sha(intent_path)
    intent = read(intent_path)
    panels = CORE if group == 'hierarchy_wide_extension' else intent['panels']
    specs = columns() if special else specification(group, intent)
    figures = plots(out, group, panels, specs, rows, 1048576)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'group': group,
        'source_report_sha256': sha(source/'summary.json'), 'source_csv_sha256': sha(path),
        'source_report': str(source), 'contrast_rows': len(rows), 'figures': figures,
        'canvas_title_footer_and_legend_assertions': True,
        'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.png', '.svg']},
        'scope': 'Display-only successor. Original reports, score arrays, intervals and failed clipped captions retained; no scientific changes.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--group', required=True)
    p.add_argument('--report', required=True)
    a = p.parse_args()
    with threadpool_limits(limits=1):
        run(a.group, a.report)
