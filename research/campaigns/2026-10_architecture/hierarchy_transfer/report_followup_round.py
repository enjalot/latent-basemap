"""Export completed frame, assembly, context, and retained-baseline comparisons."""
import collections
import csv
import os
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard


def walk_witnesses(value):
    if isinstance(value, dict):
        if 'max_recall_difference' in value:
            assert value['max_recall_difference'] <= 1e-13
        for item in value.values():
            walk_witnesses(item)
    elif isinstance(value, list):
        for item in value:
            walk_witnesses(item)


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'followup-round-report-intent-v1.json')
    write(out/'intent.json', intent)
    records, rows, bindings, groups = {}, [], {}, collections.defaultdict(list)
    sizes = {'frame-evaluation-v1': 24, 'local-assembly-v1': 24,
             'context-evaluation-v1': 8, 'incumbent-evaluation-v3': 36}
    seeds = {'frame-evaluation-v1': 202610181720, 'local-assembly-v1': 202610182040,
             'context-evaluation-v1': 202610181710, 'incumbent-evaluation-v3': 202610181810}
    for stage in intent['sources']:
        guard()
        root = H/stage
        terminal = read(root/'terminal.json')
        assert terminal['status'] == 'complete'
        assert sha(root/'summary.json') == terminal['summary_sha256']
        bindings[str(root/'terminal.json')] = sha(root/'terminal.json')
        summary = read(root/'summary.json')
        assert len(summary['cases']) == (2 if stage.startswith('incumbent') else 16)
        for item in summary['cases']:
            name, d = item.get('name', 'openalex'), item['dimension']
            key = f'{name}-{d}d'
            path = root/key/'complete.json'
            assert sha(path) == item['receipt_sha256']
            r = read(path)
            inference = r.get('inference', r)
            bootstrap = inference['bootstrap']
            assert bootstrap['draws'] == 20000 and bootstrap['seed'] == seeds[stage]
            assert bootstrap['family_size'] == sizes[stage] == len(inference['contrasts'])
            assert bootstrap['independent_scalar_max_error'] < 2e-13
            assert sha(H/'evaluation-panels-v1'/name/'complete.json') == inference['role_receipt_sha256']
            boundary = H/'static-evaluation-v2'/key/'query-boundary.bool.npy'
            assert sha(boundary) == inference['boundary_sha256']
            assert sha(path.parent/'paired-bootstrap-delta.f64.npy') == inference['bootstrap_sha256']
            for filename, digest in r['files'].items():
                assert sha(path.parent/filename) == digest
            for field in ['controls', 'input_receipts', 'candidate_coordinate_bindings']:
                for filename, digest in r.get(field, {}).items():
                    assert sha(Path(filename)) == digest
            walk_witnesses(r)
            bindings[str(path)] = sha(path)
            records[(stage, key)] = r
            for c in inference['contrasts']:
                lo, hi = c['conditional_family_adjusted95_interval']
                sign = 'positive' if lo > 2e-13 else 'negative' if hi < -2e-13 else 'crosses_zero'
                group = (stage, c['candidate'], c['control'], c['budget'])
                groups[group].append({'case': key, **c, 'interval_sign': sign})
                rows.append([stage, name, d, c['candidate'], c['control'], c['budget'],
                             100*c['delta'], 100*lo, 100*hi, sizes[stage], sign])
    with (out/'fixed-followup-contrasts.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['study', 'representation', 'dimension', 'candidate', 'control', 'map_budget',
                         'delta_pp', 'CI_low_pp', 'CI_high_pp', 'conditional_family_size', 'interval_sign'])
        writer.writerows(rows)
    summaries = []
    for (stage, candidate, control, budget), values in groups.items():
        summaries.append({'study': stage, 'candidate': candidate, 'control': control, 'budget': budget,
                          'cases': len(values), 'interval_sign_counts': dict(collections.Counter(v['interval_sign'] for v in values)),
                          'mean_delta_pp_range': [100*min(v['delta'] for v in values), 100*max(v['delta'] for v in values)],
                          'case_results': values})
    panels = read(H/'context-zoom-intent-v1.json')['panels']
    labels = ['MONET / CLIP', 'MONET / DINO', 'OpenAlex / DenseOn', 'Fineweb / Jina',
              'Pile / Jina', 'Wikipedia / MiniLM', 'Paired Fineweb / Jina', 'Paired Fineweb / Qwen']
    titles = ['Source-edge frame shifts: B15 vs stitched', 'Overlap frame shifts: B15 vs stitched',
              'Place locally, then assemble: B15 vs flat250', 'Place locally, then assemble: B2,000 vs flat250',
              'Extra targeted view: B15 vs exclusive view', 'Extra targeted view: B250 vs exclusive view']
    with threadpool_limits(limits=2):
        plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
        fig, axes = plt.subplots(3, 2, figsize=(15, 13), sharey=True)
        for ax, specification, title in zip(axes.ravel(), intent['figure_panels'], titles):
            stage, candidate, control, budget = specification
            for d, offset, color, marker in [(2, -.13, '#2271b2', 'o'), (3, .13, '#d55e00', 's')]:
                xs, lows, highs = [], [], []
                for name in panels:
                    r = records[(stage, f'{name}-{d}d')]
                    c = next(c for c in r['inference']['contrasts'] if
                             (c['candidate'], c['control'], c['budget']) == (candidate, control, budget))
                    lo, hi = c['conditional_family_adjusted95_interval']
                    xs.append(100*c['delta']); lows.append(100*(c['delta']-lo)); highs.append(100*(hi-c['delta']))
                ax.errorbar(xs, np.arange(8)+offset, xerr=np.asarray([lows, highs]), fmt=marker,
                            color=color, capsize=3, markersize=5, label=f'{d}D')
            ax.axvline(0, color='#888888', linewidth=1)
            ax.set_title(title)
            ax.set_xlabel('Change in top-15 source recall (percentage points)')
            ax.grid(axis='x', alpha=.2)
            ax.set_yticks(np.arange(8), labels)
        axes[0, 0].invert_yaxis()
        axes[0, 1].legend(frameon=False, loc='lower right')
        fig.suptitle('Local placement helps tight neighborhoods; extra context has a budget tradeoff', fontsize=15)
        fig.text(.01, .014, '2,048 query families; 262,144 references; fixed 65K training support. All omitted global source neighbors count as misses.\n'
                 '20,000 paired resamples; 24-contrast family for frame/assembly, 8 for context, separately per representation and dimension.\n'
                 'Development evidence, conditional on maps and reference roles. Paired models share corpus identities; zero-crossing intervals do not establish equivalence.', fontsize=8)
        fig.tight_layout(rect=(0, .065, 1, .96))
        fig.savefig(out/'fixed-followup-mechanisms.png', dpi=160)
        fig.savefig(out/'fixed-followup-mechanisms.svg')
        plt.close(fig)
    retained = {}
    for d in [2, 3]:
        r = records[('incumbent-evaluation-v3', f'openalex-{d}d')]
        assert r['references'] == 217782 and r['queries'] == 2048
        assert r['old_fine_scores_and_coverage_replay_bitexact']
        retained[f'{d}d'] = {'references': r['references'], 'queries': r['queries'],
                             'retained_means': r['incumbent_means'], 'candidate_means': r['candidate_means'],
                             'scope': r['comparison_scope']}
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
                              'groups': summaries, 'retained_openalex': retained, 'bindings': bindings,
                              'sign_resolution': 2e-13, 'case_count': len(records), 'contrast_count': len(rows),
                              'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
                              'scope': 'Fixed comparisons exported without new inference. Retained OpenAlex benchmark uses the common training-disjoint reference intersection and unequal training cost.'})


if __name__ == '__main__':
    run()
