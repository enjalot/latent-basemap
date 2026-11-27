"""Render the audited native-initialization t-SNE comparison and export its intervals."""
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
D = C/'native-init-tsne-2m-v1'
OUT = D/'figures-v1'
PANELS = {'original250k': [15, 30, 50, 100, 250, 500, 1000, 2000],
          'density2m': [15, 250, 2000, 16000]}
METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    started = time.monotonic()
    execution = read(D/'figure-execution.json')
    manifest = Path(__file__).with_name('manifest.json')
    assert sha(manifest) == execution['manifest_sha256']
    for name, digest in read(manifest).items():
        assert sha(manifest.parent/name) == digest
    bindings = {str(D/'figure-execution.json'): sha(D/'figure-execution.json')}
    for name, digest in execution['input_sha256'].items():
        assert sha(Path(name)) == digest
        bindings[name] = digest
    result, audit, terminal = [read(D/name) for name in ['summary.json', 'result-audit.json', 'terminal.json']]
    assert result['status'] == terminal['status'] == 'complete' and terminal['all_children_exited']
    assert audit['status'] == 'passed' and audit['summary_sha256'] == sha(D/'summary.json')
    assert audit['screen_pass_count'] == 0 and audit['all_registered_snapshots_available']
    assert result['registered_family_size'] == 54 and not result['final_test_queries_used']
    assert read(D/'audit-terminal.json')['audit_sha256'] == sha(D/'result-audit.json')
    assert [row['iterations'] for row in result['candidates']] == [750, 1250, 2250]
    assert not OUT.exists()
    plots = {}
    for candidate in result['candidates']:
        iteration = candidate['iterations']
        for panel, budgets in PANELS.items():
            data = {}
            for method in ['direct', 'pca', 'native']:
                folder = (C/'native-local-cap-v1/control-2d' if method == 'direct'
                          else D/f'scores/{method}-i{iteration:05d}')/panel
                record = read(folder/'score.json')
                assert record['status'] == 'complete' and not record['final_test_queries_used']
                assert record['budgets'] == budgets
                assert sha(folder/'recall.f64.npy') == record['recall_sha256']
                values = np.load(folder/'recall.f64.npy')
                assert values.shape == (5000, len(budgets)) and np.isfinite(values).all()
                mean = values.mean(axis=0)
                np.testing.assert_allclose(mean, record['recall'], atol=1e-14, rtol=0)
                if method == 'native':
                    assert sha(folder/'score.json') == candidate['score_sha256'][panel]
                    np.testing.assert_allclose(mean, candidate['recall'][panel], atol=1e-14, rtol=0)
                bindings[str(folder/'score.json')] = sha(folder/'score.json')
                bindings[str(folder/'recall.f64.npy')] = record['recall_sha256']
                data[method] = mean.tolist()
            for control, method in [('direct300K', 'direct'), ('same_iterations_PCA', 'pca')]:
                indices = [0, 2] if panel == 'original250k' else [4, 7]
                np.testing.assert_allclose(np.asarray(data['native'])[[0, -1]]-np.asarray(data[method])[[0, -1]],
                                           np.asarray(candidate['comparisons'][control]['difference'])[indices],
                                           atol=1e-13, rtol=0)
            plots[f'{iteration}-{panel}'] = {'budgets': budgets, **data}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.subplots_adjust(left=.065, right=.98, top=.83, bottom=.22, wspace=.23, hspace=.37)
    fig.suptitle('Native initialization fails the broader-recovery screen', x=.065, y=.97, ha='left', fontsize=18)
    fig.text(.065, .922, '2D t-SNE · same 2M training anchors and p100 affinities · same 5K development queries', fontsize=11)
    fig.text(.065, .884, 'Neural geometry is rescaled to first-axis standard deviation 1e-4, then follows the same 250-step early-exaggeration schedule.', fontsize=10)
    for row, (panel, budgets) in enumerate(PANELS.items()):
        for col, iteration in enumerate([750, 1250, 2250]):
            ax = axes[row, col]
            data = plots[f'{iteration}-{panel}']
            for method, label, color, style, marker in [
                    ('direct', 'Direct neural map, 300K', '#414b53', '--', None),
                    ('pca', 'PCA-initialized t-SNE', '#3977a8', '-', 'o'),
                    ('native', 'Neural-initialized t-SNE', '#b4618b', '-', '^')]:
                assert max(data[method]) < .85
                ax.plot(budgets, np.asarray(data[method])*100, color=color, linestyle=style,
                        marker=marker, markersize=4, linewidth=1.5, label=label,
                        markerfacecolor='white' if method == 'native' else color)
            ax.set_title(f'{iteration:,} iterations · '+('250K refs' if row == 0 else '2M refs'), loc='left')
            ax.set_xscale('log')
            ticks = [15, 250, 2000] if row == 0 else budgets
            ax.set_xticks(ticks, [f'{v:,}' for v in ticks])
            ax.set_ylim(0, 85)
            ax.grid(axis='y', alpha=.2)
            ax.set_xlabel('Map candidates inspected')
            if col == 0:
                ax.set_ylabel('Source-neighbor recall (%)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower left', bbox_to_anchor=(.06, .126), ncols=3, frameon=False)
    final = result['candidates'][-1]
    pca = np.asarray(final['comparisons']['same_iterations_PCA']['difference'])*100
    direct = np.asarray(final['comparisons']['direct300K']['difference'])*100
    ci = np.asarray(final['comparisons']['same_iterations_PCA']['family95_intervals'])
    assert all(ci[i, 0] <= 0 <= ci[i, 1] for i in [0, 2, 4, 7])
    fig.text(.065, .103, f'At 2,250: widest-budget loss vs direct = {direct[2]:.2f} / {direct[7]:.2f} pp (250K / 2M references).', fontsize=10)
    fig.text(.065, .077, f'Vs PCA: tight changes {pca[0]:+.3f} / {pca[4]:+.3f} pp; widest changes {pca[2]:+.3f} / {pca[7]:+.3f} pp. All four adjusted intervals include zero.', fontsize=9)
    fig.text(.065, .050, 'The three snapshots fail the registered screen. Intervals: 50K paired-query draws, Bonferroni family of 54; see the accompanying CSV.', fontsize=9)
    fig.text(.065, .025, 'One fitted initialization; reused adaptive development, not equivalence or seed replication. Final tests remain sealed.', fontsize=9)
    OUT.mkdir()
    for extension in ['png', 'svg']:
        fig.savefig(OUT/f'native-initialization-recall.{extension}', dpi=160, facecolor='white')
    plt.close(fig)
    with (OUT/'comparisons.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['iterations', 'control', 'metric', 'difference_fraction', 'family95_lower', 'family95_upper'])
        for candidate in result['candidates']:
            for control, contrast in candidate['comparisons'].items():
                for index, metric in enumerate(METRICS):
                    writer.writerow([candidate['iterations'], control, metric, contrast['difference'][index],
                                     *contrast['family95_intervals'][index]])
    (OUT/'plot-data.json').write_text(json.dumps({'plots': plots, 'input_sha256': bindings}, indent=2)+'\n')
    complete = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'seconds': time.monotonic()-started, 'input_sha256': bindings,
                'output_sha256': {p.name: sha(p) for p in sorted(OUT.iterdir())},
                'worker_sha256': sha(Path(__file__)), 'manual_visual_review_pending': True,
                'new_quality_scores_computed': False, 'final_test_queries_used': False}
    (OUT/'complete.json').write_text(json.dumps(complete, indent=2)+'\n')
    print(OUT/'native-initialization-recall.png', flush=True)


if __name__ == '__main__':
    run()
