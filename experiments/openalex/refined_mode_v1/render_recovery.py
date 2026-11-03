"""Render the completed audited scores with the reported metric budgets."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C / 'refined-mode-v1'
OUT = STUDY / 'render-recovery-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    started = time.monotonic()
    assert not OUT.exists()
    summary = json.loads((STUDY / 'summary.json').read_text())
    audit = json.loads((STUDY / 'result-audit.json').read_text())
    failure = json.loads((STUDY / 'failure.json').read_text())
    launch = json.loads((STUDY / 'launch.json').read_text())
    assert not Path('/proc', str(launch['pid'])).exists()
    assert audit['status'] == 'passed' and audit['summary_sha256'] == sha(STUDY / 'summary.json')
    assert audit['all54_contrasts_and4_primary_control_screens_replayed']
    assert 'render(means, comparisons)' in failure['traceback'] and 'shapes (8,) and (3,)' in failure['traceback']
    assert sha(STUDY / 'paired-query-differences.f64.npy') == summary['paired_query_sha256']
    assert sha(STUDY / 'bootstrap-differences.f64.npy') == summary['bootstrap_sha256']
    OUT.mkdir()
    columns = {'original250k': [0, 1, 2], 'density2m': [4, 5, 6, 7]}
    reported_budgets = {'original250k': [15, 250, 2000], 'density2m': [15, 250, 2000, 16000]}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for di, dimension in enumerate([2, 3]):
        for pi, panel in enumerate(columns):
            ax = axes[di, pi]
            for case, label, color in [('direct', 'Native 300K', '#666666'),
                    ('incumbent', 'Retained bounded affine', '#137a8b'),
                    ('uncapped', 'Refined mode (uncapped control)', '#bb9c6c'),
                    ('cap5', 'Refined mode + cap5', '#c45031')]:
                values = np.asarray(summary['means'][str(dimension)][case])[columns[panel]] * 100
                ax.plot(reported_budgets[panel], values, 'o-', label=label, color=color)
            ax.set(xscale='log', ylim=(0, 100), xlabel='Map neighbors inspected',
                   ylabel='Source top-15 recovered (%)', title=f'{dimension}D · {panel}')
            ax.set_xticks(reported_budgets[panel], [f'{b:,}' for b in reported_budgets[panel]])
            ax.grid(alpha=.2)
            ax.legend(fontsize=8, loc='upper left')
    fig.suptitle('Refined mode improves tight recall but fails broader retention')
    fig.text(.5, .018, 'Same 5K reused development queries; 2D50 / 3D200 anchors. Both cap5 candidates fail the registered screens.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .96))
    for ext in ['png', 'svg']:
        fig.savefig(OUT / f'recovery.{ext}', dpi=160)
    plt.close(fig)
    record = {'status': 'complete_and_audited_with_render_recovery',
        'completed_utc': datetime.now(timezone.utc).isoformat(),
        'summary_sha256': sha(STUDY / 'summary.json'), 'audit_sha256': sha(STUDY / 'result-audit.json'),
        'original_failure_sha256': sha(STUDY / 'failure.json'), 'original_worker_exited': True,
        'science_rerun': False, 'scientific_settings_or_outputs_changed': False,
        'rendering_fix': 'Original panel has eight raw scoring budgets but the reported metric vector uses only15/250/2000; plot those three explicitly.',
        'seconds_from_original_launch_to_render_failure': (datetime.fromisoformat(failure['utc']) - datetime.fromisoformat(launch['started_utc'])).total_seconds(),
        'recovery_seconds': time.monotonic() - started, 'renderer_sha256': sha(Path(__file__)),
        'figures_sha256': {ext: sha(OUT / f'recovery.{ext}') for ext in ['png', 'svg']},
        'stored_bytes': sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file()),
        'final_test_queries_used': False, 'GPU_used': False, 'new_fits': 0}
    assert record['stored_bytes'] < .5 * 2**30
    (OUT / 'terminal.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))


if __name__ == '__main__':
    run()
