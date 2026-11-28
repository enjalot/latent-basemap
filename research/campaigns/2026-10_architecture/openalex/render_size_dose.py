"""Audited dose curves, with matched-size contrasts exported without rescoring."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from size_dose_common import *


def run():
    qualify(False); window = admitted(True); guard(window['deadline_timestamp'], 2)
    summary = read(STUDY/'summary.json'); audit = read(STUDY/'result-audit.json')
    assert audit['status'] == 'passed'
    checked(STUDY/'summary.json', audit['summary_sha256'])
    out = STUDY/'figures-v1'; out.mkdir(exist_ok=False)
    fig, axes = plt.subplots(4, 2, figsize=(11, 13), sharex=True)
    labels = [('250K references · B15', 0), ('2M references · B15', 4),
              ('250K references · B2000', 2), ('2M references · B16000', 7)]
    for column, d in enumerate([2, 3]):
        for row, (label, index) in enumerate(labels):
            ax = axes[row, column]
            for size, color in [(2, '#315c8c'), (12, '#bd632c')]:
                doses = DOSES if size == 2 else [90000, *DOSES]
                means = [summary['means'][key(size, d, dose)][index]*100 for dose in doses]
                ax.plot(np.array(doses)/1000, means, marker='o', color=color, label=f'{size}M training rows')
            ax.set_title(f'{d}D · {label}', fontsize=11)
            ax.grid(alpha=.2); ax.set_ylabel('Source-neighbor recovery (%)')
            if row == 3:
                ax.set_xlabel('Successful optimizer updates (thousands)')
            if row == 0:
                ax.legend(fontsize=9)
    fig.suptitle('Native mapping: sample size at matched update counts', fontsize=15)
    fig.text(.5, .025, 'Development queries only · Separate graph builders and per-point exposure\n'
             'Primary screen uses the registered 90-contrast family; curves show point estimates.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .065, 1, .965))
    for extension in ['png', 'svg']:
        fig.savefig(out/f'matched-size-dose.{extension}', dpi=180)
    plt.close(fig)
    with (out/'contrasts.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['contrast', 'dimension', 'metric', 'difference', 'family95_low', 'family95_high'])
        for row in summary['comparisons']:
            for metric, mean, interval in zip(METRICS, row['difference'], row['family95_intervals']):
                writer.writerow([row['name'], row['dimension'], metric, mean, *interval])
    write_json(out/'plot-data.json', {'means': summary['means'], 'comparisons': summary['comparisons'],
                                    'metrics': METRICS, 'summary_sha256': sha256(STUDY/'summary.json')})
    write_json(out/'complete.json', {'status': 'complete', 'created_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'audit_sha256': sha256(STUDY/'result-audit.json'),
        'worker_sha256': sha256(Path(__file__)), 'files': {p.name: sha256(p) for p in out.iterdir()},
        'manual_visual_review_pending': True, 'final_test_queries_used': False})


if __name__ == '__main__':
    run()
