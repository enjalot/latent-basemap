"""Audited recovery curves for short t-SNE refinement and movement transfer."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from refinement_3d_score_common import *


def run():
    qualify(False); guard(window()['deadline_timestamp'], 2)
    summary = read(STUDY/'summary.json'); audit = read(STUDY/'result-audit.json')
    assert audit['status'] == 'passed'; checked(STUDY/'summary.json', audit['summary_sha256'])
    out = STUDY/'figures-v1'; out.mkdir(exist_ok=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for column, capped in enumerate([False, True]):
        for row, (panel, budgets) in enumerate([('original250k', [15, 30, 50, 100, 250, 500, 1000, 2000]),
                                               ('density2m', [15, 250, 2000, 16000])]):
            ax = axes[row, column]
            original = read(C/'native-local-cap-v1/control-3d'/panel/'score.json')
            ax.plot(budgets, np.array(original['recall'])*100, color='#555555', marker='o', label='Direct native300K')
            best = read(BEST/panel/'score.json')
            ax.plot(budgets, np.array(best['recall'])*100, color='#17856c', linestyle='--', label='Learned-logit + cap2 control')
            for color, iteration in zip(['#80a4bd', '#347aa5', '#153e63'], MILESTONES):
                score = read(STUDY/'scores'/case_name(iteration, capped)/panel/'score.json')
                ax.plot(budgets, np.array(score['recall'])*100, color=color, marker='o', label=f'{iteration} refinement updates')
            ax.set_xscale('log'); ax.set_ylim(0, 100); ax.set_xticks(budgets, [str(b) for b in budgets], rotation=35)
            ax.grid(alpha=.2); ax.set_xlabel('Map-neighbor budget'); ax.set_ylabel('Source-neighbor recovery (%)')
            title = 'Uncapped movement' if not capped else 'Movement capped at 2× native radius'
            ax.set_title(('250K' if row == 0 else '2M')+' references · '+title, fontsize=11)
            ax.legend(fontsize=9)
    fig.suptitle('Short t-SNE refinement: transfer anchor movement to the native map', fontsize=14)
    fig.text(.5, .025, '3D · Training-only RMS calibration · No early exaggeration · Development queries only\n'
             'Point estimates shown; registered 135-contrast intervals and retention screens accompany the curves.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .95))
    for ext in ['png', 'svg']:
        fig.savefig(out/f'refinement-transport.{ext}', dpi=180)
    plt.close(fig)
    with (out/'contrasts.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['contrast', 'metric', 'difference', 'family95_low', 'family95_high'])
        for candidate in summary['candidates']:
            for control, row in candidate['controls'].items():
                for metric, delta, ci in zip(METRICS, row['difference'], row['family95_intervals']):
                    writer.writerow([candidate['name']+'-minus-'+control, metric, delta, *ci])
        for row in summary['cap_differences']:
            for metric, delta, ci in zip(METRICS, row['difference'], row['family95_intervals']):
                writer.writerow([f"i{row['iteration']:05d}-cap-minus-uncapped", metric, delta, *ci])
    write_json(out/'plot-data.json', summary)
    write_json(out/'complete.json', {'status': 'complete', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY/'summary.json'), 'audit_sha256': sha256(STUDY/'result-audit.json'),
        'worker_sha256': sha256(Path(__file__)), 'files': {p.name: sha256(p) for p in out.iterdir()},
        'manual_visual_review_pending': True, 'final_test_queries_used': False})


if __name__ == '__main__':
    run()
