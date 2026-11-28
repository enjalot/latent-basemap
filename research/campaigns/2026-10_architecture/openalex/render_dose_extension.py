"""Extend the measured dose curves after the400K state and metric audit."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from dose_extension_common import *


def run():
    assert read(STUDY/'result-audit.json')['status'] == 'passed'
    checked(STUDY/'summary.json', read(STUDY/'result-audit.json')['summary_sha256'])
    folder = STUDY/'figures-v1'; folder.mkdir(exist_ok=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2), layout='constrained')
    curves, inputs = {}, {}
    for i, d in enumerate([2, 3]):
        for j, panel in enumerate(['original250k', 'density2m']):
            doses = [100000, 150000, 200000, 300000, 400000] if j == 0 else [300000, 400000]
            records = []
            for dose in doses:
                if dose == 400000:
                    path = STUDY/'scores'/f'{d}d-400k'/panel/'score.json'
                elif j == 0:
                    path = C/f'dose/constant-{d}d/u{dose:07d}/score.json'
                else:
                    path = C/f'native-local-cap-v1/control-{d}d/density2m/score.json'
                record = read(path); inputs[str(path)] = sha256(path)
                values = np.load(path.parent/'recall.f64.npy')
                checked(path.parent/'recall.f64.npy', record['recall_sha256'])
                np.testing.assert_allclose(values.mean(axis=0), record['recall'], atol=1e-14, rtol=0)
                records.append(record)
            curves[f'{d}d-{panel}'] = [{'updates': dose, 'budgets': r['budgets'], 'recall': r['recall']}
                                     for dose, r in zip(doses, records)]
            ax = axes[i, j]
            budgets = [15, 250, 2000] if j == 0 else [15, 250, 2000, 16000]
            for budget, color in zip(budgets, ['#b14362', '#ad741b', '#247785', '#6950a1']):
                ax.plot(np.array(doses)/1000, [r['recall'][r['budgets'].index(budget)] for r in records],
                        'o-', color=color, label=f'Within {budget:,} map points')
            ax.set_title(f'{d}D · '+('250K references' if j == 0 else '2M references'), loc='left')
            ax.set_xlabel('Total successful updates (thousands)'); ax.set_ylabel('Source-top15 recall')
            ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.set_ylim(0, .85)
            ax.set_xticks(np.array(doses)/1000); ax.grid(alpha=.2)
            ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, fontsize=8)
    fig.suptitle('OpenAlex original objective: measured continuation through 400K', fontsize=15)
    fig.supxlabel('Same 2M training support · 5K reused development queries · final tests sealed · no extrapolated quality', fontsize=10)
    for ext in ['png', 'svg']:
        fig.savefig(folder/f'dose-curves.{ext}', dpi=170, facecolor='white')
    plt.close(fig)
    write_json(folder/'render.json', {'status': 'rendered', 'curves': curves,
        'input_sha256': inputs, 'renderer_sha256': sha256(Path(__file__)),
        'visual_review_pending': True, 'final_test_queries_used': False})


if __name__ == '__main__':
    run()
