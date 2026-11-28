"""Plot an audited large-anchor snapshot against the fixed geometry controls."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from common import ROOT, sha256, write_json

C = ROOT / 'research/fidelity-20261017'


def read(path):
    return json.loads(path.read_text())


def run(dimension, iterations):
    large = C / f'large-tsne-2m-v1/fits/p100-{dimension}d-s0/i{iterations:05d}'
    audit_path = C / f'large-tsne-2m-v1/audits/p100-{dimension}d-s0-i{iterations:05d}.json'
    audit = read(audit_path)
    if audit['status'] != 'passed' or audit['final_test_queries_used']:
        raise ValueError('Unqualified large snapshot')
    destination = C / f'large-tsne-2m-v1/figures/p100-{dimension}d-s0-i{iterations:05d}-v2'
    destination.mkdir(parents=True, exist_ok=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.8), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, top=.82, bottom=.31, wspace=.13)
    sources = {}
    data = {}
    for axis, panel, title in zip(axes, ['original250k', 'density2m'],
                                  ['250,000 references', '2,000,000 references']):
        if panel == 'original250k':
            original_provider_path = ROOT / 'research/local-fidelity-v1/placement/complete.json'
            original_provider = read(original_provider_path)
            if original_provider['final_test_queries_used'] or original_provider['truth_sha256'] != 'f5e7440890e5a015b361d098f6bbd2920639a203ac0baff70cf3ac21f0924e65':
                raise ValueError('Unqualified original provider measurement')
            provider_array = original_provider_path.parent / 'provider-direct-recall.f64.npy'
            if sha256(provider_array) != original_provider['results']['provider-direct']['recall_sha256']:
                raise ValueError('Changed original provider per-query recall')
            provider = {'budgets': original_provider['budgets'], 'recall': original_provider['results']['provider-direct']['recall']}
            sources[str(original_provider_path)] = sha256(original_provider_path)
            sources[str(provider_array)] = sha256(provider_array)
            direct_path = C / f'dose/constant-{dimension}d/u0300000/score.json'
            small_path = C / f'tsne/p100-{dimension}d-s0/i{iterations:05d}/mode30_tau005_nojitter/score.json'
        else:
            provider = read(C / 'density-300k-v1/maps/provider/score.json')
            direct_path = C / f'density-300k-v1/maps/2m-constant-{dimension}d-300000/score.json'
            small_path = C / f'density-2m-v1/maps/tsne-p100-{dimension}d-s0-i{iterations}-mode/score.json'
        placed_path = C / f'native-anchor-placement-2m-v1/{dimension}d/{panel}/score.json'
        large_path = large / panel / 'score.json'
        if sha256(large_path) != audit['panels'][panel]['score_sha256']:
            raise ValueError('Large score changed after audit')
        if sha256(small_path) != audit['panels'][panel]['matched_small_support_score_sha256']:
            raise ValueError('Matched smaller-support score changed')
        selected = [
            ('Supplied atlas (2D)', provider, '#555555', '-', None),
            (f'Native {dimension}D · direct', read(direct_path), '#d55e00', '-', direct_path),
            (f'Native {dimension}D · mode placement', read(placed_path), '#d55e00', '--', placed_path),
            (f't-SNE {dimension}D · 291K anchors', read(small_path), '#009e73', '-', small_path),
            (f't-SNE {dimension}D · 2M anchors', read(large_path), '#0072b2', '-', large_path),
        ]
        for label, score, color, style, source in selected:
            axis.plot(score['budgets'], score['recall'], color=color, linestyle=style,
                      linewidth=2, marker='o', markersize=4, label=label)
            data[f'{panel}/{label}'] = {'budgets': score['budgets'], 'recall': score['recall']}
            if source:
                sources[str(source)] = sha256(source)
        axis.set_xscale('log')
        ticks = [15, 250, 2000] if panel == 'original250k' else [15, 250, 2000, 16000]
        axis.set_xticks(ticks, [f'{v:,}' for v in ticks])
        axis.set_ylim(0, .82)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis='y', color='#dddddd', linewidth=.6)
        axis.set_axisbelow(True)
        axis.set_title(title, fontsize=12)
        axis.set_xlabel('Number of map candidates searched', labelpad=10)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Mean recovery of the 15 true source neighbors')
    fig.suptitle(f'OpenAlex {dimension}D: larger t-SNE support narrows the tradeoff', x=.075, y=.96, ha='left', fontsize=16)
    fig.text(.075, .91, f't-SNE: p100, seed 0, {iterations:,} iterations. Native: same 2M training support, 300K updates.', fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower left', bbox_to_anchor=(.065, .12), ncol=3,
               frameon=False, fontsize=9)
    fig.text(.075, .078, 'All offline placements use mode30 / tau .05 without jitter; native-mode and large t-SNE share the same 2M-anchor lookup.', fontsize=8.5)
    fig.text(.075, .046, 'Same 5,000 development queries; source truth recomputed by panel. Support size also changes neighborhood scale and compute.', fontsize=8.5)
    files = {}
    for extension in ['png', 'svg']:
        path = destination / f'support-comparison.{extension}'
        fig.savefig(path, dpi=170, facecolor='white')
        files[path.name] = sha256(path)
    plt.close(fig)
    provider_path = C / 'density-300k-v1/maps/provider/score.json'
    sources[str(provider_path)] = sha256(provider_path)
    write_json(destination / 'figure.json', {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'audit_sha256': sha256(audit_path), 'renderer_sha256': sha256(Path(__file__)),
        'score_sha256': sources, 'values': data, 'files': files, 'final_test_queries_used': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimension', type=int, required=True)
    parser.add_argument('--iterations', type=int, required=True)
    args = parser.parse_args()
    run(args.dimension, args.iterations)
