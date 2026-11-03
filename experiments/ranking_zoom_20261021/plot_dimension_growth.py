"""Render reviewed OpenAlex dimension/growth costs and matched density curves."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .bootstrap import REPO, ROOT, sha, write


BASE = 'oa-2000000-N2-common-v3'
MODELS = [(BASE, 'Existing 2M 2D', '#6b7280', 'o'),
          ('oa-2000000-N3-common-v3', 'New 2M 3D', '#6b4c9a', '^'),
          ('oa-4000000-N2-common-v3', 'New 4M 2D', '#248269', 's')]
COUNTS = (1000000, 2000000, 4000000)
BUDGETS = ('B15', 'B250', 'B2000')


def bind(path):
    return dict(path=str(path), sha256=sha(path))


def load(path, status):
    value = json.loads(Path(path).read_text())
    assert value['status'] == status, path
    return value


def read_inputs():
    snapshot_path = ROOT/'reports/common-2m-development-baseline-v1.json'
    snapshot = load(snapshot_path, 'passed')
    base_panel = next(p for p in snapshot['panels'] if p['dataset'] == 'openalex-denseon'
                      and p['method'] == 'N2' and p['query_role'] == 'dev_queries'
                      and p['reference_panel'] == 'ref_heldout_1000000')
    base_density_path = ROOT/'reports'/f'{BASE}-density-curve-v1.json'
    base_density = load(base_density_path, 'passed')
    densities = {p['reference_count']: p for p in base_density['panels']}
    assert sorted(densities) == list(COUNTS)
    inputs = [bind(snapshot_path), bind(base_density_path)]
    rows = []
    for key, label, color, marker in MODELS:
        fit_path = ROOT/'correction'/key/'fit_receipt.json'
        fit = load(fit_path, 'complete')
        fit_review_path = ROOT/'reports'/f'{key}-review.json'
        review = load(fit_review_path, 'passed')
        assert review['fit_receipt'] == bind(fit_path)
        job_path = ROOT/'jobs'/key/'receipt.json'
        job = load(job_path, 'complete')
        assert job['returncode'] == 0 and fit['realized_positive_lr_updates'] == fit['target_updates']
        inputs += [bind(fit_path), bind(fit_review_path), bind(job_path)]
        row = dict(key=key, label=label, color=color, marker=marker,
                   training_rows=fit['binding']['train_rows'], dimensions=fit['binding']['dimension'],
                   updates=fit['target_updates'], fit_seconds=fit['fit_seconds'],
                   full_gpu_job_seconds=job['gpu_stage_seconds'],
                   additional_gpu_job_seconds=0 if key == BASE else job['gpu_stage_seconds'],
                   primary={}, density=[])
        if key == BASE:
            assert base_density['frozen_model'] == bind(fit_path)
            for budget in BUDGETS:
                row['primary'][budget] = dict(mean=base_panel['metrics'][budget]['mean'],
                                             difference_pp=0, ci95_pp=[0, 0])
            for count in COUNTS:
                row['density'].append(dict(reference_count=count, budgets=densities[count]['budgets']))
        else:
            comparison_path = ROOT/'reports'/f'{key}-versus-{BASE}.json'
            comparison = load(comparison_path, 'complete')
            density_path = ROOT/'reports'/f'{key}-density-versus-2m2d-v1.json'
            density = load(density_path, 'passed')
            cost_path = ROOT/'reports'/f'{key}-density-model-cost-v1.json'
            cost = load(cost_path, 'complete')
            assert comparison['candidate'] == density['candidate'] == key
            assert comparison['baseline'] == density['baseline'] == BASE
            assert comparison['fits'] == [bind(fit_path), bind(ROOT/'correction'/BASE/'fit_receipt.json')]
            assert density['candidate_fit'] == bind(fit_path)
            assert density['baseline_fit'] == base_density['frozen_model']
            assert not comparison['sealed_test_opened'] and not density['sealed_test_opened']
            assert density['global_eligibility'] is True
            primary = next(p for p in comparison['panels'] if p['query_role'] == 'dev_queries'
                           and p['reference_panel'] == 'ref_heldout_1000000')
            for budget in BUDGETS:
                value = primary['budgets'][budget]
                assert abs(value['control_mean']-base_panel['metrics'][budget]['mean']) < 1e-12
                assert abs(value['difference_pp']-100*(value['candidate_mean']-value['control_mean'])) < 1e-10
                row['primary'][budget] = dict(mean=value['candidate_mean'],
                    difference_pp=value['difference_pp'], ci95_pp=value['ci95_pp'])
            assert sorted(p['reference_count'] for p in density['panels']) == list(COUNTS)
            for panel in sorted(density['panels'], key=lambda p: p['reference_count']):
                count = panel['reference_count']; values = {}
                for budget, value in panel['budgets'].items():
                    parent = densities[count]['budgets'][budget]
                    assert abs(value['control_mean']-parent['mean']) < 1e-12
                    assert value['actual_budget'] == parent['actual_budget']
                    values[budget] = dict(mean=value['candidate_mean'], ci95=value['candidate_ci95'],
                        difference_pp=value['difference_pp'], difference_ci95_pp=value['ci95_pp'],
                        actual_budget=value['actual_budget'], zero_fraction=value['candidate_zero_fraction'])
                row['density'].append(dict(reference_count=count, budgets=values))
            assert comparison['measured_costs']['candidate_full_gpu_job_seconds'] == job['gpu_stage_seconds']
            row['comparison_costs'] = comparison['measured_costs']
            row['density_costs'] = {k: v for k, v in cost.items() if k != 'jobs'}
            inputs += [bind(comparison_path), bind(density_path), bind(cost_path)]
        rows.append(row)
    return rows, inputs


def plot(folder, rows):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                        'svg.fonttype': 'none', 'axes.spines.top': False,
                        'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.7), sharex=True)
    for ax, budget in zip(axes, BUDGETS):
        ax.set_title(budget, loc='left', fontweight='bold')
        ax.axhline(0, color='#9ca3af', linewidth=.8)
        for row in rows:
            value = row['primary'][budget]
            x = row['additional_gpu_job_seconds']/3600
            mean = value['difference_pp']; low, high = value['ci95_pp']
            ax.vlines(x, low, high, color=row['color'], linewidth=2)
            ax.scatter(x, mean, color=row['color'], marker=row['marker'], s=55, zorder=3, label=row['label'])
        ax.set_xlabel('Additional GPU fit-job hours')
        ax.set_xlim(-.12, max(r['additional_gpu_job_seconds'] for r in rows)/3600+.25)
        ax.grid(axis='y', color='#e5e7eb', linewidth=.7)
    axes[0].set_ylabel('Recall change (percentage points)')
    fig.suptitle('OpenAlex: what additional fitting buys', x=.06, ha='left', fontsize=16, fontweight='bold', y=.98)
    fig.text(.06, .90, 'Common recipe · fixed 1M unseen references · 4,096 development queries', fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.52, .05), ncol=3, frameon=False)
    fig.text(.06, .015, 'Paired 95% family intervals, conditional on fitted models. The existing 2M 2D fit is sunk; scoring and preparation are separate.', fontsize=8.5, color='#4b5563')
    fig.subplots_adjust(left=.08, right=.985, top=.79, bottom=.27, wspace=.28)
    cost_path = folder/'openalex-dimension-growth-cost.svg'
    fig.savefig(cost_path, bbox_inches='tight', metadata={'Date': None}); plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(12.4, 4.7))
    for ax, budget in zip(axes, (*BUDGETS, 'fraction_0.1pct')):
        ax.set_title('0.1% of references' if budget == 'fraction_0.1pct' else budget,
                     loc='left', fontweight='bold')
        for row in rows:
            panels = row['density']; values = [p['budgets'][budget] for p in panels]
            x = np.asarray([p['reference_count'] for p in panels])/1000000
            mean = 100*np.asarray([v['mean'] for v in values]); interval = 100*np.asarray([v['ci95'] for v in values])
            ax.plot(x, mean, color=row['color'], marker=row['marker'], label=row['label'], linewidth=1.7)
            ax.fill_between(x, interval[:, 0], interval[:, 1], color=row['color'], alpha=.12, linewidth=0)
        ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 4], ['1M', '2M', '4M'])
        ax.set_xlabel('Unseen references'); ax.set_ylim(bottom=0)
        ax.grid(axis='y', color='#e5e7eb', linewidth=.7)
        if budget != 'B15': ax.set_ylim(0, 100)
    axes[0].set_ylabel('True source neighbors recovered (%)')
    fig.suptitle('OpenAlex: the same deployment density across models', x=.06, ha='left', fontsize=15, fontweight='bold', y=.98)
    fig.text(.06, .90, 'Identical nested unseen projection prefixes · distinct from the fixed 1M benchmark reference set', fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.52, .05), ncol=3, frameon=False)
    fig.text(.06, .015, 'Pointwise 95% family intervals. Every reference remains eligible. 4M training changes support and edge-scaled optimization dose together.', fontsize=8.5, color='#4b5563')
    fig.subplots_adjust(left=.065, right=.99, top=.79, bottom=.27, wspace=.27)
    density_path = folder/'openalex-dimension-growth-density.svg'
    fig.savefig(density_path, bbox_inches='tight', metadata={'Date': None}); plt.close(fig)
    return [bind(cost_path), bind(density_path)]


def main():
    rows, inputs = read_inputs()  # Missing or unreviewed results fail before any output is created.
    folder = ROOT/'reports/dimension-growth-synthesis-v1'
    folder.mkdir(exist_ok=False)
    figures = plot(folder, rows)
    write(folder/'data.json', dict(schema='reviewed-dimension-growth-synthesis-v1', status='complete',
        created_utc=datetime.now(timezone.utc).isoformat(), source_code=bind(Path(__file__)),
        inputs=inputs, figures=figures, models=rows, dataset='openalex-denseon',
        interpretation='One-condition, single-seed development comparison. 3D changes output dimension at fixed support and dose; 4M changes support and optimization dose together.',
        cost_scope='New full GPU fit-job time after the common 2M2D parent is available; preparation and CPU evaluation remain separate, with measured closure and density timings in the model records.',
        sealed_test_opened=False, new_training=False))
    print(json.dumps(dict(status='complete', output=str(folder/'data.json'), figures=figures)))


def wait_and_run():
    contract = json.loads((ROOT/'campaign.json').read_text())
    required = []
    for key, *_ in MODELS[1:]:
        required += [ROOT/'reports'/f'{key}-versus-{BASE}.json',
                     ROOT/'reports'/f'{key}-density-versus-2m2d-v1.json',
                     ROOT/'reports'/f'{key}-density-model-cost-v1.json',
                     ROOT/'jobs'/f'{key}-common-dimension-growth-comparison-v1'/'receipt.json']
    progress = ROOT/'dimension-growth-synthesis-progress.json'
    try:
        while True:
            missing = [str(p) for p in required if not p.exists()]
            if not missing:
                break
            assert datetime.now(timezone.utc) < datetime.fromisoformat(contract['deadline_utc'])
            write(progress, dict(status='waiting_for_reviewed_comparisons', pending=missing))
            time.sleep(20)
        for path in required:
            assert json.loads(path.read_text())['status'] in ('complete', 'passed'), path
        job_path = ROOT/'specs/dimension-growth-synthesis-v1.job.json'
        assert not job_path.exists()
        write(job_path, dict(id='dimension-growth-synthesis-v1', threads=2, memory_gib=4,
            seconds=180, gpu=False, disk_gib=.02,
            argv=[str(REPO/'.venv/bin/python'), '-m', 'experiments.ranking_zoom_20261021.plot_dimension_growth'],
            expected_outputs=[str(ROOT/'reports/dimension-growth-synthesis-v1/data.json')]))
        write(progress, dict(status='rendering', pending=[]))
        from .correction_scores import run_job
        assert run_job(str(job_path))['returncode'] == 0
        write(progress, dict(status='complete', pending=[],
            output=bind(ROOT/'reports/dimension-growth-synthesis-v1/data.json')))
    except BaseException as exc:
        write(ROOT/'dimension-growth-synthesis-error.json',
              dict(error=repr(exc), utc=datetime.now(timezone.utc).isoformat()))
        raise


if __name__ == '__main__':
    wait_and_run() if sys.argv[1:] == ['--wait'] else main()
