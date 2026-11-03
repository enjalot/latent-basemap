"""Descriptive candidate-budget scaling, keeping support and references separate."""
from .common import *
from . import recall_budget_audit as audit
from . import reference_scaling
from .stage_benchmarks import job
import csv
import io
import math
import numpy as np
import sys


REG = ROOT/'registrations/recall-budget-scaling-v1.json'
NESTED_OUT = ROOT/'reports/recall-budget-nested-scaling-v1.json'
COUNTS = [1000000, 2000000, 4000000, 8000000]


def inverse_path(score):
    key = hashlib.sha256(str(score).encode()).hexdigest()[:24]
    return ROOT/'reports/recall-budgets'/key/'summary.json'


def adjacent_elasticity(a, b, na, nb):
    if a is None or b is None or a <= 0 or b <= 0:
        return None
    assert nb > na > 0
    return math.log(b/a)/math.log(nb/na)


def validate():
    r = read(REG)
    assert r['source'] == bind(Path(__file__)) and r['inverse_registration'] == bind(audit.REG)


def stage():
    audit.validate()
    inputs = [reference_scaling.score_path(n, arm) for arm in reference_scaling.ARMS for n in COUNTS]
    assert all(p.exists() for p in inputs)
    for p in inputs:
        key = hashlib.sha256(str(p).encode()).hexdigest()[:24]
        rp = ROOT/'registrations/recall-budgets'/(key+'.json'); r = read(rp)
        assert r['input']['score'] == bind(p) and r['input']['view'] == 'global'
    immutable(REG, dict(status='registered', source=bind(Path(__file__)), inverse_registration=bind(audit.REG),
        nested_inputs=[bind(p) for p in inputs], nested_counts=COUNTS,
        nested_source_support_rows=2000000, nested_owner_count=512,
        nested_query_method=reference_scaling.METHOD,
        canonical_policy='Global independent public development queries against exactly the fixed heldout 1M reference population. Group by dataset and canonical recipe; retain every observed support scale and missing scale. No fitted-query diagnostic enters these curves.',
        statistics='Original nearest-rank 50th and 95th percentiles of exact integer candidate budgets and their full-reference fractions, at each of the four registered target recalls.',
        slopes='Adjacent log-budget/log-population ratios are descriptive elasticities of these quantiles. For support growth, negative means fewer required candidates. For reference growth, an absolute-budget exponent of one corresponds to a constant required fraction. These are not fitted laws or forecasts; no confidence interval, seed robustness or causal mechanism is implied.',
        identity_policy='Canonical fixed-reference pairs require identical query and reference-ID hashes. The nested series verifies ordered reference-ID and owner prefixes, fixed source support and common query-ID hashes.',
        unavailable='No interpolation or extrapolation across missing conditions. Unreachable quantiles remain unavailable. Candidate counts remain distinct from tile loading, index-search work and latency.',
        temporal_scope='Secondary descriptive diagnostic after earlier quality outcomes and all nested-reference scores were already available. Earlier prospective quality forecasts retain their independent registrations.',
        protected_roles_opened=False, registered_utc=now()))
    job('recall-budget-nested-scaling-v1', [PYTHON, '-m', MODULE+'.recall_budget_scaling', 'nested'],
        seconds=120, threads=1, memory=3, disk=.03, outputs=[NESTED_OUT],
        dependencies=[REG, *[inverse_path(p) for p in inputs]], priority=96)
    print('Candidate-budget scaling registered; nested readout waits for all eight inversions.', flush=True)


def read_inverse(score):
    p = inverse_path(score)
    if not p.exists(): return None
    r = read(p)
    assert r['status'] == 'complete' and r['input']['score'] == bind(score)
    assert r['registration'] == bind(audit.REG) and r['input']['view'] == 'global'
    assert r['original_budget_replay'] and r['minimal_budget_and_predecessor_verified']
    return r


def rows_for(r, axis, population, series):
    result = []; labels = r['input']['labels']
    for d in r['descriptions']:
        assert d['quantile_levels'] == [.05, .5, .9, .95]
        for index, quantile in [(1, .5), (3, .95)]:
            result.append(dict(axis=axis, population=population, series=series,
                dataset=labels['dataset'], model=labels['model'], placement=labels['placement'],
                source_support_rows=labels['training_support_rows'], reference_count=labels['reference_count'],
                target_recall=d['target_recall'], quantile=quantile,
                candidate_budget=d['unconditional_budget_quantiles'][index],
                full_reference_fraction=d['unconditional_fraction_quantiles'][index],
                attainable_fraction=d['attainable_fraction'], score_path=r['input']['score']['path']))
    return result


def csv_file(path, rows):
    b = io.StringIO()
    if rows:
        w = csv.DictWriter(b, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)
    Path(path).write_text(b.getvalue()); return bind(path)


def nested():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, NullFormatter
    validate(); rows = []; bindings = []; query_hash = None
    for arm in reference_scaling.ARMS:
        last_ids = last_owners = None
        for n in COUNTS:
            sp = reference_scaling.score_path(n, arm); r = read_inverse(sp); assert r is not None
            i = r['input']['labels']; assert i['query_role'] == 'dev_queries' and i['training_support_rows'] == 2000000
            assert i['reference_count'] == n and i['reference_panel'] == f'projection-{n}'
            if query_hash is None: query_hash = i['query_ids_sha256']
            assert i['query_ids_sha256'] == query_hash
            s = read(sp); f = read(s['identity']['fit']['path']); p = read(f['partition']['path'])
            assert p['realized_leaves'] == 512 and f['reference_role'] == 'proj_8m'
            for key in ['ids', 'owner']: assert bind(p[key]['path']) == p[key]
            ids = np.load(p['ids']['path'], mmap_mode='r')[:n]
            owners = np.load(p['owner']['path'], mmap_mode='r')[:n]
            if last_ids is not None:
                np.testing.assert_array_equal(ids[:len(last_ids)], last_ids)
                np.testing.assert_array_equal(owners[:len(last_owners)], last_owners)
            last_ids, last_owners = ids, owners
            rows += rows_for(r, 'fitted_reference_count', n, arm)
            bindings.append(bind(inverse_path(sp)))
    slopes = []
    for arm in reference_scaling.ARMS:
        for target in audit.core.TARGETS:
            for quantile in [.5, .95]:
                series = sorted([r for r in rows if r['series'] == arm and r['target_recall'] == target and r['quantile'] == quantile], key=lambda r: r['population'])
                for a, b in zip(series, series[1:]):
                    exponent = adjacent_elasticity(a['candidate_budget'], b['candidate_budget'], a['population'], b['population'])
                    fraction_exponent = adjacent_elasticity(a['full_reference_fraction'], b['full_reference_fraction'], a['population'], b['population'])
                    if exponent is not None:
                        np.testing.assert_allclose(fraction_exponent, exponent-1, rtol=0, atol=1e-12)
                    slopes.append(dict(series=arm, target_recall=target, quantile=quantile,
                        lower_reference_count=a['population'], upper_reference_count=b['population'],
                        candidate_budget_elasticity=exponent, full_reference_fraction_elasticity=fraction_exponent))
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none',
        'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    colors = ['#37699a', '#23856c']; labels = ['Cold 1,000', 'Cold + occupancy']
    for column, target in enumerate(audit.core.TARGETS):
        for ai, arm in enumerate(reference_scaling.ARMS):
            for quantile, style, qlabel in [(.5, '-', '50th percentile'), (.95, '--', '95th percentile')]:
                values = sorted([r for r in rows if r['series'] == arm and r['target_recall'] == target and r['quantile'] == quantile], key=lambda r: r['population'])
                for row, key in enumerate(['candidate_budget', 'full_reference_fraction']):
                    y = [r[key] if r[key] is not None else np.nan for r in values]
                    axes[row, column].plot([1, 2, 4, 8], y, color=colors[ai], linestyle=style,
                        marker='o', markersize=4, label=labels[ai]+' — '+qlabel)
        for row in range(2):
            ax = axes[row, column]; ax.set_xscale('log', base=2); ax.set_yscale('log')
            ax.set_xticks([1, 2, 4, 8], ['1M', '2M', '4M', '8M']); ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=.18); ax.set_xlabel('Fitted references')
            if row == 0: ax.set_title(f'{100*target:.0f}% source recall target')
            if row == 1: ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
        axes[0, 0].set_ylabel('Required map candidates (log scale)')
        axes[1, 0].set_ylabel('Fraction of all references (log scale)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .94), ncol=2, frameon=False)
    fig.suptitle('How reference growth changes the candidate budget needed for recall', y=.995, fontsize=15)
    fig.text(.06, .025, 'Fixed 2M support, 512 original owners and the same independent public queries; reference layouts are refitted at each nested prefix.\nExact fractional-tie source15 ranks. Descriptive quantiles, without uncertainty intervals. Candidate budgets are not tile loading or query latency.', fontsize=9, color='.3')
    fig.subplots_adjust(left=.075, right=.985, top=.82, bottom=.15, hspace=.38, wspace=.35)
    artifacts = []
    for extension in ['png', 'svg']:
        p = ROOT/'delivery'/('recall-budget-reference-scaling.'+extension); fig.savefig(p, dpi=170); artifacts.append(bind(p))
    plt.close(fig)
    artifacts += [csv_file(ROOT/'delivery/recall-budget-reference-scaling.csv', rows),
        csv_file(ROOT/'delivery/recall-budget-reference-elasticities.csv', slopes)]
    immutable(NESTED_OUT, dict(status='complete', registration=bind(REG), source=bind(Path(__file__)),
        inverse_reports=bindings, ordered_reference_and_owner_prefixes_verified=True,
        common_query_ids_sha256=query_hash, source_support_rows=2000000, original_owners=512,
        rows=rows, adjacent_elasticities=slopes, artifacts=artifacts, completed_utc=now()))
    print('Nested candidate-budget figure complete.', flush=True)


def canonical():
    validate(); groups = {}; pending = []; rows = []; bindings = []
    for rp in sorted((ROOT/'registrations/recall-budgets').glob('*.json')):
        r = read(rp); i = r['input']; label = i['labels']
        if not (i['view'] == 'global' and label['family'] == 'canonical_benchmark'
                and label['query_role'] == 'dev_queries' and label['reference_count'] == 1000000
                and 'heldout' in str(label['reference_panel'])):
            continue
        score = Path(i['score']['path']); result = read_inverse(score)
        key = (label['dataset'], label['model'])
        group = groups.setdefault(key, []); group.append((label['training_support_rows'], result, label))
        if result:
            rows += rows_for(result, 'training_support_rows', label['training_support_rows'], '|'.join(key))
            bindings.append(bind(inverse_path(score)))
        else: pending.append(dict(labels=label, inverse_report=str(inverse_path(score))))
    slopes = []
    for key, series in groups.items():
        series.sort(key=lambda x: x[0]); assert len({v[0] for v in series}) == len(series)
        for a, b in zip(series, series[1:]):
            for identity in ['query_ids_sha256', 'reference_ids_set_sha256']:
                assert a[2][identity] == b[2][identity]
            if a[1] is None or b[1] is None: continue
            for da, db in zip(a[1]['descriptions'], b[1]['descriptions']):
                assert da['target_recall'] == db['target_recall']
                for index, quantile in [(1, .5), (3, .95)]:
                    av = da['unconditional_budget_quantiles'][index]; bv = db['unconditional_budget_quantiles'][index]
                    slopes.append(dict(dataset=key[0], model=key[1], target_recall=da['target_recall'], quantile=quantile,
                        lower_support_rows=a[0], upper_support_rows=b[0], lower_budget=av, upper_budget=bv,
                        candidate_budget_elasticity=adjacent_elasticity(av, bv, a[0], b[0])))
    out = ROOT/'delivery'; csvs = [csv_file(out/'recall-budget-support-scaling.csv', rows),
        csv_file(out/'recall-budget-support-elasticities.csv', slopes)]
    lines = ['# Candidate budgets across support and reference scales', '',
        'These secondary diagnostics invert the exact source15 recall curve. They keep fixed-population support growth separate from nested reference growth. Both 50th- and 95th-percentile budgets remain visible; no candidate count is interpreted as query latency.', '',
        f'{len(bindings)} canonical fixed-heldout conditions have completed inversion; {len(pending)} currently registered inputs are pending. Future reviewed conditions enter through the unchanged public-score sweep.', '',
        '| Dataset | Method | Support | 50th-percentile budget for 50% recall | 95th-percentile budget for 50% recall |',
        '| --- | --- | ---: | ---: | ---: |']
    def display(value): return 'Unreachable' if value is None else f'{int(value):,}'
    for key, series in sorted(groups.items()):
        for n, result, label in series:
            if result is None:
                lines.append(f'| {key[0]} | {key[1]} | {n:,} | Pending | Pending |'); continue
            d = next(d for d in result['descriptions'] if d['target_recall'] == .5)
            lines.append(f"| {key[0]} | {key[1]} | {n:,} | {display(d['unconditional_budget_quantiles'][1])} | {display(d['unconditional_budget_quantiles'][3])} |")
    lines += ['', 'Adjacent log-budget/log-population ratios in the CSV are descriptive elasticities of these quantiles. A negative support elasticity means fewer candidates are needed at that quantile. For reference growth, a budget elasticity of one means the required fraction stays constant. Two or three support scales and one optimizer seed do not establish a scaling law. No interval or forecast is supplied by this calculation.', '',
        'The nested reference study uses 1M/2M/4M/8M ordered projection prefixes, fixed 2M source support, fixed original owners and the same query rule. It excludes the distinct heldout-1M population. Its complete figure is '+
        ('[available](recall-budget-reference-scaling.svg).' if NESTED_OUT.exists() else 'pending all eight rank inversions.'), '',
        '[Support budgets](recall-budget-support-scaling.csv) · [Support elasticities](recall-budget-support-elasticities.csv) · [All inversion diagnostics](recall-budgets.md) · [Metric definitions](metric-card.md)', '']
    doc = out/'recall-budget-scaling.md'; doc.write_text('\n'.join(lines))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report = ROOT/'reports/recall-budget-support-scaling'/(stamp+'.json')
    immutable(report, dict(status='complete', registration=bind(REG), source=bind(Path(__file__)),
        rows=rows, adjacent_elasticities=slopes, pending=pending, inverse_reports=bindings,
        document=bind(doc), csv=csvs, observed_utc=now()))
    write(ROOT/'reports/recall-budget-support-scaling-latest.json', dict(report=bind(report), document=bind(doc), csv=csvs))
    print('Candidate-budget support readout:', len(bindings), 'complete,', len(pending), 'pending.', flush=True)


if __name__ == '__main__': {'stage': stage, 'nested': nested, 'canonical': canonical}[sys.argv[1]]()
