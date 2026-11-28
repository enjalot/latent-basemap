"""Delivery-only joins of the registered R16 results; no new metric or selection."""
from .common import *
from . import negative_window_refinement as experiment
from . import negative_window_evaluation as evaluation
from . import negative_window_diagnostics as diagnostics
from . import negative_window_readout as readout
from . import density_shape, map_tissue, map_tissue_mass_v2
from .metric_inventory_v4 import purity_columns
import csv
import numpy as np


LABELS = ['B15', 'B250', 'B2000', 'fraction_0.01pct', 'fraction_0.1pct', 'fraction_1pct']
ARMS = ['baseline', 'absolute_auto', 'fraction_auto', 'fraction_absolute_prior',
        'absolute_fraction_prior', 'global_auto']
TITLES = ['Original', '200K / auto prior', '10% / auto prior',
          '10% / 200K prior', '200K / 10% prior', 'Global / auto prior']


def available(path):
    path = Path(path)
    if not path.exists():
        return None
    value = read(path)
    assert value['status'] == 'complete', path
    return value


def scalar_rows(value, prefix=''):
    """Keep every numeric descriptive field, including labeled array positions."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from scalar_rows(item, prefix + ('.' if prefix else '') + key)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from scalar_rows(item, f'{prefix}[{i}]')
    elif isinstance(value, (float, int)) and not isinstance(value, bool):
        yield prefix, value


def density_record(path, expected_coordinates=None):
    value = available(path)
    if value is None:
        return None
    binding = bind(path)
    assert bind(value['registration']['path']) == value['registration']
    assert read(value['registration']['path'])['coordinates'] == value['coordinates']
    if expected_coordinates is not None:
        assert value['coordinates'] == expected_coordinates
    result = dict(report=binding, metrics={key: value[key] for key in
        ['density', 'reference_count', 'zero_map_radius_count',
         'zero_map_radius_with_positive_source_count', 'map_radius_quantiles']})
    for name, extra in [('shape', density_shape.output(path)),
                        ('tissue_mass', map_tissue_mass_v2.output(map_tissue.output(path)))]:
        detail = available(extra)
        if detail is None:
            continue
        assert detail['density'] == binding and detail['coordinates'] == value['coordinates']
        keys = ['geometry', 'radius_shape'] if name == 'shape' else ['fog', 'collapse']
        if name == 'tissue_mass':
            assert detail['all_input_mass_preserved']
        result[name] = dict(report=bind(extra), metrics={key: detail[key] for key in keys})
    policy = Path(path).with_name(Path(path).stem + '-policy.json')
    detail = available(policy)
    if detail is not None:
        assert detail['density'] == binding
        result['anchor_policy'] = dict(report=bind(policy), metrics=detail['records'])
    return result


def score_diagnostics(record, score_path, paths):
    if not Path(score_path).exists():
        return
    score = read(score_path)
    # The two inherited scores predate the status field; their reviewed bindings
    # are supplied by the qualified canonical inventory and experiment roster.
    if record['arm'] != 'baseline':
        assert score['status'] == 'complete'
    binding = bind(score_path)
    record['score'] = binding
    for name in ['geometry', 'purity']:
        path = paths.get(name)
        value = available(path) if path else None
        if value is None:
            continue
        assert value['score'] == binding
        assert bind(value['registration']['path']) == value['registration']
        reg = read(value['registration']['path'])
        assert reg['score'] == binding
        assert reg['query_coordinates'] == value['query_coordinates']
        assert reg['reference_coordinates'] == value['reference_coordinates']
        if 'query_coordinates' in score:
            queries = score['query_coordinates']
            if isinstance(queries, dict):
                queries = [queries]
            assert value['query_coordinates'] == queries
            assert value['reference_coordinates'] == score['reference_coordinates']
        record[name] = dict(report=bind(path), metrics=(
            dict(columns=value['columns'], views=value['views']) if name == 'geometry'
            else purity_columns(value)))
    path = paths.get('profile')
    profile = available(path) if path else None
    if profile is not None:
        assert profile['summary'] == binding and profile['primary_six_budget_replay']
        record['profile'] = dict(report=bind(path), metrics={key: profile[key] for key in
            ['absolute_budget_curve', 'full_population_fraction_curve',
             'log_budget_mean_recall', 'source_neighbor_coverage']})


def collect():
    reg = read(experiment.REG)
    inventory_pointer = read(ROOT/'reports/metric-inventory-v5-latest.json')
    inventory = read(inventory_pointer['inventory']['path'])
    records = []
    for scale in reg['scales']:
        n = scale['rows']
        baseline = next(r for r in inventory['scores'] if r['summary'] == scale['baseline_score'])
        row = dict(rows=n, arm='baseline', alias=False, score=scale['baseline_score'],
                   retrieval=baseline['retrieval'], source_distance_excess=baseline['source_distance_excess'])
        score_diagnostics(row, row['score']['path'], {
            name: baseline.get(key, {}).get('path') if baseline.get(key) else None
            for name, key in [('geometry', 'global_structure'), ('purity', 'region_purity'), ('profile', 'profile_report')]})
        for role in ['train', 'ref_heldout']:
            stem = {524288: 'train_512k', 2000000: 'train_2m', 4000000: 'train_4m'}[n] if role == 'train' else role
            path = ROOT/'reports/benchmark-density'/f'jina-fineweb-en-{n}-U2-d'/(stem+'.json')
            row[role+'_density'] = density_record(path)
        records.append(row)
    for condition in reg['conditions']:
        n, arm = condition['rows'], condition['arm']
        folder = experiment.BASE/str(n)/arm
        fit, placement = available(folder/'fit.json'), available(folder/'placement.json')
        row = dict(rows=n, arm=arm, alias=False, condition=condition,
                   fit=bind(folder/'fit.json') if fit else None,
                   placement=bind(folder/'placement.json') if placement else None)
        if fit:
            assert fit['registration'] == bind(experiment.REG) and fit['condition'] == condition
            assert fit['optimizer_restarted'] and not fit['all_evaluated_queries_fitted']
            row['fit_cost'] = {k: fit[k] for k in ['optimizer_seconds', 'elapsed_seconds']}
        if placement:
            assert placement['fit'] == row['fit'] and placement['all_rows_once_in_original_order']
            row['placement_cost'] = {k: v['insertion_seconds'] for k, v in placement['roles'].items()}
        ps = diagnostics.paths(n, arm)
        score = available(ps['score'])
        if score:
            assert score['registration'] == bind(evaluation.REG) and score['scalar_ranks_and_top15_passed']
            assert score['identity']['training_rows'] == n and score['reference_count'] == 1000000
            b = score['arrays']['budget_labels']; assert bind(b['path']) == b
            assert np.load(b['path']).tolist() == LABELS
            row['retrieval'] = dict(means=score['global_recall'], summary=score['score'])
            row['source_distance_excess'] = score['source_distance_excess']
            score_diagnostics(row, ps['score'], ps)
        for role in ['train', 'ref_heldout']:
            coordinates = fit['coordinates'] if role == 'train' and fit else (
                placement['roles'][role]['coordinates'] if placement and role == 'ref_heldout' else None)
            row[role+'_density'] = density_record(evaluation.OUT/str(n)/arm/(role+'-density.json'), coordinates)
        records.append(row)
    # Alias rows are explicitly marked and contain no additional observations.
    for alias in reg['aliases']:
        parent = next(r for r in records if r['rows'] == alias['rows'] and r['arm'] == 'absolute_auto')
        records.append(dict(parent, arm=alias['arm'], alias=True, alias_of='absolute_auto'))
    return reg, sorted(records, key=lambda r: (r['rows'], ARMS.index(r['arm'])))


def contrasts():
    reg = read(readout.REG)
    outputs = []
    for comparison in reg['comparisons']:
        index = comparison['index']
        for kind in ['retrieval', 'density']:
            path = readout.BASE/f'{index:02d}-{kind}.json'
            value = available(path)
            if value is None:
                continue
            assert value['registration'] == bind(readout.REG) and value['comparison'] == comparison
            for name in ['control', 'candidate']:
                assert bind(value[name]['path']) == value[name]
            outputs.append(dict(kind=kind, report=bind(path), result=value))
    return outputs


def save_csv(path, rows, columns):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def figures(records, contrasts):
    if not any(r['arm'] != 'baseline' and 'retrieval' in r for r in records):
        return []
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result = []
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5), sharex=True, constrained_layout=True)
    for j, ax in enumerate(axes.flat):
        for arm, label in zip(ARMS, TITLES):
            rs = [r for r in records if r['arm'] == arm and 'retrieval' in r]
            ax.plot([r['rows']/1e6 for r in rs], [100*r['retrieval']['means'][j] for r in rs],
                    marker='o', linestyle='--' if arm == 'baseline' else '-', label=label)
        ax.set_title(LABELS[j].replace('fraction_', 'FFR ').replace('pct', '%'))
        ax.set_xscale('log', base=2); ax.set_xticks([.524288, 2, 4], ['0.524', '2', '4'])
        ax.grid(alpha=.2); ax.set_ylabel('Recall (%)'); ax.set_xlabel('Training support (millions)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('R16 window diagnostic · same 1M heldout references and 4,096 development queries\n'
                 '2M factorial aliases share one measured run; lines are descriptive, not scaling fits', fontsize=12)
    for suffix in ['png', 'svg']:
        path = ROOT/'delivery'/('round16-negative-window-retrieval.'+suffix)
        fig.savefig(path, dpi=150); result.append(bind(path))
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for ax, role, title in zip(axes, ['train', 'ref_heldout'],
                               ['Own training population (changes with support)', 'Same 1M heldout references']):
        for arm, label in zip(ARMS, TITLES):
            rs = [r for r in records if r['arm'] == arm and r.get(role+'_density') and
                  r[role+'_density']['metrics']['density']['0.001'].get('spearman') is not None]
            ax.plot([r['rows']/1e6 for r in rs],
                    [r[role+'_density']['metrics']['density']['0.001']['spearman'] for r in rs],
                    marker='o', linestyle='--' if arm == 'baseline' else '-', label=label)
        ax.axhline(0, color='gray', linewidth=.8); ax.grid(alpha=.2)
        ax.set_xscale('log', base=2); ax.set_xticks([.524288, 2, 4], ['0.524', '2', '4'])
        ax.set_title(title, fontsize=11); ax.set_xlabel('Training support (millions)')
        ax.set_ylabel('Radius Spearman correlation')
    axes[0].legend(fontsize=8)
    fig.suptitle('R16 density diagnostics · source/map mean-15-neighbor radii\n'
                 'density-v3 source-only anchor policy, epsilon 0.001 · no cross-population pooling', fontsize=12)
    for suffix in ['png', 'svg']:
        path = ROOT/'delivery'/('round16-negative-window-density.'+suffix)
        fig.savefig(path, dpi=150); result.append(bind(path))
    plt.close(fig)
    primary = [c['result'] for c in contrasts if c['kind'] == 'retrieval' and
               c['result']['comparison']['axis'] == 'window_or_prior' and
               c['result']['comparison']['candidate']['arm'] == 'fraction_auto']
    if primary:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, constrained_layout=True)
        for ax, n in zip(axes, [524288, 4000000]):
            value = next((c for c in primary if c['comparison']['candidate']['rows'] == n), None)
            if value:
                mean = np.asarray(value['paired']['mean'])*100
                low, high = np.asarray(value['paired']['ci95'])*100
                assert (low <= high).all()
                ax.vlines(range(6), low, high)
                ax.scatter(range(6), mean, s=22)
            ax.axhline(0, color='gray', linewidth=.8); ax.set_title(f'{n:,} training rows')
            ax.set_xticks(range(6), ['B15', 'B250', 'B2000', 'FFR .01%', 'FFR .1%', 'FFR 1%'], rotation=35)
            ax.set_ylabel('Recall difference (percentage points)'); ax.grid(alpha=.2)
        fig.suptitle('10% window minus 200K window, both with automatic prior\nPointwise paired identity-family 95% intervals', fontsize=12)
        for suffix in ['png', 'svg']:
            path = ROOT/'delivery'/('round16-negative-window-primary-contrasts.'+suffix)
            fig.savefig(path, dpi=150); result.append(bind(path))
        plt.close(fig)
    return result


def run():
    reg, records = collect(); comparisons = contrasts()
    scalar = []
    for record in records:
        for name in ['retrieval', 'source_distance_excess', 'fit_cost', 'placement_cost',
                     'train_density', 'ref_heldout_density', 'geometry', 'purity', 'profile']:
            value = record.get(name)
            if value is not None:
                for metric, number in scalar_rows(value, name):
                    scalar.append(dict(training_rows=record['rows'], arm=record['arm'],
                                       alias=record['alias'], metric=metric, value=number))
    table = ROOT/'delivery/round16-negative-window-metrics.csv'
    save_csv(table, scalar, ['training_rows', 'arm', 'alias', 'metric', 'value'])
    delta_rows = []
    for item in comparisons:
        value = item['result']; c = value['comparison']; paired = value['paired']
        if item['kind'] == 'retrieval':
            cells = [(label, paired['mean'][j], paired['ci95'][0][j], paired['ci95'][1][j])
                     for j, label in enumerate(value['budget_labels'])]
        else:
            interval = paired['interval95'][2]
            cells = [('density_spearman', paired['estimates'][2],
                      interval[0] if interval else None, interval[1] if interval else None)]
        for label, mean, lo, hi in cells:
            delta_rows.append(dict(index=c['index'], axis=c['axis'], label=c['label'],
                                   metric=label, candidate_minus_control=mean, ci_low=lo, ci_high=hi,
                                   evidence=item['report']['path']))
    delta_csv = ROOT/'delivery/round16-negative-window-contrasts.csv'
    save_csv(delta_csv, delta_rows, ['index', 'axis', 'label', 'metric', 'candidate_minus_control', 'ci_low', 'ci_high', 'evidence'])
    distinct = [r for r in records if r['arm'] != 'baseline' and not r['alias']]
    progress = dict(registered_distinct_conditions=12,
                    fits=sum(bool(r['fit']) for r in distinct),
                    placements=sum(bool(r['placement']) for r in distinct),
                    scores=sum('score' in r for r in distinct),
                    heldout_density=sum(bool(r['ref_heldout_density']) for r in distinct),
                    training_density=sum(bool(r['train_density']) for r in distinct),
                    broad_geometry=sum('geometry' in r for r in distinct),
                    region_purity=sum('purity' in r for r in distinct),
                    profiles=sum('profile' in r for r in distinct),
                    density_shape=sum('shape' in (r[role+'_density'] or {}) for r in distinct for role in ['train', 'ref_heldout']),
                    corrected_tissue=sum('tissue_mass' in (r[role+'_density'] or {}) for r in distinct for role in ['train', 'ref_heldout']),
                    density_anchor_policy=sum('anchor_policy' in (r[role+'_density'] or {}) for r in distinct for role in ['train', 'ref_heldout']),
                    retrieval_contrasts=sum(x['kind'] == 'retrieval' for x in comparisons),
                    density_contrasts=sum(x['kind'] == 'density' for x in comparisons))
    images = figures(records, comparisons)
    lines = ['# Negative-window diagnostic across training scales', '',
        f"As of {now()}: {progress['fits']}/12 fits, {progress['placements']}/12 frozen projections and {progress['scores']}/12 six-budget scores. "
        f"Heldout density {progress['heldout_density']}/12; training density {progress['training_density']}/12; "
        f"broad geometry {progress['broad_geometry']}/12; region purity {progress['region_purity']}/12. "
        f"Paired retrieval contrasts {progress['retrieval_contrasts']}/22 and density contrasts {progress['density_contrasts']}/22.", '',
        'All conditions use the same 1M heldout reference identities and 4,096 public development queries. Training support is the changing axis. '
        'Each new arm restarts Adam for 50 epochs from the reviewed UMAP coordinates, with shared recentering and pruning. '
        'The original canonical result remains a separate zero-extra-optimization baseline. These runs do not resume its optimizer state.', '',
        '| Support | Arm | Window rows | Window fraction | Initial prior | B15 | FFR 0.1% | Heldout density Spearman |',
        '|---:|---|---:|---:|---:|---:|---:|---:|']
    def fmt(x, digits=4):
        return 'Pending' if x is None else f'{x:.{digits}f}'
    for r in records:
        c = r.get('condition', {}); means = r.get('retrieval', {}).get('means')
        d = r.get('ref_heldout_density'); rho = d['metrics']['density']['0.001'].get('spearman') if d else None
        label = r['arm'] + (' (alias)' if r['alias'] else '')
        lines.append(f"| {r['rows']:,} | {label} | {c.get('window', '—')} | "
                     f"{fmt(c['window']/r['rows']) if c else '—'} | {fmt(c.get('initial_effective_prior')) if c else '—'} | "
                     f"{fmt(100*means[0])+'%' if means else 'Pending'} | {fmt(100*means[4])+'%' if means else 'Pending'} | {fmt(rho)} |")
    lines += ['', 'The primary contrast is the 10% window with automatic prior minus the fixed 200K window with automatic prior, separately at 512K and 4M. '
        'At 2M these settings coincide. The three duplicate factorial cells are explicit aliases of one measurement and add no replication. '
        'The forced-prior cells isolate initial window and prior changes; later adaptation can still respond. The full-population arm jointly changes negative selection and its native prior.', '',
        'Every numeric descriptive field is retained in the metric CSV, including all six retrieval budgets, source-distance excess, recall curves and tails, '
        'both density populations, epsilon and anchor-policy sensitivity, radius shape, collisions, mass-conserving fog, collapse, broad geometry and source-region agreement. '
        'Detailed cohort contrasts and uncertainty remain linked in the JSON evidence. Missing diagnostics are pending, never zero.', '',
        'Retrieval intervals use 2,000 paired identity-family draws. Density intervals use 2,000 paired IID-anchor draws with fresh ranks. '
        'Neither includes optimizer-seed, method-selection or multiplicity uncertainty. Training-density populations differ across support sizes; the heldout population is fixed. '
        'Fit and insertion times are separate stage measurements, not end-to-end latency. No new composite score, advancement gate or scaling exponent is fitted by this report.', '',
        '[All metric fields](round16-negative-window-metrics.csv) · [All paired contrasts](round16-negative-window-contrasts.csv) · [Metric definitions](metric-card.md)', '']
    primary_rows = [r for r in delta_rows if r['axis'] == 'window_or_prior' and 'fraction_auto minus' in r['label']]
    if progress['retrieval_contrasts'] == progress['density_contrasts'] == 22:
        primary = {(int(r['label'].split(':')[0]), r['metric']): r for r in primary_rows}
        b = primary[(4000000, 'B15')]; d = primary[(4000000, 'density_spearman')]
        assert b['ci_low'] < 0 < b['ci_high'] and d['ci_low'] < 0 < d['ci_high']
        assert primary[(524288, 'B15')]['ci_low'] > 0
        assert primary[(524288, 'density_spearman')]['ci_high'] < 0
        four = {r['arm']: r for r in records if r['rows'] == 4000000}
        means = [four[a]['retrieval']['means'][0] for a in ['baseline', 'absolute_auto', 'fraction_auto']]
        lines[2:2] = [
            f"Most of the 4M recovery comes from the matched extra-optimization control: B15 rises from {100*means[0]:.4f}% "
            f"to {100*means[1]:.4f}% with the same 200K window. The 10% window reaches {100*means[2]:.4f}%, "
            f"an additional {100*b['candidate_minus_control']:.4f} pp with paired 95% interval "
            f"[{100*b['ci_low']:.4f}, {100*b['ci_high']:.4f}] pp. Its B15 and heldout-density differences from the matched control remain uncertain.", '',
            'The 10% window improves B250 and FFR 0.1% at 4M. At 512K it improves B15 but reduces heldout-density correlation. '
            'FFR 1% differences remain uncertain at both scales. Broad-geometry means decline slightly after the restart; '
            'those geometry changes are descriptive because this round did not register paired geometry contrasts.', '']
    if primary_rows:
        lines += ['| Primary contrast | Metric | Difference | Paired 95% interval |', '|---|---|---:|---|']
        for r in primary_rows:
            multiplier = 1 if r['metric'] == 'density_spearman' else 100
            unit = ' rho' if multiplier == 1 else ' pp'
            mean = r['candidate_minus_control']
            interval = ('Undefined' if r['ci_low'] is None or r['ci_high'] is None else
                        f"[{multiplier*r['ci_low']:.4f}, {multiplier*r['ci_high']:.4f}]{unit}")
            label = r['label'].replace('matchedcontrol', 'matched control')
            lines.append(f"| {label} | {r['metric']} | {fmt(multiplier*mean) if mean is not None else 'Undefined'}{unit} | {interval} |")
        lines += ['']
    if images:
        lines += ['![Six-budget support curves](round16-negative-window-retrieval.png)', '']
        lines += ['![Training and heldout density curves](round16-negative-window-density.png)', '']
    if any('primary-contrasts' in x['path'] for x in images):
        lines += ['![Primary paired contrasts](round16-negative-window-primary-contrasts.png)', '']
    doc = ROOT/'delivery/round16-negative-window.md'; doc.write_text('\n'.join(lines))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    snapshot = ROOT/'reports/negative-window-deliveries'/(stamp+'.json')
    complete = all(progress[k] == 12 for k in ['scores', 'heldout_density', 'training_density', 'broad_geometry', 'region_purity', 'profiles'])
    complete &= all(progress[k] == 24 for k in ['density_shape', 'corrected_tissue', 'density_anchor_policy'])
    complete &= len(comparisons) == 44
    immutable(snapshot, dict(status='complete' if complete else 'partial',
        experiment=bind(experiment.REG), evaluation=bind(evaluation.REG), readout=bind(readout.REG),
        progress=progress, records=records, comparisons=comparisons,
        document=bind(doc), metrics_csv=bind(table), contrasts_csv=bind(delta_csv), figures=images,
        source=bind(Path(__file__)), delivery_only=True, protected_roles_opened=False, observed_utc=now()))
    write(ROOT/'reports/round16-negative-window-delivery-latest.json', dict(snapshot=bind(snapshot), progress=progress, observed_utc=now()))
    print(json.dumps(dict(document=str(doc), progress=progress)))


if __name__ == '__main__':
    run()
