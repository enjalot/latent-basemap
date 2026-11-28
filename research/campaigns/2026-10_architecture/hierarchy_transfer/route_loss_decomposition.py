"""Separate the hard route ceiling from ranking misses inside each fine view."""
import argparse
import math
import os
from pathlib import Path
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit
from fresh_validation_math import key, recipe_digest
from report_metric import export

LABELS = {'monet-clip512': 'MONET CLIP', 'monet-dino1536': 'MONET DINO', 'openalex': 'OpenAlex',
          'jina-fineweb': 'Jina Fineweb', 'jina-pile': 'Jina Pile', 'minilm-wikipedia': 'MiniLM Wikipedia',
          'jina-fineweb-paired': 'Paired Jina', 'qwen-fineweb-paired': 'Paired Qwen'}


def descriptor_array(a, descriptor):
    a.bind(descriptor['path'], descriptor['sha256'])
    if descriptor.get('receipt_path'): a.bind(descriptor['receipt_path'], descriptor['receipt_sha256'])
    value = np.load(descriptor['path'], mmap_mode='r')
    assert list(value.shape) == descriptor['shape'] and value.dtype.str == descriptor['dtype']
    return value


def inputs(a, intent):
    output, catalogs = [], {}
    for label, field in [('main262K', 'main_catalog'), ('wide1M', 'wide_catalog')]:
        descriptor = intent[field]; root = Path(descriptor['path']).parent
        a.stage(root.name); a.bind(descriptor['path'], descriptor['sha256']); catalog = read(descriptor['path'])
        catalogs[label] = catalog
        for recipe in catalog['recipes']:
            if recipe['kind'] == 'fine_parent_policy': output.append((label, recipe))
    main = {key(r): r for r in catalogs['main262K']['recipes']}
    for population, recipe in output:
        if population == 'wide1M':
            assert recipe['main_recipe_sha256'] == recipe_digest(main[recipe['recipe_key']])
    for descriptor in intent['upstream_audits']:
        a.bind(descriptor['path'], descriptor['sha256']); assert read(descriptor['path'])['status'] in ['complete', 'passed']
    assert len(output) == intent['expected_map_cases']
    return output, [p['name'] for p in catalogs['main262K']['populations']]


def axes(a, name, d):
    root = H/'cohorts-v1'/name; record = a.receipt(root)
    a.bind(root/'labels.json', record['files']['labels.json']); result = read(root/'labels.json')
    boundary = a.array(H/'static-evaluation-v2'/f'{name}-{d}d', 'query-boundary.bool.npy')
    result['boundary'] = np.where(boundary, 'boundary', 'interior').tolist()
    family = a.array(H/'evaluation-panels-v1'/name, 'query-family.npy')
    assert len(family) == len(np.unique(family)) == 2048
    return result


def summarize(components, coverage, mask):
    selected = components[mask]; cover = coverage[mask]; count = len(selected); assert count
    hit, within, outside = [selected[:, j] for j in range(3)]
    means = [math.fsum(v)/count for v in [hit, within, outside]]
    assert abs(math.fsum(means)-1) < 2e-13
    positive = cover > 1e-13; covered_mass = math.fsum(cover)
    return {'queries': count, 'hit_percent': 100*means[0], 'within_view_missed_percent': 100*means[1],
        'outside_view_missed_percent': 100*means[2], 'coverage_percent': 100*covered_mass/count,
        'conditional_recall_of_covered_mass_percent': 100*math.fsum(hit)/covered_mass if covered_mass > 1e-13 else None,
        'mean_query_conditional_recall_percent': 100*math.fsum(hit[positive]/cover[positive])/int(positive.sum()) if positive.any() else None,
        'queries_with_zero_coverage': int((~positive).sum()),
        'outside_dominated_query_percent': 100*float(np.mean(outside > within+1e-13)),
        'within_dominated_query_percent': 100*float(np.mean(within > outside+1e-13)),
        'tied_miss_components_query_percent': 100*float(np.mean(abs(outside-within) <= 1e-13)),
        'larger_mean_miss_component': 'outside_view' if means[2] > means[1]+1e-13 else 'within_view' if means[1] > means[2]+1e-13 else 'tie'}


def figures(out, rows, names):
    variants = [('main262K', 'mature_fine15', '262K references / parent200 local33'),
                ('main262K', 'long_local_fine15', '262K references / parent200 local100'),
                ('wide1M', 'mature_fine15', '1M references / parent200 local33')]
    colors = ['#247ba0', '#e09f3e', '#bcc5cc']; files = []
    for d in [2, 3]:
        fig, axs = plt.subplots(3, 2, figsize=(14, 13), sharex=True, sharey=True)
        for i, (population, label, title) in enumerate(variants):
            for j, budget in enumerate([15, 250]):
                ax = axs[i, j]
                for y, name in enumerate(names):
                    found = [r for r in rows if r['population'] == population and r['recipe'] == label and r['representation'] == name and r['dimension'] == d and r['budget'] == budget]
                    if not found:
                        ax.text(50, y, 'Unassessed', ha='center', va='center', color='#666'); continue
                    assert len(found) == 1; row = found[0]; left = 0.
                    for color, field in zip(colors, ['hit_percent', 'within_view_missed_percent', 'outside_view_missed_percent']):
                        ax.barh(y, row[field], left=left, height=.68, color=color); left += row[field]
                    ax.text(min(98, row['hit_percent']+1), y, f"{row['hit_percent']:.1f}% hit", va='center', fontsize=8)
                ax.set_yticks(range(len(names)), [LABELS.get(n, n) for n in names])
                ax.set_xlim(0, 100); ax.set_title(f'{title}\nB{budget}'); ax.grid(axis='x', alpha=.15)
                ax.set_axisbelow(True)
                if i == 2: ax.set_xlabel('Percentage of weighted source15 truth')
        axs[0, 0].invert_yaxis()
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
        fig.legend(handles, ['Recovered', 'In selected view, missed by map rank', 'Outside selected view'], loc='lower center', ncol=3, bbox_to_anchor=(.5, .045))
        fig.suptitle(f'{d}D fine-view recall: route ceiling versus within-view misses', fontsize=15)
        fig.text(.5, .018, '2,048 exposed development query families per case; population-specific source15 truth. Descriptive identity, no new inference.\nWithin-view misses combine layout, insertion and density. Paired model representations are not independent datasets.', ha='center', fontsize=9)
        fig.tight_layout(rect=[0, .085, 1, .96]); filename=f'route-loss-components-{d}d.png'; fig.savefig(out/filename, dpi=160); plt.close(fig); files.append(filename)
    return files


def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    a.bind(H/intent_name); intent = read(H/intent_name); write(out/'intent.json', intent)
    assert intent['status'] == 'registered_descriptive_decomposition_of_completed_development_evidence'
    specifications, names = inputs(a, intent); records, rows, groups = [], [], []
    for population, recipe in specifications:
        guard(); name, d, label = recipe['name'], recipe['dimension'], recipe['label']; case = f'{name}-{d}d'
        count = 262144 if population == 'main262K' else 1048576
        folder = out/population/case/label; folder.mkdir(parents=True)
        route = descriptor_array(a, recipe['reference_and_development_route'])
        fine = descriptor_array(a, recipe['development_fine_scores'])
        assert len(route) == count+2048 and fine.shape == (2048, 2)
        truthroot = H/('source-search-v1' if population == 'main262K' else 'wide-source-v2')/name
        ptr, ids, weights = [a.array(truthroot, f) for f in ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']]
        assert len(ptr) == 2049 and ptr[0] == 0 and ptr[-1] == len(ids) == len(weights)
        assert ids.min() >= 0 and ids.max() < count
        coverage = np.empty(2048)
        for q in range(2048):
            lo, hi = ptr[q:q+2]; assert abs(math.fsum(weights[lo:hi])-15) < 2e-11
            coverage[q] = math.fsum(float(m) for i, m in zip(ids[lo:hi], weights[lo:hi]) if route[i] == route[count+q])/15
        assert np.all(fine >= -1e-13) and np.all(fine <= coverage[:, None]+1e-13) and np.all(coverage <= 1+1e-13)
        components = np.stack([fine, coverage[:, None]-fine, np.broadcast_to(1-coverage[:, None], fine.shape)], axis=2)
        np.testing.assert_allclose(components.sum(2), 1, atol=2e-13, rtol=0)
        for f, value in [('components.f64.npy', components), ('coverage.f64.npy', coverage)]: np.save(folder/f, value)
        labels = axes(a, name, d); prefix = {'population': population, 'references': count, 'representation': name, 'dimension': d, 'recipe': label}
        for j, budget in enumerate([15, 250]):
            rows.append({**prefix, 'budget': budget, **summarize(components[:, j], coverage, np.ones(2048, bool))})
            for axis, values in labels.items():
                values = np.asarray(values)
                for group in np.unique(values):
                    mask = values == group
                    groups.append({**prefix, 'budget': budget, 'axis': axis, 'group': str(group), 'eligible': int(mask.sum()) >= 40,
                        'eligibility': 'assessable_descriptive' if mask.sum() >= 40 else 'unassessable_small_group',
                        **summarize(components[:, j], coverage, mask)})
        write(folder/'complete.json', {'status': 'complete', 'utc': now(), **prefix, 'queries': 2048,
            'source_truth_receipt_sha256': a.bind(truthroot/'complete.json'), 'recipe_sha256': recipe_digest(recipe),
            'route_descriptor': recipe['reference_and_development_route'], 'fine_score_descriptor': recipe['development_fine_scores'],
            'route_coverage_recomputed_from_population_specific_weighted_truth': True,
            'components': ['recovered', 'within_view_missed', 'outside_view_missed'],
            'files': {p.name: sha(p) for p in folder.glob('*.npy')}})
        records.append({'folder': str(folder), 'receipt_sha256': sha(folder/'complete.json')})
    assert len(records) == 40 and len(rows) == 80
    export(out/'all-case-components.csv', rows); export(out/'all-cohort-components.csv', groups)
    plots = figures(out, rows, names)
    allocated = sum(p.stat().st_blocks*512 for root in H.glob('route-loss-decomposition-*') if root.is_dir()
                    for p in root.rglob('*') if p.is_file())
    assert allocated < .25*2**30, 'route decomposition incremental cap'
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'map_cases': len(records), 'case_rows': len(rows), 'cohort_rows': len(groups), 'records': records, 'figures': plots,
        'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png']},
        'artifact_bytes': allocated, 'fresh_roles_closed': True, 'new_inference_or_recipe_selection': False, 'scope': intent['interpretation_limits']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', required=True)
    with threadpool_limits(limits=2): run(p.parse_args().intent_name)
