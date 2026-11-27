"""Registered M2 training footprints and parent/child canonical endpoint motion."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_r4_truth_v1 import bundle


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def describe(values):
    x = np.asarray(values, np.float64)
    valid = x[np.isfinite(x)]
    return dict(rows=len(x), finite_rows=len(valid), nan=int(np.isnan(x).sum()),
        mean=None if not len(valid) else float(valid.mean()),
        rms=None if not len(valid) else float(np.sqrt(np.mean(valid*valid))),
        quantiles=None if not len(valid) else {str(p): float(np.quantile(valid, p, method='higher')) for p in (.5, .9, .95, .99)},
        maximum=None if not len(valid) else float(valid.max()),
        convention='Descriptive finite population, NumPy higher quantiles; no cross-fit uncertainty.')


def population_counts(paths):
    counts = np.zeros(4369, np.int64)
    counts[0] = len(paths)
    for depth in range(3):
        counts += np.bincount(paths[:, depth], minlength=4369)
    return counts


def footprints(books, out):
    roots = {role: array(books['normalized'][role]['root']) for role in ('train', 'reference', 'calibration', 'query')}
    reports = {}
    for router in ('RQ', 'URT'):
        active = array(books['registries'][router]['active'])
        paths = {role: array(books['routes'][router][role]['paths']) for role in roots}
        lower = np.full((4369, 2), np.inf)
        upper = np.full((4369, 2), -np.inf)
        lower[0] = roots['train'].min(axis=0)
        upper[0] = roots['train'].max(axis=0)
        for depth in range(3):
            for dim in range(2):
                np.minimum.at(lower[:, dim], paths['train'][:, depth], roots['train'][:, dim])
                np.maximum.at(upper[:, dim], paths['train'][:, depth], roots['train'][:, dim])
        count = {role: population_counts(p) for role, p in paths.items()}
        nodes = np.flatnonzero(active)
        rows = []
        for node in nodes:
            depth = 0 if node == 0 else 1 if node < 17 else 2 if node < 273 else 3
            parent = None if node == 0 else 0 if depth == 1 else 1+(int(node)-17)//16 if depth == 2 else 17+(int(node)-273)//16
            record = dict(prefix=int(node), depth=depth, parent=parent,
                lower=lower[node].tolist(), upper=upper[node].tolist(),
                training_rows=int(count['train'][node]), clean_reference_payload=int(count['reference'][node]),
                area=float(np.prod(upper[node]-lower[node])), panels={})
            for role in ('calibration', 'query'):
                member = np.ones(len(roots[role]), bool) if depth == 0 else paths[role][:, depth-1] == node
                inside = np.all((roots[role] >= lower[node]) & (roots[role] <= upper[node]), axis=1)
                nmember, ninside = int(member.sum()), int(inside.sum())
                spill = int((member & ~inside).sum())
                false = int((~member & inside).sum())
                record['panels'][role] = dict(total_rows=len(member), eligible_members=nmember,
                    inside_AABB=ninside, members_outside_AABB=spill, unrelated_inside_AABB=false,
                    spill_fraction=None if not nmember else spill/nmember,
                    false_inclusion_fraction=None if not ninside else false/ninside)
            rows.append(record)
        destination = out/'retained'/f'{router}-training-footprints.json'
        write(destination, dict(nodes=rows, active=books['registries'][router]['active'],
            boundary='Closed FP64-promoted training-root axis bounds, min/max of all members; zero-area footprints retained.',
            scope='Training-only descriptive AABBs, frozen before dev outcomes; evaluated without adjusting bounds. Raw-prefix memberships for each named active node, including ancestor membership; no point-request fallback substitution. Payload includes all stored clean references before per-query family exclusion. No arbitrary-region selector or spatial zoom claim.'))
        reports[router] = bind(destination)
    return reports


def radii(root, coordinates, paths, active):
    """Two-pass FP64 centroid/RMS Euclidean radius for each fixed parent view."""
    result = np.full(4369, np.nan)
    raw_radius = np.full(4369, np.nan)
    counts = population_counts(paths)
    for depth in range(4):
        labels = np.zeros(len(root), np.int64) if depth == 0 else paths[:, depth-1]
        xy = np.asarray(root if depth == 0 else coordinates[:, depth-1], np.float64)
        sums = np.stack([np.bincount(labels, weights=xy[:, k], minlength=4369) for k in range(2)], axis=1)
        present = np.unique(labels)
        mean = np.zeros((4369, 2), np.float64)
        mean[present] = sums[present]/counts[present, None]
        delta = xy-mean[labels]
        square = np.bincount(labels, weights=np.square(delta).sum(axis=1), minlength=4369)
        selected = present[active[present]]
        raw_radius[selected] = np.sqrt(square[selected]/counts[selected])
        result[selected] = np.maximum(raw_radius[selected], 1e-6)
    return result, raw_radius, counts


def placed(root, coordinates, selected_depth):
    value = root.copy()
    rows = np.flatnonzero(selected_depth > 0)
    value[rows] = coordinates[rows, selected_depth[rows]-1]
    return value


def navigation(spec, books, projection, cohorts, out):
    paths = {role: array(books['routes']['RQ'][role]['paths']) for role in ('query', 'reference')}
    root = {role: array(books['normalized'][role]['root']) for role in paths}
    counts = {role: population_counts(value) for role, value in paths.items()}
    active = array(books['registries']['RQ']['active'])
    selections = {role: {0: dict(prefix=np.zeros(len(root[role]), np.int64), depth=np.zeros(len(root[role]), np.int64))} for role in paths}
    for role in paths:
        for level in (1, 2, 3):
            selections[role][level] = {key: array(value) for key, value in cohorts['selections']['RQ'][str(level)][role].items()}
    records = {}
    for name, saved in projection['coordinates'].items():
        coordinates = {role: array(saved[role]) for role in paths}
        radius, raw_radius, reference_counts = radii(root['reference'], coordinates['reference'], paths['reference'], active)
        folder = out/'retained'/name
        folder.mkdir()
        write(folder/'parent-radii.json', bundle(folder/'parent-radii.npz', dict(radius=radius, raw_radius=raw_radius, reference_count=reference_counts,
            definition='Per named active parent: FP64 two-pass centroid and RMS Euclidean radius of full frozen clean1M parent-member reference coordinates; floor1e-6. Native root units. Empty parent gives NaN; no recalibration at arrival. This fixed population radius includes every stored reference; retrieval exclusions remain separate.')))
        item = dict(parent_radii=bind(folder/'parent-radii.json'), transitions={})
        for role in paths:
            previous = root[role]
            for level in (1, 2, 3):
                before = selections[role][level-1]
                after = selections[role][level]
                current = placed(root[role], coordinates[role], after['depth'])
                movement = np.sqrt(np.square(current.astype(np.float64)-previous.astype(np.float64)).sum(axis=1))
                parent_radius = radius[before['prefix']]
                normalized = movement/parent_radius
                changed = before['prefix'] != after['prefix']
                if np.any(movement[~changed] != 0):
                    raise ValueError('Unchanged selected view changed canonical endpoint')
                ancestor = after['prefix'].copy()
                ancestor_depth = after['depth'].copy()
                for _ in range(3):
                    up = ancestor_depth > before['depth']
                    d3 = up & (ancestor_depth == 3)
                    d2 = up & (ancestor_depth == 2)
                    d1 = up & (ancestor_depth == 1)
                    ancestor[d3] = 17 + (ancestor[d3]-273)//16
                    ancestor[d2] = 1 + (ancestor[d2]-17)//16
                    ancestor[d1] = 0
                    ancestor_depth[up] -= 1
                if not np.array_equal(ancestor, before['prefix']):
                    raise ValueError('Requested-level switch is not nested')
                panel = dict(absolute_movement=movement, normalized_movement=normalized,
                    parent_radius=parent_radius, before_prefix=before['prefix'], after_prefix=after['prefix'])
                label = f'{role}-L{level-1}-L{level}'
                write(folder/(label+'.json'), bundle(folder/(label+'.npz'), panel))
                visibility = {}
                for population, count in counts.items():
                    before_count = count[before['prefix']]
                    after_count = count[after['prefix']]
                    # Prefix ancestry plus actual counts proves child inclusion;
                    # this is a member-set change, not coordinate displacement.
                    if np.any(after_count > before_count):
                        raise ValueError('Child visibility exceeds parent population')
                    visibility[population] = dict(parent_members=describe(before_count), child_members=describe(after_count),
                        disappeared=describe(before_count-after_count), appeared=describe(np.zeros(len(before_count))),
                        query_or_reference_record_weighted=True)
                item['transitions'][label] = dict(arrays=bind(folder/(label+'.json')), rows=len(movement),
                    changed_view_rows=int(changed.sum()), unchanged_view_rows=int((~changed).sum()),
                    absolute=describe(movement), normalized=describe(normalized),
                    changed_only_absolute=describe(movement[changed]), changed_only_normalized=describe(normalized[changed]),
                    empty_parent_rows=int(np.isnan(parent_radius).sum()), floored_parent_rows=int((raw_radius[before['prefix']] < 1e-6).sum()),
                    visibility=visibility)
                previous = current
        write(folder/'summary.json', item)
        records[name] = bind(folder/'summary.json')
        write(out/'progress.json', dict(completed_heads=list(records)))
    return records


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        books = read(spec['books_result'])['result']
        projection = read(spec['projection_result'])['result']
        cohorts = read(spec['cohorts_result'])['result']
        f = footprints(books, out)
        n = navigation(spec, books, projection, cohorts, out)
        write(out/'result.json', dict(status='complete', result=dict(footprints=f, navigation=n,
            scientific=spec['scientific'], books=bind(spec['books_result']), projection=bind(spec['projection_result']),
            scope='Mandatory saved-artifact endpoint/footprint diagnostics, not a new fit or primary gate. Six C/A/U quarter/final heads at root and all requested levels. Query and reference populations separately, absolute native displacement and parent-normalized displacement. Nested eligibility visibility counts include all stored points before per-query self/family removal. Sibling correspondence N/A because disjoint; no camera interpolation, source-neighbor continuity or arbitrary-viewport utility claim.'), elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
