"""Descriptive budget curves of fixed maps; no threshold selection or new fits."""
import csv
import gzip
import io
import numpy as np
from common import H, guard, read
from depth_resolution_math import Inputs, PANELS, Q
from depth_wide_math import allocated, TRUTH

PREFIX = 'depth-zoom-curve-'
BUDGETS = [15, 60, 125, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000]
MAPS = ['fine16', 'fine64_route_only', 'fine64_refit', 'parent263', 'flat413', 'flat563']
PAIRS = [('fine64_refit', 'fine16'), ('fine64_refit', 'fine64_route_only'),
         ('fine16', 'parent263'), ('fine64_refit', 'parent263'),
         ('fine16', 'flat413'), ('fine64_refit', 'flat413'),
         ('parent263', 'flat413'), ('parent263', 'flat563')]
POPULATIONS = {'main':262144, 'wide':1048576}


def bytes_guard(admission=False):
    guard(); used = allocated([p for p in H.glob(PREFIX+'*') if p.is_dir()])
    assert used < .03*2**30, 'Dense curve artifact allowance0.03GiB'
    if admission:
        reserved = 100*2**20
        for prefix, cap in [('depth-wide-', .4), ('depth-context-', .2), ('depth-retained-', .06)]:
            reserved += max(0, cap*2**30-allocated([p for p in H.glob(prefix+'*') if p.is_dir()]))
        total = allocated([H]); assert total+max(0, .03*2**30-used)+reserved < 80*2**30
        return dict(campaign_bytes=total, curve_bytes=used, remaining_other_studies_and_closure_reserve_bytes=int(reserved))
    return used


def inputs(a, population, name, dimension):
    key = f'{name}-{dimension}d'; nref = POPULATIONS[population]
    if population == 'main':
        fine = H/'backbone-hierarchy-evaluation-v1'/key
        depth = H/'depth-resolution-evaluation-v1'/key
        route64root = H/'depth-resolution-source-v1'/key
        parent = H/'large-evaluation-v1'/key
        source = H/'source-search-v1'/name
        specs = {'fine16':(fine, 'per-view-raw.f32.npy'), 'fine64_refit':(depth, 'per-view64-raw.f32.npy'),
                 'parent263':(parent, 'flat263-long-projected.f32.npy'),
                 'flat413':(fine, 'flat413-long-projected.f32.npy'), 'flat563':(depth, 'flat563-projected.f32.npy')}
        legacy = {'parent263':(parent, 'flat263-long-recall.f64.npy'),
                  'flat413':(fine, 'flat413_long-recall.f64.npy')}
        old_budgets = [15, 250, 2000, 16000]
    else:
        wide = H/'hierarchy-wide-extension-evaluation-v2'/key
        fine = wide/'fine263long'; depth = H/'depth-wide-evaluation-v1'/key
        route64root = H/'depth-wide-local-v1'/key
        source = H/'wide-source-v2'/name
        specs = {'fine16':(fine, 'per-view-raw.f32.npy'), 'fine64_refit':(route64root, 'per-view64-raw.f32.npy'),
                 'parent263':(wide, 'flat263_long-projected.f32.npy'),
                 'flat413':(wide, 'flat413_long-projected.f32.npy'),
                 'flat563':(H/'depth-wide-flat-v1'/key, 'flat563-projected.f32.npy')}
        legacy = {'parent263':(wide, 'flat263_long-recall.f64.npy')}
        old_budgets = [15, 250, 2000, 16000, 64000]
    points = {label:a.array(root, filename) for label, (root, filename) in specs.items()}
    points['fine64_route_only'] = points['fine16']
    routes = {'fine16':a.array(fine, 'route.u8.npy'), 'fine64_refit':a.array(route64root, 'route64.u8.npy')}
    routes['fine64_route_only'] = routes['fine64_refit']
    np.testing.assert_array_equal(routes['fine64_refit']//4, routes['fine16'])
    for array in points.values(): assert array.shape == (nref+Q, dimension) and np.isfinite(array).all()
    for label in MAPS:
        if label not in legacy: legacy[label] = (depth, label+'-recall.f64.npy')
    old_scores = {label:a.array(root, filename) for label, (root, filename) in legacy.items()}
    truth = tuple(a.array(source, filename) for filename in TRUTH)
    a.receipt(depth); a.receipt(H/'large-maps-v1'/key)
    assert len(truth[0]) == Q+1 and np.all(truth[1] < nref)
    return dict(nref=nref, points=points, routes=routes, truth=truth, old_scores=old_scores,
                old_budgets=old_budgets,
                inherited_cost_receipt=dict(path=str(depth/'complete.json'), sha256=a.bind(depth/'complete.json')),
                parent_fit_receipt=dict(path=str(H/'large-maps-v1'/key/'complete.json'), sha256=a.bind(H/'large-maps-v1'/key/'complete.json')))


def cohort_labels(a, name, dimension):
    roles = H/'evaluation-panels-v1'/name; r = a.receipt(roles)
    families = a.array(roles, 'query-family.npy', r); assert len(np.unique(families)) == Q
    root = H/'cohorts-v1'/name; c = a.receipt(root)
    assert c['role_receipt_sha256'] == a.bind(roles/'complete.json')
    a.bind(root/'labels.json', c['files']['labels.json']); labels = read(root/'labels.json')
    boundary = a.array(H/'static-evaluation-v2'/f'{name}-{dimension}d', 'query-boundary.bool.npy')
    labels['boundary'] = np.where(boundary, 'boundary', 'interior').tolist()
    return labels


def compressed_rows(path, rows):
    assert rows
    with path.open('xb') as stream:
        with gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding='utf8', newline='') as text:
                writer = csv.DictWriter(text, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def read_compressed(path):
    with gzip.open(path, 'rt', newline='') as stream: return list(csv.DictReader(stream))
