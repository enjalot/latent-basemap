"""Fixed-window source coverage and loading on the exact large reference panels."""
from .common import *
from .scale_geometry import Rectangles
from .graph_hierarchy import lower_tail
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.metrics import _validate_truth
from experiments.benchmark_20261019.review_development_reports import bootstrap
from experiments.tile_zoom_round2_20261022.score import load_ids, select_truth
from experiments.tile_zoom_round2_20261022.sources import catalog
import numpy as np
import sys
import time


def run(name, panel):
    start = time.monotonic()
    regp = ROOT/'registrations/additional-owner-diagnostics-v1.json'
    assert [name, panel] in read(regp)['cases']
    fp = ROOT/'fits'/name/'fit.json'
    fit = read(fp)
    p = read(fit['partition']['path'])
    manifest = read(ROOT/'data/scale2m/manifest.json')
    parent = manifest['parents'][str(p['dimension'])]
    if 'coarse_parent' in fit:
        coarse = read(fit['coarse_parent']['path'])
        parent = dict(roles={r: v['coordinates'] for r, v in coarse['roles'].items()})
    geometry = Rectangles(p)
    bindings = {}
    def owners(role):
        binding = parent['roles'][role]
        assert bind(binding['path']) == binding
        bindings[role] = binding
        x = np.load(binding['path'], mmap_mode='r')
        value = np.empty((len(x), x.shape[1]+1), np.int64)
        for first in range(0, len(x), 262144):
            last = min(first+262144, len(x))
            value[first:last] = geometry.route(x[first:last])[0]
        return value
    qo = owners('dev_queries')
    qi = load_ids('openalex-denseon', 'dev_queries')
    if panel == 'heldout-1000000':
        ro = owners('ref_heldout')
        ri = load_ids('openalex-denseon', 'ref_heldout')
    elif panel == 'projection-8000000':
        ro = owners('proj_8m')
        ri = load_ids('openalex-denseon', 'proj_8m')
    else:
        assert panel == 'mixed-10000000'
        ro = np.concatenate((owners('train_2m'), owners('proj_8m')))
        ri = np.r_[load_ids('openalex-denseon', 'train_2m'), load_ids('openalex-denseon', 'proj_8m')]
    tp = (PRIOR/'truth/openalex-denseon'/panel).resolve()
    review = read(tp/'review.json')
    assert review['status'] == 'passed' and bind(tp/'truth.json') == review['metadata']
    metadata, raw = _load_truth_panel(tp)
    # Match the scorer's canonical int64 stable-ID representation before hashing.
    qi, ri = np.asarray(qi, np.int64), np.asarray(ri, np.int64)
    assert len(ri) == metadata['reference_count']
    truth = select_truth(metadata, raw, np.arange(4096), qi)
    offsets, ids, mass = _validate_truth(truth, qi, ri)
    order = np.argsort(ri, kind='stable')
    positions = np.searchsorted(ri[order], ids)
    assert (positions < len(ri)).all()
    positions = order[positions]
    np.testing.assert_array_equal(ri[positions], ids)
    rows = np.repeat(np.arange(4096), np.diff(offsets))
    same = np.all(ro[positions] == qo[rows], axis=1)
    coverage = np.bincount(rows, weights=mass*same, minlength=4096)/15
    dtype = np.dtype((np.void, ro.dtype.itemsize*ro.shape[1]))
    reference_keys = np.ascontiguousarray(ro).view(dtype).ravel()
    query_keys = np.ascontiguousarray(qo).view(dtype).ravel()
    unique, counts = np.unique(reference_keys, return_counts=True)
    locations = np.searchsorted(unique, query_keys)
    in_range = locations < len(unique)
    matches = in_range & (unique[np.minimum(locations, len(unique)-1)] == query_keys)
    loaded = np.where(matches, counts[np.minimum(locations, len(unique)-1)], 0)
    for row in (0, 2048, 4095):
        assert int(loaded[row]) == int(np.all(ro == qo[row], axis=1).sum())
        a, b = offsets[row:row+2]
        assert abs(float(coverage[row])-sum(float(mass[j]) for j in range(a, b) if np.array_equal(ro[positions[j]], qo[row]))/15) < 1e-12
    anchors = np.load(manifest['anchors']['dev_queries']['neighbors']['path'], mmap_mode='r')
    training_owner = np.load(p['owner']['path'])
    anchor_coverage = ((training_owner[anchors] == qo[:, 1, None]) & (qo[:, 0, None] == 0)).mean(axis=1)
    group_binding = catalog()['openalex-denseon']['query_roles']['dev_queries']['groups']
    assert bind(group_binding['path']) == group_binding
    groups = np.load(group_binding['path'])
    out = ROOT/'reports/owner-diagnostics'/p['name']/panel
    assert not out.exists()
    out.mkdir(parents=True)
    arrays = {}
    for key, value in [('source15_coverage', coverage), ('loaded_references', loaded),
                       ('truth_same_owner', same), ('anchor15_coverage', anchor_coverage)]:
        path = out/f'{key}.npy'
        np.save(path, value)
        arrays[key] = bind(path)
    write(out/'summary.json', dict(status='complete', partition=fit['partition'], reference_panel=panel,
        source_coordinates=bindings, truth=bind(tp/'truth.json'), reference_count=len(ri), query_count=4096,
        source15_coverage=dict(mean=float(coverage.mean()), ci95=bootstrap(coverage, groups).tolist(),
            bottom10_mean=lower_tail(coverage), quantiles=np.quantile(coverage, [0, .05, .5, .95, 1]).tolist(),
            zero_fraction=float((coverage == 0).mean())),
        loaded_references=dict(mean=float(loaded.mean()), quantiles=np.quantile(loaded, [0, .05, .5, .95, 1]).tolist()),
        exact_training_anchor15_mean_coverage=float(anchor_coverage.mean()),
        interpretation='Source mass available inside immutable owner; this bounds owner-only recall, not unrestricted global recall, which can include cross-owner neighbors.',
        arrays=arrays, scalar_owner_counts_and_source_mass_replayed=True, source=bind(Path(__file__)),
        registration=bind(regp), protected_roles_opened=False, elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('OWNER DIAGNOSTICS', p['name'], panel, coverage.mean(), loaded.mean(), flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
