"""Quantify the remaining headroom from resolving nearest-anchor collisions."""
from .common import *
from .scale_readout import load
from .scale_score import placed
from experiments.tile_zoom_round2_20261022.score import load_ids
import numpy as np
import sys
import time


def run(name, method, panel):
    start = time.monotonic()
    sp = ROOT/'scale-scores'/name/method/panel/'summary.json'
    summary, arrays = load(sp)
    q, _ = placed(name, method, 'dev_queries', 4096)
    if panel == 'heldout-1000000':
        r, _ = placed(name, method, 'ref_heldout', 1000000)
        ri = load_ids('openalex-denseon', 'ref_heldout')
    else:
        assert panel == 'projection-8000000'
        r, _ = placed(name, method, 'proj_8m', 8000000)
        ri = load_ids('openalex-denseon', 'proj_8m')
    # Coordinate identity is checked in FP64 so +0/-0 are canonicalized.
    r = np.asarray(r, dtype=np.float64).copy()
    q = np.asarray(q, dtype=np.float64).copy()
    r[r == 0] = 0
    q[q == 0] = 0
    dtype = np.dtype((np.void, r.dtype.itemsize*r.shape[1]))
    keys, count = np.unique(r.view(dtype).ravel(), return_counts=True)
    qkeys = q.view(dtype).ravel()
    ix = np.searchsorted(keys, qkeys)
    exists = (ix < len(keys)) & (keys[np.minimum(ix, len(keys)-1)] == qkeys)
    zero_count = np.where(exists, count[np.minimum(ix, len(keys)-1)], 0)
    order = np.argsort(ri, kind='stable')
    positions = order[np.searchsorted(ri[order], arrays['truth_ids'])]
    np.testing.assert_array_equal(ri[positions], arrays['truth_ids'])
    offsets = arrays['truth_offsets']
    rows = np.repeat(np.arange(4096), np.diff(offsets))
    zero = np.all(r[positions] == q[rows], axis=1)
    zero_mass = np.bincount(rows, weights=arrays['truth_weights']*zero, minlength=4096)/15
    upper = np.zeros(4096, np.float64)
    tie_affected = np.zeros(4096, bool)
    for row in range(4096):
        a, b = offsets[row:row+2]
        strict, ties = arrays['rank_strictly_closer'][a:b], arrays['rank_tie_count'][a:b]
        mass = arrays['truth_weights'][a:b]
        full = strict+ties <= 15
        boundary = (strict < 15) & ~full
        upper[row] = mass[full].sum()/15
        if boundary.any():
            s = np.unique(strict[boundary])
            t = np.unique(ties[boundary])
            assert len(s) == len(t) == 1
            remaining = 15-int(s[0])
            upper[row] += np.sort(mass[boundary])[::-1][:remaining].sum()/15
            tie_affected[row] = True
    current = arrays['recall'][:, 0]
    assert np.all(upper >= current-1e-12)
    for row in (0, 2048, 4095):
        assert int(zero_count[row]) == int(np.all(r == q[row], axis=1).sum())
    out = ROOT/'reports/tie-diagnostics'/name/method/panel
    out.mkdir(parents=True)
    paths = {}
    for key, value in [('query_zero_distance_reference_count', zero_count), ('source_mass_at_zero_distance', zero_mass),
                       ('oracle_cutoff_tie_B15', upper), ('tie_affected_queries', tie_affected)]:
        path = out/f'{key}.npy'
        assert not path.exists()
        np.save(path, value)
        paths[key] = bind(path)
    write(out/'summary.json', dict(status='complete', score=bind(sp), reference_panel=panel,
        B15=float(current.mean()), oracle_B15_with_favorable_cutoff_tie_breaking=float(upper.mean()),
        oracle_tie_headroom=float((upper-current).mean()),
        zero_distance_reference_count_quantiles=np.quantile(zero_count, [0, .5, .9, .95, 1]).tolist(),
        query_fraction_zero_distance_bucket_over_15=float((zero_count > 15).mean()),
        mean_source15_mass_at_zero_distance=float(zero_mass.mean()),
        query_fraction_with_source_mass_in_cutoff_tie=float(tie_affected.mean()),
        interpretation='Diagnostic upper bound for oracle resolution of existing cutoff ties, not an achieved result or a bound on arbitrary local rearrangement. Source truth is used only for evaluation.',
        arrays=paths, registration=bind(ROOT/'registrations/tie-diagnostics-v1.json'), source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('TIE HEADROOM', name, method, panel, current.mean(), upper.mean(), zero_mass.mean(), flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
