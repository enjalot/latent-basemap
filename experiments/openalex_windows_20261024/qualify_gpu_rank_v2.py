"""Scalar fixtures and full-panel agreement gate for accelerated map ranking."""
from .common import *
from .gpu_rank_v2 import exact_map_rank
from experiments.benchmark_20261019.metrics import score_exact
from experiments.benchmark_20261019.truth import array_sha256
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.tile_zoom_round2_20261022.score import load_ids, select_truth
from .scale_score import placed
import numpy as np
import time


def run():
    start = time.monotonic()
    regp = ROOT/'registrations/gpu-rank-qualification-v1.json'
    reg = read(regp)
    rng = np.random.default_rng(20261024)
    synthetic = []
    for dim in (2, 3):
        r = rng.normal(size=(131, dim))
        r[:24] = 0
        r[24:40] += 1e8
        q = np.r_[r[[0, 30, 90]], rng.normal(size=(8, dim))]
        qi = np.arange(len(q), dtype=np.int64)+1000
        qi[0] = -31
        ri = rng.permutation(np.arange(len(r), dtype=np.int64)-31)
        chosen, weights, offsets = [], [], [0]
        for row in range(len(q)):
            candidates = np.flatnonzero(ri != qi[row])
            take = candidates[:32] if row == 0 else rng.choice(candidates, 15, replace=False)
            chosen.extend(ri[take])
            weights.extend(np.full(len(take), 15/len(take)))
            offsets.append(len(chosen))
        truth = dict(offsets=np.array(offsets, np.int64), ids=np.array(chosen, np.int64), weights=np.array(weights),
            query_ids_sha256=array_sha256(qi), reference_ids_set_sha256=array_sha256(np.sort(ri)))
        oracle = score_exact(q, r, qi, ri, truth, scaled_fractions=(.0001, .001, .01))
        observed = exact_map_rank(q, r, qi, ri, truth, query_batch=4)
        for key in ('rank_strictly_closer', 'rank_tie_count', 'map_top15_reference_positions', 'map_top15_distance_squared'):
            np.testing.assert_array_equal(observed[key], oracle[key])
        replay = exact_map_rank(q, r, qi, ri, truth, query_batch=1)
        for key in ('rank_strictly_closer', 'rank_tie_count', 'map_top15_reference_positions', 'map_top15_distance_squared'):
            np.testing.assert_array_equal(replay[key], observed[key])
        synthetic.append(dict(dimension=dim, queries=len(q), references=len(r),
            duplicates_and_expanded_truth=True, self_exclusion=True, large_offset=True, different_query_batches_bitwise=True))
    manifest = read(ROOT/'data/scale2m/manifest.json')
    tp = (PRIOR/'truth/openalex-denseon/heldout-1000000').resolve()
    metadata, arrays = _load_truth_panel(tp)
    qi, ri = load_ids('openalex-denseon', 'dev_queries'), load_ids('openalex-denseon', 'ref_heldout')
    truth = select_truth(metadata, arrays, np.arange(4096), qi)
    records = []
    for name, method in reg['cases']:
        sp = ROOT/'scale-scores'/name/method/'heldout-1000000/summary.json'
        score = read(sp)
        assert score['status'] == 'complete' and score['scalar_ranks_and_top15_passed']
        q, _ = placed(name, method, 'dev_queries', 4096)
        r, _ = placed(name, method, 'ref_heldout', 1000000)
        result = exact_map_rank(q, r, qi, ri, truth)
        for key in ('rank_strictly_closer', 'rank_tie_count', 'map_top15_reference_positions', 'map_top15_distance_squared'):
            binding = score['arrays'][key]
            assert bind(binding['path']) == binding
            np.testing.assert_array_equal(result[key], np.load(binding['path']))
        records.append(dict(name=name, method=method, exact_full4096_against1m_agreement=True,
            score=bind(sp), cuda=result['cuda_receipt'], original_score_seconds=score['elapsed_seconds']))
    write(ROOT/'reports/gpu-rank-qualification-v2.json', dict(status='passed', synthetic=synthetic, real_panels=records,
        core=bind(Path(__file__).with_name('gpu_rank_v2.py')), source=bind(Path(__file__)), registration=bind(regp),
        supersedes_failed_job=bind(ROOT/'jobs/gpu-rank-qualification/receipt.json'), revision='Correct NumPy int64 maximum property access; no numeric formula changed.', protected_roles_opened=False, elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('GPU RANK QUALIFIED', [(r['method'], r['cuda']['seconds']) for r in records], flush=True)


if __name__ == '__main__':
    run()
