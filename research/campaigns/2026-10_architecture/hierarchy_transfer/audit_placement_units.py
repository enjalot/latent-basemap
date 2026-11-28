"""Code/literature applicability and synthetic operator checks after frame results.

No map fitting, query placement, quality scoring or new candidate is performed.
Actual training alignment scales parameterize identical synthetic displacement
grids; those grids are not sampled optimizer trajectories or corpus statistics.
"""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit
from report_metric import export

INTENT = 'placement-units-operator-intent-v1.json'


def gradient(delta, a, b, epsilon, attraction):
    squared = np.sum(delta*delta, axis=1); coefficient = np.zeros(len(delta)); live = squared > 0
    z = squared[live]
    coefficient[live] = (-2*a*b*z**(b-1)/(1+a*z**b) if attraction else 2*b/((epsilon+z)*(1+a*z**b)))
    return coefficient[:, None]*delta


def update(delta, a, b, epsilon, cap, alpha, attraction):
    return delta+alpha*np.clip(gradient(delta, a, b, epsilon, attraction), -cap, cap)


def scalar_checks(a, b):
    # Derivative of log(1-q), evaluated independently by central differences.
    points = np.array([[.1, .2], [.6, -.8], [2., 3.], [.03, -.04]], np.float64)
    def log_complement(x):
        z = float(np.dot(x, x)); return np.log(a)+b*np.log(z)-np.log1p(a*z**b)
    numerical = np.empty_like(points)
    for i, x in enumerate(points):
        for j in range(2):
            h = 1e-5*np.linalg.norm(x); plus, minus = x.copy(), x.copy(); plus[j] += h; minus[j] -= h
            numerical[i, j] = (log_complement(plus)-log_complement(minus))/(2*h)
    correct = gradient(points, a, b, 0., False)
    np.testing.assert_allclose(correct, numerical, rtol=2e-8, atol=2e-9)
    radius = np.linalg.norm(points, axis=1)
    printed = (2*b/(radius**(2*b)*(1+a*radius**(2*b))))[:, None]*points
    assert np.max(np.abs(printed-correct)) > .1
    # The paper's two-moving-endpoint contraction condition is different from
    # an isolated unclipped positive update with a frozen reference.
    exposure = np.array([-3., -2., -1.5, -1., -.5, 0., .5])
    one = np.abs(1+exposure); two = np.abs(1+2*exposure)
    np.testing.assert_array_equal(one < 1, (exposure > -2) & (exposure < 0))
    np.testing.assert_array_equal(two < 1, (exposure > -1) & (exposure < 0))
    assert one[2] == .5 and two[2] == 2.
    # Axiswise clipping is not invariant to rotation, even with identical RNG.
    rotation = np.array([[1., -1.], [1., 1.]])/np.sqrt(2)
    delta = np.array([[.006, .008]])
    raw = np.clip(gradient(delta, a, b, .001, False), -4, 4)@rotation
    moved = np.clip(gradient(delta@rotation, a, b, .001, False), -4, 4)
    clipping_error = float(np.max(np.abs(raw-moved))); assert clipping_error > .01
    return {'status': 'passed', 'repulsive_derivative_max_error': float(np.max(np.abs(correct-numerical))),
        'main_text_equation12_vs_appendix25_discrepancy_max_error': float(np.max(np.abs(printed-correct))),
        'frozen_one_endpoint_unclipped_contraction': '-2 < alpha*f_a < 0',
        'two_moving_endpoints_unclipped_contraction': '-1 < alpha*f_a < 0',
        'alpha_f_minus1p5_distance_ratios': {'frozen_reference': .5, 'both_moving': 2.},
        'axiswise_clipping_rotation_counterexample_max_error': clipping_error,
        'scope': 'Single isolated pair and real-arithmetic algebra; not a full SGD trajectory or a fidelity result. Runtime repulsion additionally has epsilon=.001.'}


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); audit = Audit()
    audit.bind(H/INTENT); intent = read(H/INTENT); write(out/'intent.json', intent)
    assert intent['status'] == 'post_completed_frame_operator_diagnostic_not_quality_experiment'
    for path, digest in intent['completed_source_bindings'].items(): audit.bind(path, digest)
    audit.stage('placement-frame-audit-v2'); audit.stage('local-maps-v2')
    from projection import LEGACY
    from umap_frozen_transform import ul, uu, scalar_gradient_fixture
    for p in [LEGACY/'umap_frozen_transform.py', LEGACY/'umap_query_parallel.py', Path(ul.__file__), Path(uu.__file__)]: audit.bind(p)
    a, b = uu.find_ab_params(1., .1); assert .8 < b < 1 and a > 1
    checks = scalar_checks(a, b); checks['actual_default_kernel_scalar_epoch_replay'] = scalar_gradient_fixture()
    points = np.array([[.123, .456], [.789, -.321]], np.float32); seed = np.array([345, 781, 1873], np.int64)
    raw_rng = ul._initialize_euclidean_compatibility(points, seed, False, None, 32)['rng_state_per_sample']
    changed_rng = ul._initialize_euclidean_compatibility(points+np.array([2., 0.], np.float32), seed, False, None, 32)['rng_state_per_sample']
    assert np.all(np.any(raw_rng != changed_rng, axis=1))
    checks['translation_changes_actual_coordinate_derived_initial_RNG_for_both_probes'] = True
    records, grids = [], {}
    for d in [2, 3]:
        rng = np.random.default_rng(intent['synthetic_seed']+d)
        directions = rng.normal(size=(16, d)); directions /= np.linalg.norm(directions, axis=1)[:, None]
        delta = (np.geomspace(1e-5, 1e2, 64)[:, None, None]*directions[None, :, :]).reshape(-1, d)
        grids[d] = np.vstack([np.zeros((1, d)), delta])
    for name in intent['panels']:
        for d in [2, 3]:
            root = H/'local-maps-v2'/f'{name}-{d}d'; receipt = audit.receipt(root); assert len(receipt['fits']) == 16
            delta = grids[d]; raw_squared = np.sum(delta*delta, axis=1)
            for w, fit in enumerate(receipt['fits']):
                guard(); s = float(fit['alignment']['scale']); assert s > 0 and np.isfinite(s)
                scaled_a, scaled_epsilon, scaled_alpha, scaled_clip = a/s**(2*b), .001*s*s, .25*s*s, 4/s
                q = 1/(1+a*raw_squared**b); qs = 1/(1+scaled_a*np.sum((s*delta)**2, axis=1)**b)
                np.testing.assert_allclose(q, qs, atol=3e-15, rtol=3e-15)
                for attraction in [True, False]:
                    original = update(delta, a, b, .001, 4., .25, attraction)
                    compensated = update(s*delta, scaled_a, b, scaled_epsilon, scaled_clip, scaled_alpha, attraction)/s
                    unchanged = update(s*delta, a, b, .001, 4., .25, attraction)/s
                    np.testing.assert_allclose(compensated, original, atol=2e-12, rtol=2e-13)
                    records.append({'representation': name, 'dimension': d, 'window': w, 'training_alignment_scale': s,
                        'operator': 'attraction' if attraction else 'repulsion', 'synthetic_displacements': len(delta),
                        'compensated_max_coordinate_error': float(np.max(np.abs(compensated-original))),
                        'unchanged_parameter_max_coordinate_difference': float(np.max(np.abs(unchanged-original))),
                        'scaled_a': scaled_a, 'scaled_alpha0': scaled_alpha, 'scaled_epsilon': scaled_epsilon, 'scaled_clip': scaled_clip})
    assert len(records) == 512
    export(out/'training-scale-unit-checks.csv', records); write(out/'operator-checks.json', checks)
    write(out/'bindings.json', audit.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'training_windows': 256, 'operator_checks': len(records), 'synthetic_pair_updates': sum(r['synthetic_displacements'] for r in records),
        'a': a, 'b': b, 'production_alpha0': .25, 'production_epsilon': .001, 'production_axis_clip': 4.,
        'maximum_compensated_error': max(r['compensated_max_coordinate_error'] for r in records),
        'unchanged_parameters_difference_range': [min(r['unchanged_parameter_max_coordinate_difference'] for r in records), max(r['unchanged_parameter_max_coordinate_difference'] for r in records)],
        'covariance_conditions': 'For uniform scale s>0: a -> a/s^(2b), alpha -> s^2 alpha, epsilon -> s^2 epsilon, per-axis clip -> clip/s; same reference order, sampled identities and transformed initial state. Single-pair real arithmetic only; production hardcodes epsilon/clip and derives RNG from coordinates. No trajectory/FP32 equality claim.',
        'verified_bindings': len(audit.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {f: sha(out/f) for f in ['training-scale-unit-checks.csv', 'operator-checks.json']},
        'new_fits': 0, 'new_query_placements': 0, 'new_quality_scores': 0, 'fresh_queries_opened': False,
        'scope': 'Post-result code/literature applicability audit, not new evidence for a recipe or model classifier. Synthetic grids at training scales do not estimate actual gradient frequencies or explain how much of the observed recall loss is due to each mechanism.'})
    assert sum(p.stat().st_blocks*512 for p in out.rglob('*') if p.is_file()) < 10*2**20


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
