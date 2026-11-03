"""Test same-support placement interpolation and a native-margin seam rule."""
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, C, read, sha, checked
import openalex_blend_scores as study

SHARED = H/'openalex-4m-full-scores-v1/maps/hard/conditional/coordinates.f32.npy'
_shared = None


def extra_controls():
    return {'shared_support_conditional': (SHARED, H/'openalex-4m-full-scores-v1/scores/conditional')}


def proposal(case, value, incumbent, local, base):
    global _shared
    if case.startswith('shared'):
        if _shared is None:
            checked(SHARED, read(H/'openalex-4m-full-scores-v1/scores/conditional/original250k/score.json')['binding']['coordinate_sha256'])
            _shared = np.load(SHARED)
        parent = _shared; weight = value
        record = {'parent': 'same4Mhard_support_conditional', 'parent_coordinate_sha256': sha(SHARED),
                  'local_weight': value, 'native_geometry_dependent_weight': False}
    elif case == 'selected085':
        parent = incumbent; weight = value
        record = {'parent': 'selected_incumbent', 'local_weight': value, 'native_geometry_dependent_weight': False}
    else:
        assert case == 'seam075'; parent = incumbent
        centers = np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy'); weight = np.empty((len(base), 1), np.float64)
        for begin in range(0, len(base), 4096):
            study.check(); end = min(begin+4096, len(base))
            dist = np.linalg.norm(base[begin:end].astype(np.float64)[:, None]-centers, axis=2)
            two = np.sort(np.partition(dist, 1, axis=1)[:, :2], axis=1)
            ratio = np.divide(two[:, 0], two[:, 1], out=np.ones(len(two)), where=two[:, 1] > 0)
            t = np.clip((ratio-.7)/.2, 0, 1); smooth = t*t*(3-2*t)
            weight[begin:end, 0] = .75+.25*smooth
        assert weight.min() >= .75 and weight.max() <= 1
        np.save(study.OUT/'native-margin-local-weight.f64.npy', weight)
        record = {'parent': 'selected_incumbent', 'local_weight_rule': '.75+.25*smoothstep((nearest_native_center/second_nearest-.7)/.2)',
                  'native_geometry_dependent_weight': True, 'native_margin_weight_sha256': sha(study.OUT/'native-margin-local-weight.f64.npy'),
                  'reference_weight_mean': float(weight[:-5000].mean()), 'development_weight_mean': float(weight[-5000:].mean())}
    assert parent.shape == local.shape
    for endpoint, expected in [(0., parent), (1., local)]:
        np.testing.assert_array_equal(((1-endpoint)*parent.astype(np.float64)+endpoint*local.astype(np.float64)).astype(np.float32), expected)
    result = ((1-weight)*parent.astype(np.float64)+weight*local.astype(np.float64)).astype(np.float32)
    record.update(per_row_true_neighbor_or_quality_dependent_weight=False, same_rule_for_references_and_queries=True)
    return result, record


study.OUT = H/'openalex-placement-mix-v1'
study.PLAN = H/'openalex-placement-mix-intent-v1.json'
study.CASES = {'selected085': .85, 'shared050': .5, 'shared075': .75, 'seam075': None}
study.proposal = proposal
study.extra_controls = extra_controls
study.SCOPE = 'Adaptive development followup, four prespecified maps:85%local/15%incumbent;50%and75%local mixed with conditional insertion into SAME coherent4Mhard support;75-to100%local smooth rule based only on native center margin.72 primary contrasts vs incumbent/local endpoint. No confirmation or promotion; all original thresholds unchanged.'


if __name__ == '__main__':
    with threadpool_limits(limits=4): study.run()
