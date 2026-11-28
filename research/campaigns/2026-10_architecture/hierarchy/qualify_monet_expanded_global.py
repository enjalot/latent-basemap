"""Prospective qualification for expanded-query joins and contrast bookkeeping."""
import itertools
import numpy as np
from hierarchy_common import H, now, read, write, sha
import monet_expanded_global_scores as study
from audit_monet_expanded_global import gather


def run():
    out = H/'monet-expanded-global-fixtures-v1'; out.mkdir()
    rows = np.load(study.TRUTH/'query-fullpos.u32.npy'); expected = np.load(study.TRUTH/'query-vectors.f32.npy')
    np.testing.assert_array_equal(gather(rows), expected)
    design = read(H/'monet-expanded-global-prespec-v1.json')['family']['specifications']
    result = []
    offsets = {'oldwhole100': .25, 'whole200k': .19, 'full_unit': .15, 'block_full_unit': .17, 'graph_block': .16, 'graph_two_sweeps': .21, 'whole_two_sweeps': .18}
    effects = np.array([.03, .05, .03, .02, .02, .02])
    for sign, tag in [(1, 'positive'), (-1, 'negative')]:
        study.OUT = out/tag; study.OUT.mkdir()
        values = {d: {w: {m: {c: np.tile(np.array([.3, .5, .7])+sign*offsets[c]*(1+w/1000), (128, 1)) for c in study.CASES} for m in study.MODES} for w in study.WINDOWS} for d in [2, 3]}
        summary = study.analyze(values, design)
        independent = np.tile(sign*effects.mean()*0, 72)  # allocate independently of returned shapes
        for i, item in enumerate(summary['comparisons']):
            expected_delta = sign*effects[i % 6]*np.mean([1+w/1000 for w in study.WINDOWS])
            np.testing.assert_allclose(item['difference'], expected_delta, atol=3e-14, rtol=0)
            independent[i*3:i*3+3] = expected_delta
            if item['effect'] == 'schedule_by_block_interaction': assert 'diagnostic_screen_passed' not in item
            else: assert item['diagnostic_screen_passed'] == (sign == 1)
        rows = np.load(study.OUT/'regional-differences.f64.npy'); saved = np.load(study.OUT/'bootstrap-exact-regional.f64.npy')
        for i, draw in enumerate(itertools.product(range(4), repeat=4)):
            np.testing.assert_allclose(sum(rows[j] for j in draw)/4, saved[i], atol=1e-15, rtol=0)
        ci = np.quantile(saved, [.025/72, 1-.025/72], axis=0).T
        for i, item in enumerate(summary['comparisons']): np.testing.assert_array_equal(ci[i*3:i*3+3], item['family95_intervals'])
        write(study.OUT/'summary.json', summary)
        result.append({'case': tag, 'all72_expected_contrasts_and256_draws': True, 'passing_screens': sum(x.get('diagnostic_screen_passed', False) for x in summary['comparisons'])})
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'independent_feature_gather_matches_all1024': True, 'cases': result,
          'prespec_sha256': sha(H/'monet-expanded-global-prespec-v1.json'), 'real_map_quality_inspected': False})


if __name__ == '__main__': run()
