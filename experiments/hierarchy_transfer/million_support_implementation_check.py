"""Check the actual optimizer environment and all1M role exclusions before fits."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, now, read, write, sha
from million_support_pipeline_math import contains, fixture, exclusion_check


def run():
    tick = time.monotonic()
    # Imports deliberately use the same interpreter as future maps/evaluation.
    import million_support_maps
    import million_support_evaluation
    import million_support_report
    from report_policy_comparisons import specification
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'million-support-intent-v1.json')
    write(out/'intent.json', intent)
    rows = []
    for name in intent['panels']:
        rows.append({'name': name, 'exclusions': exclusion_check(name)})
    checks = []
    for values, keys in [(np.array([3, 0, 7, 3]), np.array([7, 3, 3])),
                         (np.array([3, 0, 7, 3]), np.array([], dtype=int)),
                         (np.array([b'aa', b'bb', b'cc'], dtype='V2'), np.array([b'cc', b'aa'], dtype='V2'))]:
        actual = contains(values, keys)
        expected = np.array([any(v == k for k in keys) for v in values])
        np.testing.assert_array_equal(actual, expected)
        checks.append({'dtype': str(values.dtype), 'values': len(values), 'keys': len(keys)})
    assert len(specification('million', intent)) == 18
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'actual_optimizer_environment_imports_passed': True, 'role_checks': rows,
        'membership_scalar_checks': checks, 'contrasts': fixture(),
        'science_intent_sha256': sha(H/'million-support-intent-v1.json'),
        'no_new_map_fit_or_quality_opened': True})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
