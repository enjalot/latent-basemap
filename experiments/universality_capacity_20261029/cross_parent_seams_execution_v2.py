"""H30 family-label repair; reuse every frozen coordinate and comparison."""
from .common import *
from . import cross_parent_seams as science
import numpy as np
import sys
import time

REG = ROOT/'registrations/hierarchy-cross-parent-seams-family-v2.json'
QUAL = ROOT/'reports/hierarchy-cross-parent-seams-family-qualification-v2.json'
ENROLLED = ROOT/'audits/hierarchy-cross-parent-seams-family-enrollment-v2.json'
EXPERIMENT = 'UC-B2-H30-cross-parent-seams-family-v2'


def directory(ds):
    return ROOT/'hierarchy'/ds/'cross-parent-seams-family-v2'


def registry():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    checked(r['scientific_registration'])
    return r


def canonical_families(a, roles):
    selected = a['selected_positions']
    assert np.array_equal(selected, roles['selected_positions'])
    assert np.array_equal(a['query_ids'], roles['query_ids'][selected])
    assert np.array_equal(a['families'], roles['query_families'])
    assert a['families'].shape == (5120,) and len(selected)==len(a['query_ids'])==1024
    result = a['families'][selected]
    assert len(np.unique(result))==1024 and len(np.unique(a['families'][:1024]))==1024
    return result


def qualify():
    start = time.monotonic()
    r = registry()
    checks = []
    for ds, inp in r['inputs'].items():
        old = r['reuse_inputs'][ds]
        a = dict(np.load(checked(read(checked(old['projection']))['arrays'])))
        with np.load(checked(inp['roles'])) as roles:
            families = canonical_families(a, roles)
        assert not np.array_equal(families, a['families'][:len(families)])
        checks.append(dict(dataset=ds, selected_query_ids_exact=True, saved_full_family_roster_exact=True,
            selected_family_ids_exact=True, query_count=1024, original_and_corrected_unique_families=1024,
            correction='Select the family labels at the saved selected_positions, matching the already selected query IDs and coordinates.'))
    immutable(QUAL, dict(status='passed', registration=bind(REG), checks=checks,
        scope='Metadata qualification only; no projection or new query outcome. Distinct resampling units remain1024; correct labels change the deterministic bootstrap ordering.',
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))


def analyze(ds):
    from . import cross_parent_seams_evaluate_v2 as evaluation
    registry()
    out = directory(ds)
    out.mkdir(parents=True, exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status']!='passed':
        immutable(out/'seams.json', dict(status='complete', scientific_status='unresolved',
            registration=bind(REG), reason='Family metadata qualification did not pass', completed_utc=now()))
        return
    evaluation.analyze(ds)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
