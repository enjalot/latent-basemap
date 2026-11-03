"""Actual evaluation-environment checks before the context study scores maps."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, now, read, sha, write
from family_context_math import bound, fixture, component_fixture, bytes_guard


def run():
    import family_context_evaluation
    import family_context_report
    from report_policy_comparisons import specification
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'family-context-intent-v1.json')
    records = []
    for name in intent['panels']:
        root = H/'family-context-roles-v1'/name
        r = read(root/'complete.json')
        count = bound(root, 'retained-companion-count.i32.npy')
        assert count.sum() == r['added_rows_each'] and np.all(count <= 16)
        arrays = {}
        for pop in ['family', 'random']:
            rr = read(root/pop/'complete.json')
            assert sha(root/pop/'complete.json') == r['arms'][pop]
            for f, digest in rr['files'].items():
                assert sha(root/pop/f) == digest
            rows, family = bound(root/pop, 'source-rows.u32.npy'), bound(root/pop, 'family.npy')
            assert len(rows) == len(family) == r['added_rows_each'] and len(np.unique(rows)) == len(rows)
            arrays[pop] = rows
        assert not np.intersect1d(arrays['family'], arrays['random']).size
        for p, digest in r['bindings'].items():
            assert sha(p) == digest
        # Validate actual preexisting aliases and cost schema without opening any fresh outcomes.
        for d in [2, 3]:
            key = f'{name}-{d}d'
            for stage, names in [
                ('static-evaluation-v2', ['whole250-projected.f32.npy', 'parent100-projected.f32.npy', 'whole250-recall.f64.npy']),
                ('large-evaluation-v1', ['flat263-long-projected.f32.npy', 'flat263-long-recall.f64.npy']),
                ('zoom-evaluation-v1', ['per-view-raw.f32.npy', 'fine15-recall.f64.npy']),
                ('parent-maps-v2', ['whole250-restart.f32.npy', 'parent100.f32.npy', 'owner.i16.npy']),
                ('large-maps-v1', ['flat263-long.f32.npy']),
                ('local-maps-v2', [f'w{w:02d}-raw.f32.npy' for w in range(16)])]:
                for f in names:
                    assert np.isfinite(bound(H/stage/key, f)).all()
            cost = read(H/'policy-costs-v1'/key/'complete.json')
            for label in ['whole250', 'flat263-long', 'fine15']:
                assert cost['policies'][label]['training_row_epochs'] > 0
                assert cost['policies'][label]['sum_recorded_fit_call_seconds'] > 0
        records.append({'name': name, 'added_rows_each': r['added_rows_each'], 'roles_receipt_sha256': sha(root/'complete.json')})
    assert len(specification('family_context', intent)) == 36
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'actual_evaluation_interpreter_imports_passed': True, 'roles_and_aliases': records,
        'contrast_fixture': fixture(), 'component_scoring_fixture': component_fixture(),
        'artifact_bytes': bytes_guard(), 'no_new_fits_or_quality_opened': True})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
