"""Qualify dimension/growth density adapters without fitting or new truth."""
import json
from pathlib import Path

import numpy as np

from .bootstrap import ROOT, sha, write
from . import compare_density_models as density
from .common_density import bind, metrics, calculate


def run():
    q, refs, qi, ri, truth, _, _, _ = density.load_inputs(density.base.KEY, 1000000)
    sp = density.base.BASE/'1000000/summary.json'
    rp = sp.parent/'review.json'
    s, review = [json.loads(p.read_text()) for p in (sp, rp)]
    assert review['status'] == 'passed' and review['summary'] == bind(sp)
    arrays = {}
    for name, file in s['arrays'].items():
        assert sha(sp.parent/file) == s['array_sha256'][name]
        arrays[name] = np.load(sp.parent/file, mmap_mode='r', allow_pickle=False)
    end = int(truth['offsets'][8])
    sliced = dict(offsets=truth['offsets'][:9], ids=truth['ids'][:end], weights=truth['weights'][:end],
                  query_ids_sha256=metrics.array_sha256(np.asarray(qi[:8], np.int64)),
                  reference_ids_set_sha256=metrics.array_sha256(np.sort(np.asarray(ri, np.int64))))
    result = calculate(q[:8], refs, qi[:8], ri, sliced, {})
    for name in ('recall', 'coverage', 'actual_budget', 'map_top15_reference_ids', 'map_top15_distance_squared'):
        np.testing.assert_array_equal(result[name], arrays[name][:8])
    for name in ('rank_strictly_closer', 'rank_tie_count'):
        np.testing.assert_array_equal(result[name], arrays[name][:end])
    # Historical native 3D coordinates are only a numerical fixture. The new
    # adapter rejects native keys and will require reviewed common-recipe fits.
    audit_path = ROOT/'reports/common-recipe-audit-v1.json'
    cell = next(c for c in json.loads(audit_path.read_text())['cells']
                if c['dataset'] == 'openalex-denseon' and c['method'] == 'N3' and c['rows'] == 2000000)
    fp = Path(cell['receipt_path']); assert sha(fp) == cell['receipt_sha256']
    old = json.loads(fp.read_text()); assert old['status'] == 'complete' and old['dimension'] == 3
    fixture = {}
    for alias, expected in (('dev_queries', qi[:8]), ('projection', ri)):
        rec = old['inference_roles'][alias]
        ip, cp = Path(rec['ids_path']), Path(rec['coordinates']['path'])
        assert sha(ip) == rec['ids_sha256'] and sha(cp) == rec['coordinates']['sha256']
        ids, z = [np.load(p, mmap_mode='r', allow_pickle=False) for p in (ip, cp)]
        np.testing.assert_array_equal(ids[:len(expected)], expected)
        assert z.shape[1] == 3 and np.isfinite(z[:len(expected)]).all()
        fixture[alias] = z[:len(expected)]
    r3 = calculate(fixture['dev_queries'], fixture['projection'], qi[:8], ri, sliced, {})
    density.scalar_witnesses(fixture['dev_queries'], fixture['projection'], qi[:8], ri, r3, np.arange(8))
    mp = Path(old['role_manifest_path']); assert sha(mp) == old['role_manifest_sha256']
    manifest = json.loads(mp.read_text())
    prefix_proof = []
    for field, digests in (('role_id_arrays', 'role_id_sha256'), ('role_arrays', 'role_array_sha256')):
        paths = [Path(manifest[field][role]) for role in ('proj_4m', 'proj_8m')]
        paths = [p if p.is_absolute() else mp.parent/p for p in paths]
        for p, role in zip(paths, ('proj_4m', 'proj_8m')):
            assert sha(p) == manifest[digests][role]
        small, large = [np.load(p, mmap_mode='r', allow_pickle=False) for p in paths]
        assert small.shape == (4000000,) and large.shape == (8000000,)
        np.testing.assert_array_equal(small, large[:4000000])
        prefix_proof.append(dict(kind=field, files=[bind(p) for p in paths]))
    for key, count in ((density.base.KEY, 524288), ('oa-2000000-N3-native', 1000000)):
        try:
            density.load_inputs(key, count)
        except AssertionError:
            pass
        else:
            raise AssertionError('unsupported population or native model was admitted')
    output = density.QUALIFICATION; assert not output.exists()
    write(output, dict(status='passed', scorer=bind(Path(density.__file__)),
          qualification_code=bind(Path(__file__)), baseline_summary=bind(sp), baseline_review=bind(rp),
          two_dimensional_replay=dict(queries=8, references=1000000, all_six_budgets_bitwise_equal=True,
                                     all_truth_rank_intervals_and_top15_bitwise_equal=True),
          three_dimensional_witness=dict(queries=8, references=1000000, all_dimensions_used=True,
                                         all_truth_rank_intervals_and_top15_exact=True,
                                         historical_numerical_fixture=bind(fp), comparative_quality_claim=False),
          four_million_projection_prefix_proof=prefix_proof,
          native_model_and_unsupported_prefix_rejected=True, sealed_test_opened=False,
          source_vectors_read=False, new_gpu_training=False))
    print(json.dumps(dict(status='passed', output=str(output))))


if __name__ == '__main__':
    run()
