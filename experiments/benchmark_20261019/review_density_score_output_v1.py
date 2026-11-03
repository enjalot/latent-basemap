"""Independent persisted arithmetic and exhaustive rank checks for density panels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .metrics import array_sha256
from .publish_first_test_gate import binding, read, sha, write
from .review_method_comparison_report_output_v2 import _check_snapshot
from .review_score import audit


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def review(root, admission_path, output):
    assert not output.exists()
    admission = read(admission_path)
    assert admission['status'] == 'admitted' and not admission['failures']
    for key in ('score_spec', 'scheduler_spec'):
        assert binding(admission[key]['path']) == admission[key]
    spec, job = [read(admission[k]['path']) for k in ('score_spec', 'scheduler_spec')]
    assert spec['method_id'] == 'N2' and spec['training_rows'] == 2000000
    assert spec['query_role'] == 'dev_queries'
    n = spec['prefix_count']
    assert n in (1000000,2000000,4000000)
    for rec in spec['bindings'].values():
        assert binding(rec['path']) == rec
    job_path = root/'jobs'/job['id']/'receipt.json'
    receipt = read(job_path)
    assert receipt['status'] == 'complete' and receipt['returncode'] == 0
    assert read(job_path.parent/'spec.json') == job
    assert receipt['spec_sha256'] == hashlib.sha256(json.dumps(job,sort_keys=True).encode()).hexdigest()
    assert receipt['expected_outputs'] == job['expected_outputs'] == spec['expected_outputs']
    summary_path = Path(spec['expected_outputs'][0])
    s = read(summary_path)
    assert s['status'] == 'complete' and s['schema'] == 'benchmark-density-curve-score-v1'
    assert s['budgets'] == [15,250,2000] and s['scaled_fractions'] == [.0001,.001,.01]
    identity = dict(s['identity'])
    identity_hash = identity.pop('score_identity_sha256')
    assert canonical(identity) == identity_hash
    summary_hash = s['score_identity_sha256']
    assert canonical(dict(s,score_identity_sha256=identity_hash)) == summary_hash
    dependencies = dict(admission['qualified_source_sha256'])
    repo = Path(__file__).resolve().parents[2]
    for path,digest in s['identity']['code_sha256'].items():
        assert sha(path) == digest
        dependencies[str(Path(path).relative_to(repo))] = digest
    for key in ('source_snapshot_before','source_snapshot_after'):
        _check_snapshot(receipt[key],dependencies)
    arrays = {}
    for field,artifact_field in [('arrays','array_artifacts'),('rank_arrays','rank_array_artifacts')]:
        assert set(s[field]) == set(s[artifact_field])
        loaded = {}
        for name,filename in s[field].items():
            rec = s[artifact_field][name]
            assert rec['path'] == filename
            p = summary_path.parent/filename
            assert sha(p) == rec['sha256']
            x = np.load(p,mmap_mode='r',allow_pickle=False)
            assert list(x.shape) == rec['shape'] and x.dtype.str == rec['dtype']
            loaded[name] = x
        if field == 'arrays':
            arrays = loaded
        else:
            for name,x in loaded.items():
                np.testing.assert_array_equal(x,arrays[name])
    bound = spec['bindings']
    qmap = np.load(bound['dev_queries.npy']['path'],mmap_mode='r',allow_pickle=False)
    rmap = np.load(bound['projection.npy']['path'],mmap_mode='r',allow_pickle=False)[:n]
    qi = np.load(bound['dev_queries.stable_ids.npy']['path'],allow_pickle=False)
    ri = np.load(bound['proj_4m.stable_ids.npy']['path'],mmap_mode='r',allow_pickle=False)[:n]
    assert qmap.shape == (4096,2) and rmap.shape == (n,2)
    assert qi.shape == (4096,) and ri.shape == (n,)
    assert not np.isin(qi,ri).any() and len(np.unique(ri)) == n
    ci = s['comparison_identity']
    assert (ci['dataset_id'],ci['method'],ci['training_rows'],ci['map_dimensions']) == ('openalex-denseon','N2',2000000,2)
    assert ci['query_role'] == 'dev_queries' and ci['reference_role'] == 'proj_4m'
    assert ci['reference_panel'] == f'proj_4m_prefix_{n}'
    assert ci['reference_count'] == ci['reference_prefix_rows'] == n
    assert ci['query_ids_sha256'] == array_sha256(qi.astype(np.int64))
    assert ci['reference_ids_set_sha256'] == array_sha256(np.sort(ri.astype(np.int64)))
    assert ci['truth_metadata_sha256'] == bound['truth.json']['sha256']
    assert s['coordinate_receipt'] == bound['fit_receipt.json']
    assert s['query_artifact_identity']['coordinate_sha256'] == bound['dev_queries.npy']['sha256']
    assert s['reference_artifact_identity']['coordinate_sha256'] == bound['projection.npy']['sha256']
    td = Path(spec['truth_dir'])
    for name,file in [('truth_offsets','offsets.i64.npy'),('truth_ids','ids.i64.npy'),('truth_weights','weights.f64.npy')]:
        np.testing.assert_array_equal(arrays[name],np.load(td/file,allow_pickle=False))
    np.testing.assert_array_equal(arrays['eligible_reference_count'],np.full(4096,n))
    np.testing.assert_array_equal(arrays['full_reference_count_after_self_exclusion'],np.full(4096,n))
    np.testing.assert_allclose(arrays['requested_budget_over_full_reference_count'],arrays['requested_budget']/n,atol=1e-15,rtol=0)
    np.testing.assert_allclose(arrays['actual_budget_over_eligible_reference_count'],arrays['actual_budget']/n,atol=1e-15,rtol=0)
    positions = arrays['map_top15_reference_positions']
    assert positions.shape == (4096,15) and positions.min() >= 0 and positions.max() < n
    np.testing.assert_array_equal(arrays['map_top15_reference_ids'],ri[positions])
    order = np.argsort(ri,kind='stable')
    sorted_ids = ri[order]
    loc = np.searchsorted(sorted_ids,arrays['truth_ids'])
    assert (loc < n).all()
    np.testing.assert_array_equal(sorted_ids[loc],arrays['truth_ids'])
    truth_positions = order[loc]
    reference = np.asarray(rmap,dtype=np.float64)
    witnesses = []
    for q in (0,1365,2730,4095):
        distances = np.zeros(n,dtype=np.float64)
        for dim in range(2):
            delta = reference[:,dim]-float(qmap[q,dim])
            distances += delta*delta
        lo,hi = map(int,arrays['truth_offsets'][q:q+2])
        for row in range(lo,hi):
            target = distances[truth_positions[row]]
            assert int(np.count_nonzero(distances < target)) == arrays['rank_strictly_closer'][row]
            assert int(np.count_nonzero(distances == target)) == arrays['rank_tie_count'][row]
        top = np.lexsort((ri,distances))[:15]
        np.testing.assert_array_equal(top,positions[q])
        np.testing.assert_array_equal(distances[top],arrays['map_top15_distance_squared'][q])
        witnesses.append({'query_index':q,'query_id':int(qi[q]),'references':n,
                          'truth_members_checked':hi-lo,'top15_exact':True})
    arithmetic_path = output.with_name(output.stem+'-arithmetic.json')
    assert not arithmetic_path.exists()
    arithmetic = audit(summary_path,arithmetic_path)
    assert arithmetic['status'] == 'passed' and arithmetic['max_recall_discrepancy'] <= 1e-12
    labels = np.load(spec['cohort_labels_path'],allow_pickle=False).copy()
    labels[labels == '__missing__'] = '__unknown__'
    cohorts = {c['cohort']:c for c in s['cohorts']}
    assert set(cohorts) == set(labels.tolist())
    for label,row in cohorts.items():
        mask = labels == label
        count = int(mask.sum())
        assert row['queries'] == count
        expected = ('unsupported_unknown' if label.strip().lower() in {'','unknown','__unknown__','none','null','n/a','na'}
                    else 'unsupported_minimum_queries' if count < 30 else 'scored')
        assert row['status'] == expected
        if expected == 'scored':
            np.testing.assert_allclose(row['mean_recall'],arrays['recall'][mask].mean(axis=0),atol=1e-12,rtol=0)
            np.testing.assert_allclose(row['p05_query_recall'],np.quantile(arrays['recall'][mask],.05,axis=0),atol=1e-12,rtol=0)
            np.testing.assert_allclose(row['mean_coverage'],arrays['coverage'][mask].mean(),atol=1e-12,rtol=0)
    write(output,{'schema':'benchmark-density-score-manager-output-review-v1','status':'passed','failures':[],
                  'reviewer':binding(__file__),'admission':binding(admission_path),'job_receipt':binding(job_path),
                  'summary':binding(summary_path),'arithmetic':binding(arithmetic_path),
                  'prefix_rows':n,'queries':4096,'exhaustive_scalar_witnesses':witnesses,
                  'cohort_rows_checked':len(cohorts),'all_saved_array_hashes_and_headers_checked':True,
                  'ordered_prefix_coordinates_and_ids_verified':True,'unchanged_executed_sources':dependencies,
                  'source_vectors_or_test_values_read':False})
    print(binding(output))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','admission','output'):
        p.add_argument('--'+key,type=Path,required=True)
    a = p.parse_args()
    review(a.root,a.admission,a.output)
