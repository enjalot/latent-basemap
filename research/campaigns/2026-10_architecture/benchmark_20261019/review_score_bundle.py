"""Manager review of persisted arithmetic and independent scalar witnesses.

The numerical reconstruction comes from the manager's independent reviewer.
Witness code is resolved by content hash, including retained execution sources,
so later guard improvements do not invalidate an earlier correct calculation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .publish_first_test_gate import binding, read, write
from .review_score import audit, sha


def review(spec_path):
    spec = read(spec_path)
    root = Path(spec['campaign_root'])
    output = Path(spec['output'])
    if output.exists():
        raise FileExistsError(output)
    checked = []
    for item in spec['panels']:
        summary_path = Path(item['summary']['path'])
        witness_path = Path(item['witness']['path'])
        assert binding(summary_path) == item['summary']
        assert binding(witness_path) == item['witness']
        summary, witness = read(summary_path), read(witness_path)
        assert witness['status'] == 'passed'
        assert witness['comparison_identity'] == summary['comparison_identity']
        assert witness['query_identity'] == summary['query_artifact_identity']
        assert witness['reference_identity'] == summary['reference_artifact_identity']
        implementation = witness['implementation']
        source = Path(implementation['path'])
        if not source.is_file() or sha(source) != implementation['sha256']:
            source = root / 'code/objects' / implementation['sha256']
        assert source.is_file() and sha(source) == implementation['sha256']
        assert implementation['sha256'] in spec['reviewed_witness_implementation_sha256']
        for name, value in witness['inputs'].items():
            assert binding(value['path']) == value, name
        assert witness['inputs']['score_summary'] == item['summary']
        for name in ('query_ids', 'query_map', 'reference_ids', 'reference_map'):
            value = witness['inputs'][name]
            assert summary['identity']['input_sha256'][value['path']] == value['sha256'], name
        for name, filename in [('truth_offsets','offsets.i64.npy'),('truth_ids','ids.i64.npy')]:
            expected = Path(summary['truth_dir']) / filename
            assert binding(expected) == witness['inputs'][name]
            assert summary['identity']['truth_artifact_sha256'][str(expected)] == sha(expected)
        for name, array in [('saved_rank_strict','rank_strictly_closer'),('saved_rank_ties','rank_tie_count')]:
            assert binding(summary_path.parent / summary['arrays'][array]) == witness['inputs'][name]
        arrays = {k: np.load(summary_path.parent / v, mmap_mode='r', allow_pickle=False)
                  for k, v in summary['arrays'].items()}
        offsets = arrays['truth_offsets']
        assert offsets.shape == (4097,) and offsets[0] == 0
        assert (np.diff(offsets) >= 15).all()
        assert offsets[-1] == len(arrays['truth_weights']) == len(arrays['rank_strictly_closer']) == len(arrays['rank_tie_count'])
        qids = np.load(witness['inputs']['query_ids']['path'], allow_pickle=False)
        tids = np.load(witness['inputs']['truth_ids']['path'], allow_pickle=False)
        assert len(qids) == 4096 and offsets[-1] == len(tids)
        assert [w['query_index'] for w in witness['witnesses']] == [0,1365,2730,4095]
        for w in witness['witnesses']:
            q = w['query_index']; start, stop = map(int, offsets[q:q+2])
            assert w['query_id'] == int(qids[q]) and w['all_rank_intervals_exact']
            assert w['truth_members'] == len(w['members']) == stop-start
            for pos, member in zip(range(start,stop),w['members']):
                assert member['truth_id'] == int(tids[pos])
                assert member['expected_strict'] == member['saved_strict'] == int(arrays['rank_strictly_closer'][pos])
                assert member['expected_ties'] == member['saved_ties'] == int(arrays['rank_tie_count'][pos])
        if item.get('existing_arithmetic'):
            ap = Path(item['existing_arithmetic']['path'])
            assert binding(ap) == item['existing_arithmetic']
            arithmetic = read(ap)
            assert arithmetic['status'] == 'passed' and arithmetic['summary_sha256'] == sha(summary_path)
        else:
            ap = Path(item['arithmetic_output'])
            if ap.exists():
                raise FileExistsError(ap)
            arithmetic = audit(summary_path,ap)
        assert arithmetic['max_recall_discrepancy'] <= 1e-12
        checked.append({'summary':binding(summary_path),'arithmetic':binding(ap),
                        'witness':binding(witness_path),'witness_source':binding(source),
                        'score_array_files':{name:binding(summary_path.parent / filename)
                                             for name,filename in summary['arrays'].items()}})
    result = {'status':'passed','failures':[], 'schema':'benchmark-manager-score-bundle-v2',
              'panels':checked,'spec':binding(spec_path),'reviewer':binding(__file__),
              'scope':'All-query arithmetic and four exhaustive scalar witnesses per panel; exact input, output-array, query-order, and implementation bindings verified.'}
    write(output,result)
    return {'status':'passed','panels':len(checked),'output':binding(output)}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',type=Path,required=True)
    a=p.parse_args(); print(json.dumps(review(a.spec)))
