"""Close score/witness execution provenance after independent numerical review."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write


def review(root, request):
    repo=Path(__file__).resolve().parents[2]
    checks=[]; checked={}
    def verify(path,digest=None):
        p=str(Path(path).resolve())
        if p not in checked:checked[p]=sha(p)
        if digest is not None:assert checked[p]==digest,p
        return {'path':p,'sha256':checked[p]}
    inventories=[]
    for packet in request['packets']:
        inv=Path(packet['inventory']);inventory=read(inv);inventories.append(verify(inv))
        assert inventory['status']=='complete'
        publication=None
        if 'score_publication' in packet:
            publication=read(packet['score_publication'])
            assert publication['status']=='published'
            verify(publication['gate']['path'],publication['gate']['sha256'])
            verify(publication['input_review']['path'],publication['input_review']['sha256'])
            input_review=read(publication['input_review']['path'])
            assert input_review['status']=='passed' and not input_review['failures']
            for path,digest in input_review['checked_files'].items():verify(path,digest)
        for e in inventory['entries']:
            summary_path=Path(e['score']['summary_path']);summary=read(summary_path)
            sb=verify(summary_path,e['score']['summary_sha256'])
            method=summary['comparison_identity']['method']
            reviews={}; reviewed_panels={}
            for kind in ('coordinate','arithmetic'):
                if kind=='coordinate' and publication is not None:
                    reviews[kind]=publication['input_review']
                    continue
                rp=Path(packet['reviews'][method][kind]);rr=read(rp)
                assert rr['status']=='passed' and not rr.get('failures'),rp
                matches=[x for x in rr['panels'] if x['summary']==sb]
                assert len(matches)==1,(kind,sb)
                reviewed_panels[kind]=matches[0]
                reviews[kind]=verify(rp)
            output_arrays={name:verify(summary_path.parent/file) for name,file in summary['arrays'].items()}
            assert output_arrays==reviewed_panels['arithmetic']['score_array_files']
            witness=read(e['witness']['output_path'])
            assert witness['status']=='passed'
            verify(e['witness']['output_path'],e['witness']['output_sha256'])
            assert witness['comparison_identity']==summary['comparison_identity']
            for item in witness['inputs'].values():verify(item['path'],item['sha256'])
            assert witness['inputs']['score_summary']==sb
            truth_dir=Path(summary['truth_dir']);truth=read(truth_dir/'truth.json')
            for name,digest in truth['files_sha256'].items():verify(truth_dir/name,digest)
            executions=[]
            for kind in ('score','witness'):
                x=e[kind];jp=Path(x['receipt_path']);j=read(jp);sp=Path(x['spec_path']);s=read(sp)
                verify(jp,x['receipt_sha256']);verify(sp,x['spec_sha256'])
                assert s==read(jp.parent/'spec.json') and s['id']==j['id']==x['id']
                assert j['status']=='complete' and j['returncode']==0
                assert j['spec_sha256']==hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()
                assert s['threads']==1 and s['memory_gib']<=2 and not s['gpu']
                if kind=='score' and publication is not None:
                    assert binding(sp) in publication['jobs']
                    gate=read(publication['gate']['path'])
                    gate_meta=summary['test_gate']
                    assert gate_meta['path']==publication['gate']['path'] and gate_meta['sha256']==publication['gate']['sha256']
                    grant=next(g for g in gate['grants'] if g['id']==gate_meta['grant_id'])
                    assert grant['purpose']=='score' and grant['context']['method']==method
                    assert grant['context']['reference_panel']==summary['comparison_identity']['reference_panel']
                    for item in grant['artifacts'].values():verify(item['path'],item['sha256'])
                target=summary_path if kind=='score' else Path(x['output_path'])
                assert str(target) in j['expected_outputs']
                dependencies=(('metrics','map_rank_tree','map_rank_gpu','source_views','source_store','test_gate','truth','truth_gpu','schema')
                              if kind=='score' else ('exact_map_rank_witness','truth','schema'))
                before,after=[read(j[k]['path'])['files']for k in ('source_snapshot_before','source_snapshot_after')]
                codes={}
                for name in dependencies:
                    cp=repo/'experiments/benchmark_20261019'/(name+'.py');rel=str(cp.relative_to(repo));digest=sha(cp)
                    assert before[rel]==after[rel]==digest,rel
                    verify(root/'code/objects'/digest,digest);codes[str(cp)]=digest
                if kind=='score' and publication is not None:
                    for item in grant['code']:
                        cp=Path(item['path']);rel=str(cp.relative_to(repo));digest=item['sha256']
                        assert before[rel]==after[rel]==sha(cp)==digest
                        verify(root/'code/objects'/digest,digest)
                executions.append({'kind':kind,'receipt':verify(jp),'spec':verify(sp),
                                   'unchanged_executed_dependencies':codes,'unrelated_changes':j['source_files_changed_during_job']})
            checks.append({'summary':sb,'witness':verify(e['witness']['output_path']),
                           'coordinate_review':reviews['coordinate'],'arithmetic_review':reviews['arithmetic'],
                           'output_arrays':output_arrays,'executions':executions})
    return {'schema':'manager-score-execution-closure-v2','status':'passed','failures':[],
            'reviewed_utc':datetime.now(timezone.utc).isoformat(),'reviewer':binding(__file__),
            'inventories':inventories,'panels':checks,'checked_files':checked,
            'scope':'Exact executed specs/source snapshots/retained code; current inputs and outputs. Numerical conclusions depend on the linked independent coordinate and arithmetic reviews.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','request','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();assert not a.output.exists();result=review(a.root,read(a.request));write(a.output,result)
    print(json.dumps({'status':result['status'],'panels':len(result['panels']),'output':binding(a.output)}))
