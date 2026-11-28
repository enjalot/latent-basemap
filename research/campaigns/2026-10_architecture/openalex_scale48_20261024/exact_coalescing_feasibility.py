"""Source-only feasibility of lossless request coalescing before truth scoring."""
from .common import *
from . import reconstruction_routing as parent
from . import exact_coalescing_core as core
from .stage_benchmarks import job
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/round54-exact-coalescing-intent-v1.json'
QUAL=ROOT/'reports/exact-coalescing-core-qualification-v1.json'
MASTER=ROOT/'registrations/round54-exact-coalescing-feasibility-v1.json'
BASE=ROOT/'reports/exact-coalescing-feasibility'
OUT=BASE/'complete.json'


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(q['source']['path'])
    assert q['producer']==bind(__file__) and q['core']==bind(core.__file__) and q['intent']==bind(INTENT)
    assert read(INTENT)['policies']==core.POLICIES
    for item in q['bound_sources']:assert bind(item['path'])==item
    if MASTER.exists():
        r=read(MASTER);assert r['qualification']==bind(QUAL) and r['source']==bind(__file__)


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);validate();start=time.monotonic();cpu=time.process_time();master=read(MASTER)
    records=[]
    for item in master['cases']:
        support,count=item['support'],item['count'];c,reg=parent.validated_case(support,count)
        assert bind(c['routes'])==item['parent_routes'] and bind(c['source_index'])==item['source_index']
        route=read(c['routes']);assert route['evaluation_truth_opened'] is False
        _,fine=parent.load_index(c,reg);tree=fine['tree'];stored=route['arms']['distance_kernel'];nq=route['query_count']
        assert nq==4096 and count==route['reference_count']
        offsets=parent.inputs.array(stored['window_node_offsets']);ids=parent.inputs.array(stored['window_node_ids'])
        original_payload=parent.inputs.array(stored['loaded_references']);original_requests=parent.inputs.array(stored['request_count'])
        bulk_payload=parent.inputs.array(route['arms']['bulk12_replay']['loaded_references'])
        bulk_requests=parent.inputs.array(route['arms']['bulk12_replay']['request_count'])
        original_leaves=parent.inputs.array(stored['loaded_leaves'])
        values={p['arm']:{k:np.empty(nq,np.int64) for k in ['request_count','loaded_references','payload_ceiling','unused_ceiling']} for p in core.POLICIES}
        covers={a:[] for a in values};work={k:np.empty(nq,np.int64) for k in ['ancestor_nodes_visited','frontier_states','child_state_combinations']}
        elapsed=np.empty(nq);process=np.empty(nq);witnesses={};case_start=time.monotonic()
        for row in range(nq):
            cover=ids[offsets[row]:offsets[row+1]];t=time.monotonic();cp=time.process_time()
            result,points,detail=core.coalesce(tree,cover,int(bulk_payload[row]));elapsed[row]=time.monotonic()-t;process[row]=time.process_time()-cp
            assert detail['original_payload']==original_payload[row] and detail['original_requests']==original_requests[row]
            np.testing.assert_array_equal(parent.core.bulk.covered_leaves(tree,cover),np.flatnonzero(original_leaves[row]))
            for arm,(nodes,scalars) in result.items():
                selected=parent.core.bulk.covered_leaves(tree,nodes)
                assert original_leaves[row,selected].sum()==original_leaves[row].sum()
                assert int(fine['populations'][selected].sum())==scalars['loaded_references']<=bulk_payload[row]
                assert len(nodes)==scalars['request_count']<=original_requests[row]<=8
                for k,v in scalars.items():values[arm][k][row]=v
                covers[arm].append(nodes)
            for k in work:work[k][row]=detail[k]
            if row in [0,2048,4095]:witnesses[row]=(result,points,detail)
        for row in [4095,2048,0]:
            cover=ids[offsets[row]:offsets[row+1]]
            result,points,detail=core.coalesce(tree,cover[::-1],int(bulk_payload[row]))
            assert points==witnesses[row][1] and detail==witnesses[row][2]
            for arm,(nodes,scalars) in result.items():
                np.testing.assert_array_equal(nodes,witnesses[row][0][arm][0]);assert scalars==witnesses[row][0][arm][1]
        arrays={};summary=[]
        for arm,v in values.items():
            v.update(window_node_offsets=np.r_[0,np.cumsum([len(x) for x in covers[arm]])].astype(np.int64),window_node_ids=np.concatenate(covers[arm]))
            arrays[arm]=parent.save_arrays(BASE/c['key']/arm,v)
            summary.append(dict(arm=arm,mean_requests=float(v['request_count'].mean()),mean_request_ratio_to_bulk12=float(v['request_count'].mean()/bulk_requests.mean()),
                mean_payload_ratio_to_bulk12=float(v['loaded_references'].mean()/bulk_payload.mean()),
                request_reduction_fraction=float((original_requests-v['request_count']).sum()/original_requests.sum()),
                changed_query_count=int((v['request_count']<original_requests).sum()),
                mean_request_guard_passed=bool(v['request_count'].mean()<=2*bulk_requests.mean())))
        work_arrays=parent.save_arrays(BASE/c['key']/'work',dict(**work,wall_seconds=elapsed,cpu_seconds=process))
        records.append(dict(key=c['key'],support=support,reference_count=count,parent_routes=item['parent_routes'],source_index=item['source_index'],
            arrays=arrays,work_arrays=work_arrays,summary=summary,original_mean_request_ratio_to_bulk12=float(original_requests.mean()/bulk_requests.mean()),
            query_count=nq,elapsed_seconds=time.monotonic()-case_start,selection_wall_seconds=float(elapsed.sum()),selection_cpu_seconds=float(process.sum()),
            reverse_cover_independent_witnesses=[0,2048,4095],all_selected_points_preserved=True,all_per_query_bulk12_payload_ceilings_passed=True))
        print('R54 source-only frontier',c['key'],summary,flush=True)
    eligible=any(v['mean_request_guard_passed'] for r in records if r['reference_count']==4000000 for v in r['summary'] if v['arm']=='coalesce_slack100')
    immutable(OUT,dict(status='complete',registration=bind(MASTER),qualification=bind(QUAL),intent=bind(INTENT),records=records,
        retrieval_scoring_permitted_by_source_feasibility=eligible,evaluation_truth_opened=False,protected_roles_opened=False,
        scope='Exact minimum request count among ancestor covers retaining every distance-kernel selected point under each-query original bulk12 point cap. No claim about selecting different original point sets or other hierarchies.',
        elapsed_seconds=time.monotonic()-start,total_cpu_seconds=time.process_time()-cpu,source=bind(__file__),completed_utc=now()))


def admit():
    validate();q=read(QUAL)
    immutable(MASTER,dict(status='registered',qualification=bind(QUAL),intent=bind(INTENT),source=bind(__file__),core=bind(core.__file__),cases=q['cases'],registered_utc=now()))
    job('r54-source-coalescing-feasibility',[PYTHON,'-m',MODULE+'.exact_coalescing_feasibility','run'],
        seconds=600,threads=4,memory=8,disk=.03,outputs=[OUT],dependencies=[MASTER,QUAL,INTENT,*[Path(c['parent_routes']['path']) for c in q['cases']]],priority=38)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
