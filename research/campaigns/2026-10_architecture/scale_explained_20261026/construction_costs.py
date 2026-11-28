"""Audit construction ancestry and unique historical costs without double sums."""
from .common import *
from .jobs import enqueue,spec
from . import request_costs
import numpy as np
import sys
import time

REG=ROOT/'registrations/construction-cost-inventory-v1.json'
REPORT=ROOT/'reports/construction-cost-inventory-v1.json'
EDGE_KEYS=['parent','parent_fit','native_reference_fit','baseline_2d_fit','corrected_parent',
    'coarse_training','partition','original_partition','original_teacher','original_3d_teacher',
    'original_2d_reference_partition','original_3d_reference_partition','source_graph','local_graph',
    'graph','gather_receipt','training_gather','training_source_graph','graph_receipt','source_index',
    'parent_source_index','preparation','microchart_preparation','source_features','fit','initial_coordinates',
    'chunk_receipts','input','original_heat_fit','owners']
TIMERS=['elapsed_seconds','fit_seconds','worker_seconds','cpu_seconds','CPU_seconds','total_worker_cpu_seconds',
    'field_cpu_seconds','flow_cpu_seconds','flow_wall_seconds','source_readout_cpu_seconds','search_seconds',
    'preparation_seconds','timing_seconds']


def bindings(value):
    if isinstance(value,dict):
        if set(value)=={'path','sha256'}:
            yield value
        else:
            for v in value.values():yield from bindings(v)
    elif isinstance(value,list):
        for v in value:yield from bindings(v)


def register():
    c=read(request_costs.REG)['context'];native=read(checked(c['native_fit']));p=read(checked(native['partition']))
    teacher=read(checked(c['inputs']['training_teacher']));density=read(checked(c['fit']))
    common=dict(training_vectors_gather=c['inputs']['training_gather'],training_source_graph=c['inputs']['training_graph']['receipt'],
        coarse_neural_model=read(checked(teacher['partition']))['parent'],training_partition=teacher['partition'],
        coarse_training_projection=teacher['coarse_training'],training_local_graph=teacher['local_graph'],
        fitted_training_atlas=c['inputs']['training_teacher'],reference_partition=native['partition'],
        native_reference_fit=c['native_fit'],reference_graph=density['source_graph'],
        reference_source_anchor_index=c['inputs']['reference_anchor_receipt'])
    native_roots=dict(common,native_coarse_routing_index=c['native_coarse_index'],native_fine_routing_index=c['native_index'],
        native_tile_files=bind(request_costs.BASE/'native/tiles.json'))
    density_roots=dict(common,density_reference_fit=c['fit'],density_flow_fit=bind(PRIOR/'data/linear-density-flow-scaling/support4m-ref4m/fits.json'),
        density_index=bind(ROOT/'routing/composition/support4m-ref4m/index.json'),density_tile_files=bind(request_costs.BASE/'density/tiles.json'))
    immutable(REG,dict(status='registered',source=bind(__file__),request_study=bind(request_costs.REG),
        maps=dict(native=native_roots,density=density_roots),edge_keys=EDGE_KEYS,timer_fields=TIMERS,
        job_roots=[str(p/'jobs') for p in [ROOT,PRIOR,RANK,BENCH]],
        semantics='Traverse only explicit construction-parent fields in bound JSON receipts. Match artifact paths to retained scheduler expected_outputs and count each unique scheduler receipt once per pipeline. Keep failed attempts separately. Never add nested producer timers to scheduler totals.',
        boundary='Starting from existing source embeddings and role identities. Embedding generation and broad method-selection experiments are outside reconstruction scope. Reference anchor acquisition retains its actual8M workload even though this pipeline consumes its4M prefix; no half-cost estimate is substituted.',
        density_timing='Preserve full four-arm,three-repeat research worker costs. Separately report sum of per-owner median selected linear_radius flow CPU/wall times and source-field CPU time. These scoped flow sums exclude input reading, source radius construction, assembly and fitting; they are not the end-to-end production cost.',
        completeness='A completed inventory is not a claim that every ancestor has a retained producer cost. Missing scheduler matches and absent timers remain explicit. JSON ancestry is hash-verified; raw array payloads are not reopened solely to account metadata costs.',registered_utc=now()))
    enqueue(spec('construction-cost-inventory-v1',MODULE+'.construction_costs',['run'],threads=1,memory=4,
        seconds=600,disk=.05,outputs=[REPORT]),dependencies=[{**bind(REG),'status':'registered'}])


def run():
    start=time.monotonic();reg=read(REG);assert reg['source']==bind(__file__)
    checked(reg['request_study']);assert reg['edge_keys']==EDGE_KEYS and reg['timer_fields']==TIMERS
    producers={};job_records={}
    for root in reg['job_roots']:
        for path in sorted(Path(root).glob('*/receipt.json')):
            d=read(path)
            if not d.get('expected_outputs'):continue
            key=str(path);job_records[key]=d
            for out in d['expected_outputs']:producers.setdefault(str(Path(out)),[]).append(key)
    nodes={};edges=[]
    def visit(binding):
        key=binding['path']
        if not key.endswith('.json'):return None
        if key in nodes:
            assert nodes[key]['artifact']==binding;return key
        path=checked(binding);d=read(path)
        nodes[key]=dict(artifact=binding,status=d.get('status'),
            producer_timers={k:d[k] for k in TIMERS if k in d},
            timer_scope={k:v for k,v in d.items() if isinstance(v,str) and ('scope' in k or k in ['timing_note','timing_semantics','elapsed_scope'])},
            scheduler_matches=producers.get(key,[]),children=[])
        for field in EDGE_KEYS:
            for b in bindings(d.get(field)):
                child=visit(b)
                if child is not None:
                    nodes[key]['children'].append(child);edges.append(dict(parent=key,field=field,dependency=child))
        return key
    for roots in reg['maps'].values():
        for b in roots.values():visit(b)
    def reachable(keys):
        found=set();pending=list(keys)
        while pending:
            k=pending.pop()
            if k in found:continue
            found.add(k);pending.extend(nodes[k]['children'])
        return found
    pipelines={};used_jobs=set()
    for name,roots in reg['maps'].items():
        selected=reachable([b['path'] for b in roots.values()])
        jobs=sorted({j for k in selected for j in nodes[k]['scheduler_matches']});used_jobs.update(jobs)
        totals={}
        for state in ['complete','failed']:
            current=[job_records[j] for j in jobs if job_records[j]['status']==state]
            totals[state]=dict(jobs=len(current),summed_scheduler_wall_seconds=sum(d.get('wall_seconds',0) for d in current),
                measured_CPU_seconds=sum(d.get('cpu_seconds',0) for d in current),
                charged_CPU_seconds=sum(d.get('charged_cpu_seconds',d.get('cpu_seconds',0)) for d in current),
                GPU_stage_seconds=sum(d.get('gpu_stage_seconds',0) for d in current))
        no_job=[k for k in selected if not nodes[k]['scheduler_matches']]
        untimed=[k for k in no_job if not nodes[k]['producer_timers']]
        pipelines[name]=dict(root_artifacts=roots,ancestry_nodes=sorted(selected),unique_jobs=jobs,
            scoped_historical_job_totals=totals,artifacts_without_scheduler_match=sorted(no_job),
            artifacts_without_own_scheduler_match_or_timer=sorted(untimed),
            note='Job totals are verified retained work, not elapsed makespan or a minimal rebuild estimate. Metadata/parent nodes can be untimed while child construction jobs are measured. One producer can emit multiple nodes; it is counted once.')
    receipts={}
    for key in sorted(used_jobs):
        d=job_records[key]
        receipts[key]=dict(receipt=bind(key),**{k:d.get(k) for k in ['id','status','started_utc','ended_utc','wall_seconds',
            'cpu_seconds','charged_cpu_seconds','gpu_stage_seconds','peak_sampled_rss_bytes','expected_outputs']})
    density_fit=read(checked(reg['maps']['density']['density_flow_fit']))
    flow=[]
    for b in density_fit['owners']:
        d=read(checked(b));assert d['status']=='complete' and d['timing_repetitions']==3 and d['repeated_flow_outputs_bitwise_equal']
        column=d['timing_arm_order'].index('linear_radius')
        flow.append(dict(owner=d['owner'],population=d['population'],receipt=b,
            selected_flow_CPU_seconds=float(np.median(d['flow_cpu_seconds'][column])),
            selected_flow_wall_seconds=float(np.median(d['flow_wall_seconds'][column])),
            source_field_CPU_seconds=d['field_cpu_seconds']['source'],
            complete_research_worker_CPU_seconds=d['total_worker_cpu_seconds'],
            source_readout_CPU_seconds=d['source_readout_cpu_seconds']))
    assert len(flow)==512 and sum(v['population'] for v in flow)==4000000
    selected_flow={key:sum(v[key] for v in flow) for key in ['selected_flow_CPU_seconds','selected_flow_wall_seconds',
        'source_field_CPU_seconds','complete_research_worker_CPU_seconds','source_readout_CPU_seconds']}
    report=dict(status='complete',registration=bind(REG),pipelines=pipelines,artifact_nodes=nodes,
        ancestry_edges=edges,unique_scheduler_receipts=receipts,selected_density_flow_totals=selected_flow,
        selected_density_flow_owners=flow,all_json_ancestry_hash_verified=True,
        source_embedding_generation_measured=False,complete_minimal_rebuild_cost_established=False,
        limits=reg['completeness'],elapsed_seconds=time.monotonic()-start,completed_utc=now())
    immutable(REPORT,report)
    print(json.dumps(dict(nodes=len(nodes),unique_jobs=len(receipts),selected_density_flow_totals=selected_flow,
        pipeline_totals={k:v['scoped_historical_job_totals'] for k,v in pipelines.items()})),flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
