"""UNINSTALLED P2 first finite cost probe: original events and both roots.

No development outcomes or production fits. Missing full-path costs stay null.
The exact wrapper owns the wall alarm, receipts, source closure and retirement.
"""
from __future__ import annotations
import gc
import time
import numpy as np
import torch
from .durable_common import bind
from . import p2_qualification_v1 as primitives
from . import p2_event_qualification_v2 as event_fixture
from . import p2_source_assets_v1 as assets
from . import p2_training_qualification_v4 as transaction_fixture
from .p2_training_v3 import PairedRoot,SLICE_LADDER

COMPONENTS=['native','original-graph','slice-ladder','steady-pilot','cost-summary']
PARAMETERS={'cleanup_seconds':50,'slice_ladder':[512,1024,2048,4096,8192,16384],
    'paired_updates_per_slice':32,'steady_warmup':512,'steady_timed':4096,
    'native_backends':['cpu','cuda:0'],'transaction_backend':'cuda:0',
    'transaction_actual_optimizer_steps':12,'transaction_source_occurrences':393216,
    'source_population':1000000,'events_per_root_update':16384,
    'training_device':'cuda:0','full_device_gib_cap':24,'allocator_headroom_gib':2,
    'available_memory_fraction':.8,'variable_headroom':1.25,
    'minimum_common_endpoint':81920,'target_common_endpoint':163840,
    'fit_slot_seconds':4320,'initial_card_seconds':7200,
    'synthetic_quality_is_not_development':True}


def release():
    gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()


def run(source,scientific,request,request_binding,inputs,workspace,publish,retire,guard,remaining):
    if inputs:raise ValueError('Initial P2 roots use no inherited fitted model')
    started=time.monotonic();device=torch.device('cuda:0')
    free,total=torch.cuda.mem_get_info(device)
    sampled=time.time();full_cap=24*1024**3
    if full_cap>.8*free:
        raise RuntimeError('Full24GiB process reservation exceeds80percent of timestamped available device memory; no native work admitted')
    allocator_cap=full_cap-2*1024**3
    torch.cuda.set_per_process_memory_fraction(allocator_cap/total,device)
    memory={'available_bytes_before_native':free,'total_bytes':total,
        'sampled_unix_seconds':sampled,'full_cap_bytes':full_cap,'allocator_cap_bytes':allocator_cap,
        'full_process_available_fraction_gate_passed':True,
        'reason':'Require full24GiB reservation<=80percent of timestamped free device memory before native work; allocator ceiling22GiB leaves2GiB for context/nonallocator allocations; supervisor enforces full24GiB process bound.'}
    workspace.create('native');native={'status':'running','memory_policy':memory,'completed':{}}
    publish('native',native)
    for backend in PARAMETERS['native_backends']:
        guard();native['completed']['primitives_'+backend]=primitives.qualify(backend);publish('native',native)
    guard();native['completed']['original_event_law']=event_fixture.qualify();publish('native',native)
    guard();native['completed']['source_canonicalization']=assets.qualify_canonicalization();publish('native',native)
    guard();native['completed']['paired_transaction']=transaction_fixture.qualify(device,guard=guard)
    native['status']='complete';publish('native',native);retire('native',native);release()
    path=workspace.create('original-graph');guard();reader,law,producer=assets.prepare(source,scientific['source_identity'],path/'assets')
    graph={'status':'complete','producer':producer,'producer_binding':bind(path/'assets'/'complete.json'),
        'scope':'Original fullA1M law in RAM; no full-role embedding cache or graph replacement. All raw recovery remains exact inherited lineage.'}
    publish('original-graph',graph);retire('original-graph',graph)
    workspace.create('slice-ladder');ladder={'status':'running','rungs':[],
        'required_slices':list(SLICE_LADDER),'common_updates_per_rung':32,'selection_complete':False,
        'all_costs_include':'Actual original graph counter events, ordered duplicate source gathers, snapshots, both roots/backward/Adam/validation, commit/exposure/tape and unique endpoint counting.'}
    publish('slice-ladder',ladder)
    identity={'scientific':request['card_registration'],'scoring':request['scoring_registration'],
        'implementation':request['implementation'],'source_identity':scientific['source_identity'],
        'source_law_bindings':law.bindings,'purpose':'disposable_cost_only_no_production_continuation'}
    for size in SLICE_LADDER:
        guard();release();torch.cuda.reset_peak_memory_stats(device);before=time.monotonic();engine=None
        rung={'slice_size':size,'status':'running','successful_paired_updates':0,'steps':[]}
        ladder['rungs'].append(rung);publish('slice-ladder',ladder)
        try:
            engine=PairedRoot(law,reader,device=device,slice_size=size,identity=identity)
            initial=engine.state_dict()
            # No retained corpus-sized counters/checkpoint cache. The exact
            # exported state is validated here, then immediately freed.
            del initial
            rung['initialization_seconds']=time.monotonic()-before
            for index in range(32):
                guard();metric=engine.step(witness=index in (0,15,31));rung['steps'].append(metric)
                rung['successful_paired_updates']=engine.stream.successful_updates
                publish('slice-ladder',ladder)
            final=engine.state_dict()
            rung.update(status='complete',committed_stream={key:final['stream'][key] for key in ('successful_updates','accepted_tape_sha256','hash_chain','first_batch_sha256','last_batch_sha256','negative_source_neighbor_count','uniform_word_attempts')},
                complete_step_windows_seconds=[sum(step['full_step_seconds'] for step in rung['steps'][begin:begin+16]) for begin in (0,16)],
                mean_complete_pair_seconds=sum(step['full_step_seconds'] for step in rung['steps'])/32,
                state_validation_and_all_steps_seconds=time.monotonic()-before)
            del final
        except torch.cuda.OutOfMemoryError as error:
            rung.update(status='rejected_allocator_memory',reason=str(error)[:2000],
                scope='Only this registered slice under the conservative allocator bound; no scientific model result.')
        finally:
            rung.update(elapsed_seconds=time.monotonic()-before,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            if engine is not None:del engine
            release();publish('slice-ladder',ladder)
    valid=[rung for rung in ladder['rungs'] if rung['status']=='complete']
    ladder['selection_complete']=len(ladder['rungs'])==6 and all(rung['status'] in ('complete','rejected_allocator_memory') for rung in ladder['rungs'])
    if not valid:raise RuntimeError('No complete valid slice within the first probe memory envelope')
    chosen=min(valid,key=lambda rung:(rung['mean_complete_pair_seconds'],rung['slice_size']))
    ladder.update(status='complete',selected_cost_only_slice=chosen['slice_size'],
        selection_scope='Slice ladder choice only; no full steady pilot, complete path or production authority.')
    publish('slice-ladder',ladder);retire('slice-ladder',ladder)
    workspace.create('steady-pilot');guard()
    predicted_steady_seconds=1.25*chosen['mean_complete_pair_seconds']*(512+4096)
    steady={'status':'not_attempted_bound','attempted':False,'planned_warmup':512,'planned_timed':4096,
        'remaining_work_seconds_at_decision':remaining(),'measured_rate_forecast_seconds':predicted_steady_seconds,
        'complete':False,'paired_updates':0,'timing_windows':None,
        'reason':'A complete512warmup+4096timed pilot plus20seconds completion margin cannot fit the first work window; no truncated prefix is claimed as steady qualification.'}
    if predicted_steady_seconds+20<remaining():
        steady.update(status='running',attempted=True,reason=None,attempt_started_unix_seconds=time.time())
        publish('steady-pilot',steady)
        before=time.monotonic();engine=PairedRoot(law,reader,device=device,slice_size=chosen['slice_size'],identity=identity)
        windows=[[],[]];first=last=None
        for index in range(512+4096):
            guard();metric=engine.step(witness=index in (0,511,2559,4607))
            if index>=512:windows[(index-512)//2048].append(metric['full_step_seconds'])
            first=first or metric['event_sha256'];last=metric['event_sha256'];steady['paired_updates']=index+1
            if (index+1)%32==0:publish('steady-pilot',steady)
        final=engine.state_dict()
        steady.update(status='complete',complete=True,timing_windows=[{'paired_updates':len(values),'seconds':sum(values)} for values in windows],
            first_batch_sha256=first,last_batch_sha256=last,accepted_tape_sha256=final['stream']['accepted_tape_sha256'],
            total_seconds=time.monotonic()-before)
        del final,engine;release()
    publish('steady-pilot',steady);retire('steady-pilot',steady)
    workspace.create('cost-summary');guard()
    mean_pair=chosen['mean_complete_pair_seconds']
    if steady['complete']:mean_pair=sum(window['seconds'] for window in steady['timing_windows'])/4096
    optimistic={str(endpoint):1.25*mean_pair*endpoint for endpoint in (81920,163840)}
    summary={'status':'complete','bounded_cost_probe_only':True,'complete_qualification':False,
        'selected_slice':chosen['slice_size'],'complete_paired_step_seconds':mean_pair,
        'timing_scope':'Full paired step measured on this local implementation; timing is not a universal lower bound or across-run performance interval.',
        'optimistic_variable_only_forecast_seconds':optimistic,'fit_slot_seconds':4320,
        'fits_minimum_slot_before_fixed_costs':optimistic['81920']<=4320,
        'remaining_complete_production_costs':{'cold_start_and_actual_full_source_resume':None,'late_atomic_checkpoint_exports':None,
            'complete_role_projections':None,'canonical_singleton_order_reload_and_raw_serving':None,
            'full1M_and32D_rank_tail_collision_profiles':None,'2000_family_intervals_and_loss_calibration':None,
            'resident_native_matched_boundary_cost':None,'complete_cleanup_failure_and_retention_plan':None},
        'interpretation':'If the optimistic minimum exceeds the slot, this frozen measured implementation fails that slot screen. No unknown path is treated as zero and no architecture-family rejection follows. Otherwise full admission still remains pending.',
        'production_authorized':False,'scientific_quality_obtained':False,'steady_pilot_complete':steady['complete'],
        'source_rows_gathered':reader.rows_read,'source_gather_seconds':reader.gather_seconds,
        'elapsed_helper_seconds':time.monotonic()-started}
    publish('cost-summary',summary);retire('cost-summary',summary)
    return {'status':'complete','measured_paths':COMPONENTS,'complete_production_forecast':False,
        'qualification_complete':False,'production_authorized':False,'summary':summary}
