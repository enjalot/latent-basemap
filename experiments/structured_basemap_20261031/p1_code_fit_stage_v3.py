"""UNADMITTED v3 fresh code fit with unclipped exact timing witnesses.

The training recipe, event law, horizons, exports and storage selection match
reviewed pipeline_v1. This successor adds synchronized per-arm construction
and shared setup accounting for the later R4 equal-time join. No CLI or
admission; a supervised wrapper authenticates the complete source/request.
"""
from __future__ import annotations

import copy
from pathlib import Path
import time

from .durable_common import bind,checked,immutable,read
from .p1_pipeline_v1 import stage_identity


def code_fit(source,source_identity,request,request_binding,inputs,root,torch,np):
    from . import p1_components as components,p1_training_clock_v1 as training,p1_routing_assets_v1 as routing
    from . import p1_source_assets_v1 as graph_assets,source_storage_v1 as storage,source_storage_stream_v1 as streamed
    began=training.synchronized_time('cuda:0');scientific=read(checked(request['card_registration']));parameters=request['parameters']
    if set(parameters)!={'purpose','dimensions','updates','storage'}:raise ValueError('Exact code stage parameter schema required')
    if parameters['storage'] not in ('compact','streamed'):raise ValueError('Explicit prospective source-storage path required')
    dimensions=parameters['dimensions']
    purpose=parameters['purpose']
    if purpose not in ('R1','R4_fresh') or scientific['code_purpose']!=purpose:
        raise ValueError('Only registered R1 and fresh paired R4 are implemented; historical reuse remains unimplemented')
    if dimensions!=({'R1':[32],'R4_fresh':[2,32]}[purpose]) or dimensions!=scientific['code_dimensions']:
        raise ValueError('Code stage differs from the registered complete arm roster')
    updates=({'R1':384,'R4_fresh':192}[purpose]) if request['kind']=='qualification' else 81920
    if parameters['updates']!=updates:raise ValueError('No changed code horizon or unbounded pilot')
    expected_inputs={'graph'}
    if request['kind']=='production':expected_inputs.add('storage_selection')
    if set(request['inputs'])!=expected_inputs:raise ValueError('Code stage input roster differs')
    if request['kind']=='production':
        selection=read(checked(inputs['storage_selection']))
        if (selection.get('schema')!='p1-source-storage-selection-v1' or selection.get('status')!='complete' or
            selection['choice']!=parameters['storage'] or selection['card_registration']!=request['card_registration'] or
            selection['selected_before_development_quality'] is not True):raise ValueError('Frozen measured storage selection required')
        review=read(checked(selection['review']))
        if (review['status']!='passed' or review['unresolved_material_objections'] or
            review['selection_body']!={key:value for key,value in selection.items() if key!='review'}):
            raise ValueError('Measured storage decision lacks exact independent review')
    graph_binding=inputs['graph'];graph,unused=graph_assets.load(graph_binding);del unused
    if graph['identity']!=source_identity:raise ValueError('Code graph identity differs from scientific source')
    role,_,_=graph_assets.authenticate(source,source_identity)
    if parameters['storage']=='compact':
        resident,storage_record=storage.materialize_exact(role,'cuda:0',identity=source_identity,
            expected_canonical_sha256=graph['canonical_input_sha256'],chunk_rows=4096)
    else:
        resident,storage_record=streamed.prepare(role,'cuda:0',identity=source_identity,
            expected_canonical_sha256=graph['canonical_input_sha256'])
    immutable(root/'source-storage.json',storage_record)
    stream=routing.global_stream(graph_binding,'cuda:0','code')
    models={};arm_preparation_seconds={}
    for dimension in dimensions:
        name='learned'+str(dimension);arm_started=training.synchronized_time('cuda:0')
        models[name]=components.Code(dimension=dimension,seed=1729).to('cuda:0')
        arm_preparation_seconds[name]=training.synchronized_time('cuda:0')-arm_started
    constructors={name:dict(kind='p1_code',dimension=model.dimension,seed=1729) for name,model in models.items()}
    training.atomic_torch_save(root/'coupled-initializers.pt',{name:model.initializer() for name,model in models.items()})
    identity=stage_identity(request,request_binding,source_identity,graph_binding,graph)
    identity['implementation']['p1_code_fit_stage_v3']=bind(__file__)
    identity['implementation']['p1_training_clock_v1']=bind(Path(__file__).with_name('p1_training_clock_v1.py'))
    identity['implementation']['p1_clock_math_v1']=bind(Path(__file__).with_name('p1_clock_math_v1.py'))
    class TimedFit(training.PairedFit):
        def update_clock(self):
            attributed=super().update_clock();update=self.stream.successful_updates
            if update%64==0 and update not in self.boundaries:
                self.boundaries[update]=dict(paired_elapsed_seconds=self.attributable_seconds,
                    arm_attributed_seconds=dict(attributed))
            return attributed
    fit=TimedFit(models,{name:resident for name in models},stream,'code',identity,constructors,root/'fit',mode=request['kind'])
    fit.boundaries={};setup_seconds=training.synchronized_time(fit.device)-began
    shared_setup=setup_seconds-sum(arm_preparation_seconds.values())
    if shared_setup<0:raise AssertionError('Code preparation timing intervals overlap')
    # The engine uses qualification/production names and never accepts a
    # partial paired update. Caller failure records preserve safe checkpoints.
    result=copy.deepcopy(fit.run(updates))
    if result['status']!='complete':raise RuntimeError('Code stage safely checkpointed before its registered endpoint; completion remains false')
    extra_export_seconds=0.
    if request['kind']=='qualification':
        export_began=training.synchronized_time(fit.device);fit.export()
        extra_export_seconds=training.synchronized_time(fit.device)-export_began
    windows=[]
    if request['kind']=='qualification':
        for lower in range(0,updates,64):
            upper=lower+64
            windows.append(dict(from_update=lower,to_update=upper,
                role='warmup' if lower==0 else 'steady',
                paired_seconds=fit.boundaries[upper]['paired_elapsed_seconds']-fit.boundaries[lower]['paired_elapsed_seconds'],
                arm_attributed_seconds={name:fit.boundaries[upper]['arm_attributed_seconds'][name]-fit.boundaries[lower]['arm_attributed_seconds'][name] for name in models}))
    timings=dict(pre_run_setup_seconds=setup_seconds,shared_pre_run_setup_seconds=shared_setup,
        own_arm_model_construction_seconds=arm_preparation_seconds,
        arm_pipeline_preparation_seconds={name:shared_setup+seconds for name,seconds in arm_preparation_seconds.items()},
        preparation_attribution='Synchronized own-arm model construction/placement is exclusive. Shared source authentication, exact storage materialization, graph/event stream, coupled initializer receipt and PairedFit optimizer/state-hash/tape construction are attributed fully to each arm. Other-arm construction and fit/export work are excluded from that arm pipeline clock. Cache/router/downstream scoring costs are separate.',
        initial_exports_checkpoint_seconds=fit.boundaries[0]['paired_elapsed_seconds'],
        whole_paired_update_windows=windows,
        endpoint_checkpoint_closure_seconds=fit.attributable_seconds-fit.boundaries[updates]['paired_elapsed_seconds'],
        extra_pilot_export_seconds=extra_export_seconds,
        policy='Synchronized accepted whole-update windows include event construction, canonical gathers, all paired model/optimizer updates and commit. Fixed setup/initial export/endpoint closure/extra pilot exports stay separate; supervised receipt charges the entire occupied lifetime including later summaries, hashes and rechecks.')
    positive=stream.graph.positive_rows
    exposure=dict(positive_degree_rows=len(positive),visited_positive_anchors=int((stream.anchor_counts[positive]>0).sum()),
        source_rows_with_positive_endpoint=int((stream.source_positive_counts>0).sum()),
        distinct_directed_edges_visited=int((stream.edge_counts>0).sum()),directed_edges=len(stream.edge_counts),
        negative_attempts=stream.negative_attempts,empty_negative_events=stream.empty_negative_events,
        source_rows_without_positive_degree=stream.graph.n-len(positive))
    if request['kind']=='production' and exposure['visited_positive_anchors']!=exposure['positive_degree_rows']:
        raise RuntimeError('Completed horizon did not visit every allowed positive-degree source anchor')
    models={path.name:bind(path) for path in sorted((root/'fit').glob('learned*-u*.pt'))}
    return dict(status='complete',fit=result,models=models,accepted_packs=bind(root/'fit/accepted-packs.sha256'),
        latest_resume=bind(root/'fit/latest.pt'),coupled_initializers=bind(root/'coupled-initializers.pt'),
        source_storage=bind(root/'source-storage.json'),exposure=exposure,identity=identity,timings=timings,
        scope='Code training only. Source/graph/native/runtime validity and full metric profiles remain separate; no router/head/utility conclusion.')
