"""Owner-directed P4 original-graph preparation and complete registered fits."""
from pathlib import Path
import copy
import gc
import json
import os
import sys
import time
import traceback
from .durable_common import bind,checked,read,write,immutable


def environment(spec):
    from .p1_pipeline_v1 import numerical_environment,clamp_known_import_effects
    np,torch=numerical_environment(spec);guard,_=clamp_known_import_effects()
    return np,torch,guard


def inputs(spec):
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    scientific=read(checked(spec['scientific']));source=Source('monet');guard,_=clamp_known_import_effects()
    return scientific,source,guard


def graph(spec,out,np,torch):
    from . import p4_source_assets_v1 as graphs
    scientific,source,guard=inputs(spec)
    try:
        result=graphs.prepare(source,scientific['source_identity'],out/'scratch/graph')
        return dict(graph=bind(out/'scratch/graph/complete.json'),preparation=result['timing'] if 'timing' in result else result.get('timings'),scientific_comparison_complete=False)
    finally:source.close()


def fit(spec,out,np,torch):
    from . import p4_source_assets_v1 as graphs,p4_model_assets_v2 as assets
    from . import p4_initialization_v7 as initialization,p4_components_v1 as components
    from . import p4_events_v1 as events,p4_training_v5 as training,p4_observer_v7 as observations
    from .p1_pipeline_v1 import clamp_known_import_effects
    scientific,source,guard=inputs(spec);device=torch.device('cuda:0')
    preparation_started=time.monotonic()
    try:
        if spec['selected_endpoint']!=161551 or scientific['schedule']['target_updates']!=161551:
            raise ValueError('Frozen full three-arm target required')
        graph_binding=read(spec['graph_result'])['result']['graph'];graph_record,arrays=graphs.load(graph_binding)
        role,ids,families,manifest=graphs.authenticate(source,scientific['source_identity'])
        copied={key:torch.from_numpy(np.array(arrays[key],copy=True)).to(device) for key in ('offsets','targets','ordered_ids')}
        graph_identity=dict(producer=graph_binding,identity=scientific['source_identity'],arrays=graph_record['arrays'])
        init_dir=out/'retained/initialization';init_dir.mkdir()
        pairs,fixed,events_record=initialization.freeze_calibration_events(arrays,init_dir/'events')
        for value in arrays.values():
            if getattr(value,'_mmap',None) is not None:value._mmap.close()
        del arrays;gc.collect()
        parent,parent_record=assets.parent(scientific['parent'],expected_roles=scientific['source_identity']['roles'],device=device)
        extra_guard,_=clamp_known_import_effects()
        resident,resident_record=initialization.resident_source(role,device,expected_sha256=manifest['normalized_input_full_sha256'],on_progress=lambda v:write(out/'source-progress.json',v))
        initial,lengths,calibration=initialization.initialize(parent,resident,pairs,init_dir/'models',source_identity=scientific['source_identity'],event_binding=bind(init_dir/'events/events.json'),resident_record=resident_record)
        identity=dict(scientific_registration=spec['scientific'],stage_registration=bind(spec['_path']),
            source_role=source.roles['records']['train_A_1000000'],source_graph=graph_identity,parent=parent_record,
            calibration=bind(init_dir/'models/complete.json'),implementation=spec['sources'],precision='Native FP32; no AMP/TF32; exact unchanged events and objectives.',initializers=calibration['initializers'])
        immutable(out/'retained/preparation.json',dict(elapsed_seconds=time.monotonic()-preparation_started,parent=parent_record,source=resident_record,calibration=calibration))

        class PersistentFit(training.PairedFit):
            def checkpoint(self):
                super().checkpoint()
                value=dict(stage=self.stage,successful_updates=self.stream.successful_updates,required_updates=self.selected_endpoint,elapsed_seconds=self.elapsed(),pid=os.getpid())
                write(out/'progress.json',value);print(json.dumps(value),flush=True)

        def run_stage(stage,models,stage_lengths,endpoint):
            stream=events.Events(copied['offsets'],copied['targets'],copied['ordered_ids'],stage=stage,identity=graph_identity)
            observer=observations.Observer(fixed,dict(frozen_events=bind(init_dir/'events/events.json'),source=scientific['source_identity']))
            trainer=PersistentFit(models,resident,parent,stream,stage_lengths,identity,out/'retained'/stage,mode='production',selected_endpoint=endpoint,observer=observer)
            result=trainer.run()
            # Save the completed fit and observer before any serving/scoring consumer.
            training.atomic_torch_save(out/'retained'/stage/'observations.pt',result['observer'])
            summary={k:v for k,v in result.items() if k!='observer'}
            summary['observer']=bind(out/'retained'/stage/'observations.pt')
            immutable(out/'retained'/stage/'complete.json',summary)
            if result['status']!='complete':raise InterruptedError('Fit safely checkpointed; registered endpoint remains incomplete')
            return summary

        warm=run_stage('warm',initial,lengths,1024)
        joint,control=components.clone_joint_and_control(initial['warm-JC'])
        models=dict(J=joint,C=control,R_HX=copy.deepcopy(initial['warm-R_HX']))
        stage_lengths=dict(J=lengths['warm-JC'],C=lengths['warm-JC'],R_HX=lengths['warm-R_HX'])
        del initial;gc.collect()
        residual=run_stage('residual',models,stage_lengths,161551)
        exports={p.name:bind(p) for p in (out/'retained/residual').glob('*-u*.pt')}
        for arm in models:
            directory=out/'retained'/arm;directory.mkdir()
            os.link(out/f'retained/residual/{arm}-u161551.pt',directory/'model.pt')
        return dict(warm=warm,residual=residual,exports=exports,source_graph=graph_binding,
            inherited_fitting_rows=4000000,new_fitting_rows=1000000,
            scientific_comparison_complete=False,next='Project saved half/full maps and score frozen development panels; training diagnostics retained without recipe tuning.')
    finally:source.close()


def main(path):
    spec=read(path);spec['_path']=path;out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True)
    (out/'retained').mkdir(exist_ok=True);(out/'scratch').mkdir(exist_ok=True);begun=time.monotonic()
    try:
        np,torch,guard=environment(spec)
        result=globals()[spec['operation']](spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun,scientific_registration=spec['scientific']))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun,disposition='Diagnose implementation or numerical cause; preserve all completed fits; no family rejection.'))
        raise

if __name__=='__main__':main(sys.argv[1])
