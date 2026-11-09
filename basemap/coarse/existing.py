"""Repackage an existing residual global map without changing its weights."""
from pathlib import Path
import numpy as np
import torch
from .io import read,write,bind,checked,load
from .models import CoarseStudent,global_checkpoint,parameter_count
from .training import state_cpu


def export_global(root,roster,spec):
    root=Path(root);ds,arm=spec['dataset'],spec['arm']
    item=next(m for m in roster['maps'] if m['dataset']==ds and m['arm']==spec['source_arm'])
    source_path=checked(item['model']);source,metadata=global_checkpoint(source_path,'cpu')
    assert item['input_policy']=='canonical_float32'
    assert hasattr(source,'blocks') and len(source.blocks)==2
    width=metadata['width'];dimension=metadata['dimension']
    assert source.down[0].out_features==width*3//4
    config=dict(width=width,dimension=dimension,mode='global',architecture='residual')
    mapping=CoarseStudent(**config)
    original=source.state_dict()
    adapted={('head.'+name.removeprefix('proj_out.') if name.startswith('proj_out.') else 'body.'+name):value for name,value in original.items()}
    mapping.load_state_dict(adapted);state=state_cpu(mapping)
    assert sum(v.numel() for v in state.values())==parameter_count(**config)
    frame=dict(mean=[0.]*dimension,scale=1.)
    out=root/'models'/ds/arm;out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(model=state,config=config,frame=frame,updates=spec['inherited_updates'],spec=spec,source=bind(source_path)),out/'model.pt')
    torch.save(dict(head=state_cpu(mapping.head),dimension=dimension,mode='global',frame=frame),out/'heads.pt')
    torch.save(dict(model=state,config=config,frame=frame,inference_batch=256),out/'package.pt')
    write(out/'fit.json',dict(kind='existing_export_no_fit',dataset=ds,arm=arm,spec=spec,config=config,updates=spec['inherited_updates'],coordinate_support_coverage=spec['inherited_training_support'],parameters=metadata['parameters'],trainable_parameters=metadata['parameters'],optimizer_and_checkpoint_seconds=0.,calibration_seconds=0.,coefficient=None,calibration=[],final_gradient_audit=[],final_gradient_audit_seconds=0.,clipped_updates=0,trace=[],model=bind(out/'model.pt'),heads=bind(out/'heads.pt'),package=bind(out/'package.pt'),source=bind(source_path),scope='Existing global checkpoint repackaged by parameter-key remapping only. No fit, new supervision, optimizer update, alignment or coordinate rescaling. Prior training exposure is inherited.'))


def verify_export(root,roster,spec):
    from .trials import trial_roster
    from .verification import verify_measurement
    root=Path(root);ds,arm=spec['dataset'],spec['arm'];base=root/'models'/ds/arm
    adapted,task=trial_roster(root,roster,spec);verify_measurement(root,adapted,task)
    record=read(base/'fit.json');model=torch.load(checked(record['model']),map_location='cpu',weights_only=False)
    package=torch.load(checked(record['package']),map_location='cpu',weights_only=False)
    heads=torch.load(checked(record['heads']),map_location='cpu',weights_only=False)
    source,_=global_checkpoint(checked(record['source']),'cpu')
    for name,value in source.state_dict().items():
        renamed='head.'+name.removeprefix('proj_out.') if name.startswith('proj_out.') else 'body.'+name
        assert torch.equal(value,model['model'][renamed]) and torch.equal(value,package['model'][renamed])
        if name.startswith('proj_out.'):assert torch.equal(value,heads['head'][name.removeprefix('proj_out.')])
    assert package['frame']==dict(mean=[0.]*record['config']['dimension'],scale=1.)
    assert record['parameters']==parameter_count(**record['config'])
    train=load(adapted['maps'][0]['coordinates']['train'])
    assert train.shape==(2000000,record['config']['dimension']) and np.isfinite(train).all()
    serving=read(root/'serving'/ds/arm/'summary.json');assert serving['package_bytes']==Path(record['package']['path']).stat().st_size
    for mode in serving['modes']:assert serving['modes'][mode]['max_abs_replay_error']<=1e-5+1e-6*np.abs(train).max()
    # All query coordinates witness the changed execution backend against the
    # previously measured CPU realization, without asserting bitwise equality.
    source_item=next(m for m in roster['maps'] if m['dataset']==ds and m['arm']==record['spec']['source_arm'])
    from .measurement import coordinate_paths
    previous=load(coordinate_paths(root,source_item)['query'])
    actual=load(adapted['maps'][0]['coordinates']['query'])
    error=float(np.max(np.abs(np.asarray(actual,np.float64)-np.asarray(previous,np.float64))))
    assert np.allclose(actual,previous,atol=spec['coordinate_atol'],rtol=spec['coordinate_rtol']),error
    write(root/'verification'/ds/(arm+'__none')/'fit-audit.json',dict(status='pass',kind='existing_export_no_fit',source=record['source'],model=record['model'],heads=record['heads'],package=record['package'],all_source_tensors_unchanged=True,parameters_verified=True,inherited_updates=record['updates'],inherited_support=record['coordinate_support_coverage'],new_training_updates=0,cpu_vs_package_query_max_abs_error=error,coordinate_tolerance=dict(atol=spec['coordinate_atol'],rtol=spec['coordinate_rtol']),scope='Root-owned post-run export/scoring/request verification. Existing weights are unchanged, while FP32 execution backend/batch realization can differ; this is not a new fitted model or independent replication.'))
