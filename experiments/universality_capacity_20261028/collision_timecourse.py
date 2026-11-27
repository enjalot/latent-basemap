"""Selected failure-region evolution at retained earlier checkpoints."""
from .common import *
from .jobs import spec,enqueue
from . import collision_diagnostic as cd, sources, main_fits
import numpy as np
import sys,time,gc

REG=ROOT/'registrations/U2-collision-timecourse-v1.json'


def register():
    assert not REG.exists();files=[__file__,cd.__file__,sources.__file__,main_fits.__file__,REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py']
    immutable(REG,dict(status='registered',experiment_id='UC-U2-collision-timecourse-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],parent=bind(cd.REG),
        hypothesis='The later largest collision group may already be collapsed at the retained earlier checkpoint, or lose output/hidden variation between checkpoints. Evaluating those same records locates observed onset without claiming a population collision trajectory or training cause.',
        exposed='MONET largeWshort has307 distinct canonical inputs and families with one output in both CPUFP32/FP64. Its final up.ReLU has4096 all-zero features over that group. OpenAlex large outcomes remain unavailable at registration.',
        roster='Both spaces, exactly all selected records and labels from the parent diagnostic, unchanged canonical inputs and medium/large model exports at161551 successful updates. Compare to parent323102 outputs and traces. Fixed4096 zero-padding, CPUFP32/FP64 exact-value upcast, same synthetic controls and all subgroup counts. No new full-reference projection, fitting, role or source search.',
        selection='Conditioned on the later largest collision group, other later collisions and later unique controls. No statement about all earlier collisions or incidence can follow. Different snapshot results localize change to an interval, not a specific update or cause.',
        measurements='Per-group exact coordinate counts, precision differences, centered output spread, movement between snapshots, all leaf traces for largest group, exact input/model hashes. Preserve counts if no largest collision group exists.',
        resources=dict(jobs=2,each_seconds=600,threads=4,memory_gib=8,disk_gib=.02,maximum_cpu_core_hours_with_controllers=1.7,new_gpu_hours=0),
        stopping='One earlier-snapshot diagnostic per space. No extra checkpoints, threshold selection, intervention, official score changes or retries. Existing resource and scientific gates remain unchanged.'))
    for ds in ['monet','openalex']:
        enqueue(spec('19zzz-collision-timecourse-'+ds,MODULE+'.collision_timecourse',['run',ds],threads=4,memory=8,seconds=600,disk=.02,
            outputs=[ROOT/'reports'/f'collision-timecourse-{ds}-v1.json'],card='U2',experiment='UC-U2-collision-timecourse-v1',registration=REG,sources=files),
            [dict(path=str(ROOT/'reports'/f'coordinate-collision-diagnostic-{ds}-v1.json'),status='complete')])
    immutable(ROOT/'accounting/collision-timecourse-preparation-v1.json',dict(id='collision-timecourse-preparation-v1',category='preparation',card='U2',cpu_seconds=30,gpu_stage_seconds=0,created_utc=now()))


def run(ds):
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    controls=cd.qualify();sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from threadpoolctl import threadpool_limits
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    dp=ROOT/'reports'/f'coordinate-collision-diagnostic-{ds}-v1.json';parent=read(dp);selected=np.load(checked(parent['per_record']))
    source=sources.Source(ds);role=source.role('reference_clean',1000000);x=role[selected['reference_positions']];ids=np.asarray(role.ids[selected['reference_positions']],np.int64)
    assert np.array_equal(ids,selected['ids']) and hashlib.sha256(x.tobytes()).hexdigest()==parent['selected_normalized_fp32_source_sha256']
    labels=selected['groups'];nlargest=int((labels==0).sum());models={};predictions={}
    with threadpool_limits(limits=4):
        for width in [2048,4096]:
            fp=SECONDARY/'fits'/f'{ds}-A1000000-w{width}-d2-s42/fit.json';fit=read(fp);binding=fit['inference_models']['161551'];path=checked(dict(path=binding['path'],sha256=binding['sha256']))
            network=ParametricUMAP.load(str(path),device='cpu').model.eval();before=cd.parameter_hash(network)
            z32,t32=cd.model_values(network,x,nlargest,torch.float32);z64,t64=cd.model_values(network,x,nlargest,torch.float64);assert cd.parameter_hash(network)==before
            groups={}
            for label,name in [(0,'largest_collision'),(1,'other_collisions'),(2,'unique_controls')]:
                mask=labels==label;late=selected[f'w{width}_fp64'][mask];early=z64[mask]
                groups[name]=dict(records=int(mask.sum()),unique_cpu_fp32_coordinates=len(np.unique(z32[mask],axis=0)),unique_cpu_fp64_coordinates=len(np.unique(early,axis=0)),
                    max_abs_cpu_fp32_minus_fp64=float(np.max(np.abs(z32[mask]-early))) if mask.any() else None,
                    early_fp64_spread=cd.layer_stats(early) if mask.any() else None,late_fp64_spread=cd.layer_stats(late) if mask.any() else None,
                    rms_unaligned_snapshot_movement=float(np.sqrt(np.mean(np.sum((early-late)**2,axis=1)))) if mask.any() else None)
            models[str(width)]=dict(fit=bind(fp),model=binding,weight_value_hash_fp32=before,fp64_castback_weight_values_exact=True,groups=groups,layer_trace_cpu_fp32=t32,layer_trace_cpu_fp64=t64)
            predictions[f'w{width}_fp32']=z32;predictions[f'w{width}_fp64']=z64;del network;gc.collect()
    ap=ROOT/'reports'/f'collision-timecourse-{ds}-v1.npz';np.savez_compressed(ap,ids=ids,groups=labels,**predictions)
    immutable(ROOT/'reports'/f'collision-timecourse-{ds}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,parent=bind(dp),earlier_updates=161551,later_updates=323102,
        selected_normalized_fp32_source_sha256=parent['selected_normalized_fp32_source_sha256'],models=models,per_record=bind(ap),controls=controls,
        validity='Identical selected input values/identities and value-preserving upcast checks passed.',mechanism='Retrospective selected-region temporal localization; final-group selection does not estimate earlier population collision incidence.',utility='No official score or deployment change.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
