"""Finish a timed-out projection without repeating completed training or maps."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import time
import sys

REG=ROOT/'registrations/frozen-readout-source-projection-v2.json'
FIT=ROOT/'fits/frozen-readout-source512-v1'


def register():
    from . import readout_models,readout_screen,scale_models
    from experiments.openalex_scale48_20261024 import public_source
    original=ROOT/'registrations/frozen-code-readout-screen-v1.json';r=read(original);failed=ROOT/'jobs/frozen-readout-fit-source512-v1/receipt.json';assert read(failed)['status']=='failed'
    existing=[FIT/n for n in ['step-16384.pt','step-32768.pt','latest.pt','train-16384.npy','query-16384.npy','reference-16384.npy','train-32768.npy','query-32768.npy']]
    assert all(p.exists() for p in existing) and not (FIT/'reference-32768.npy').exists()
    immutable(REG,dict(status='registered',experiment_id='BDS-P5-source-readout-projection-continuation-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        original=bind(original),original_source=bind(readout_screen.__file__),models=bind(readout_models.__file__),checkpoint=bind(scale_models.__file__),reader=bind(public_source.__file__),
        failed_receipt=bind(failed),existing={p.name:bind(p) for p in existing},
        diagnosis='Original300-second stage completed all32768 updates and both training/query maps plus first reference map. It timed out during the second raw-source reference projection. Qualification forecast covered optimization but understated two source-store projection passes. No scientific loss or model change.',
        continuation='Verify finite complete existing arrays, checkpoint step identities and recomputed257-row query witnesses. Reuse byte-bound completed projections; compute only missing reference32768 through original2048 padded path, CPUFP32 unit-normalized source input. No additional updates or refitting. Write original fit completion with continuation provenance and retained failed cost.',
        forecast=dict(gpu_hard_seconds=600,threads=4,host_gib=8,new_storage_gib=.01,reason='One remaining raw-source pass; hard bound exceeds the entire prior300-second attempt. Retain original failed301.4GPU seconds and conservative CPU charge. Original fit-only timing was not persisted and remains unavailable.')))
    job=spec('frozen-readout-source-projection-v2',MODULE+'.readout_source_projection_v2',['run'],threads=4,memory=8,seconds=600,gpu=True,disk=.01,
        outputs=[FIT/'fit.json'],card='P5',experiment='BDS-P5-source-readout-projection-continuation-v2',registration=REG,category='followup',sources=[__file__,readout_models.__file__,readout_screen.__file__,scale_models.__file__,public_source.__file__,Path(__file__).with_name('common.py')])
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job)


def run():
    import torch
    from . import readout_models as m,scale_models
    from experiments.openalex_scale48_20261024.public_source import Source
    started=time.monotonic();r=read(REG);checked(r['source']);original=read(checked(r['original']));p=read(checked(original['preparation']))
    for b in r['existing'].values():checked(b)
    scale_models.setup();model=m.Readout('source512').cuda();opt=m.optimizer(model);mean=torch.tensor(p['display_mean'],device='cuda',dtype=torch.float32);scale=p['display_scale'];target=np.load(checked(p['target']))
    source=Source('monet-dino-full');witness=np.linspace(0,4095,257,dtype=np.int64);x=source.vectors('dev_queries',witness,normalize=True);projection={};training={}
    for step in [16384,32768]:
        cp=checked(r['existing'][f'step-{step}.pt']);assert scale_models.restore(cp,model,opt)==step
        q=np.load(checked(r['existing'][f'query-{step}.npy']));z=np.load(checked(r['existing'][f'train-{step}.npy']));assert q.shape==(4096,2) and z.shape==(2000000,2) and np.isfinite(q).all() and np.isfinite(z).all()
        np.testing.assert_array_equal(m.project(model,x,mean,scale),q[witness]);entry=dict(model=bind(cp),query=bind(FIT/f'query-{step}.npy'),train=bind(FIT/f'train-{step}.npy'))
        if step==16384:
            ref=np.load(checked(r['existing']['reference-16384.npy']),mmap_mode='r');assert ref.shape==(1000000,2) and np.isfinite(ref).all();entry['reference']=r['existing']['reference-16384.npy'];entry['projection_seconds']=None
        else:
            tick=time.monotonic();path=FIT/'reference-32768.npy';out=np.empty((1000000,2),np.float32)
            for begin in range(0,len(out),8192):out[begin:begin+8192]=m.project(model,source.vectors('ref_heldout',slice(begin,min(len(out),begin+8192)),normalize=True),mean,scale)
            with (FIT/'reference-continuation.tmp').open('wb') as f:np.save(f,out)
            os.replace(FIT/'reference-continuation.tmp',path);entry['reference']=bind(path);entry['projection_seconds']=time.monotonic()-tick
        error=np.mean((z.astype(np.float64)-target)**2,axis=1);training[str(step)]=dict(native_coordinate_mse=float(error.mean()),normalized_mse=float(error.mean()/scale**2),
            error_quantiles=np.quantile(error,[.5,.95,.99,1]).tolist(),rows=len(z),scope='Exact finite training population; one fit seed, no sampling confidence claim')
        projection[str(step)]=entry
    source.close();trace=[read(FIT/f'trace-{i}.json') for i in range(2048,32769,2048)]
    immutable(FIT/'fit.json',dict(status='complete',experiment_id=original['experiment_id'],registration=r['original'],continuation=bind(REG),original_failed_receipt=r['failed_receipt'],preparation=original['preparation'],arm='source512',successful_updates=32768,
        training_row_events=32768*1024,parameters=sum(v.numel() for v in model.parameters()),parameter_bytes=sum(v.numel()*v.element_size() for v in model.parameters()),input_feature_bytes=2000000*1536*2,
        fit_seconds_this_invocation=0.,original_fit_seconds_unavailable=True,cost_policy='Original entire failed stage charged; new stage contains only projection/validation, no training.',
        start_step_this_invocation=32768,projection=projection,training_error=training,trace=trace,query_witnesses=witness.tolist(),peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
