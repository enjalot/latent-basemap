"""Repair device placement in the optimizer-state equality assertion only."""
from .common import *
from .jobs import enqueue,spec
from .growth_scale_prepare import PREP,PROJECT,HORIZON,FOLDER
import sys
import time
import numpy as np

REG=ROOT/'registrations/growth-scale-qualification-v2.json'
OUT=ROOT/'reports/growth-scale-qualification-v2.json'


def register():
    from . import growth_scale_model,scale_models,growth_scale_prepare
    immutable(REG,dict(status='registered',experiment_id='BDS-P6-scale-qualification-v2',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),optimizer=bind(growth_scale_model.__file__),setup=bind(scale_models.__file__),preparation=bind(PREP),projection=bind(PROJECT),
        original=bind(ROOT/'registrations/growth-scale-preparation-v1.json'),failed_receipt=bind(ROOT/'jobs/growth-scale-qualify-v1/receipt.json'),
        repair='The v1 coordinate equality passed, but optimizer-state assertion compared a CPU step scalar with its restored CUDA scalar. Compare tensor values on CPU, preserving optimizer, schedule and qualification scope; retain original failed cost and checkpoint.',
        qualification='Exact16 versus8+checkpoint+8 coordinate AND optimizer values, then240 timed updates per arm at full cardinality. No quality outcomes. Same synthetic seed, native model, masks and262144 horizon.',
        forecast=dict(gpu_hard_seconds=300,threads=4,host_gib=10,new_storage_gib=.3)))
    job=spec('growth-scale-qualify-v2',MODULE+'.growth_scale_qualification_v2',['run'],threads=4,memory=10,seconds=300,gpu=True,disk=.3,
        outputs=[OUT],card='P6',experiment='BDS-P6-scale-qualification-v2',registration=REG,category='followup',
        sources=[__file__,growth_scale_model.__file__,scale_models.__file__,growth_scale_prepare.__file__,Path(__file__).with_name('common.py')])
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job)


def run():
    import torch
    from .scale_models import setup
    from .growth_scale_model import step
    started=time.monotonic();r=read(REG);checked(r['source']);setup();p=read(checked(r['preparation']));projection=read(checked(r['projection']));origin=torch.from_numpy(np.load(checked(projection['neural']))).cuda()
    rng=np.random.default_rng(2026102793);pairs=rng.integers(len(origin),size=(256,1024,2),dtype=np.int32);same=pairs[:,:,0]==pairs[:,:,1];pairs[:,:,1][same]=(pairs[:,:,1][same]+1)%len(origin)
    anchors=np.load(checked(p['artifacts']['anchors']));data=dict(pairs=torch.from_numpy(pairs).cuda(),anchor_draws=torch.from_numpy(anchors[rng.integers(len(anchors),size=(256,128))].astype(np.int32)).cuda(),
        oldmask=torch.from_numpy(np.load(checked(p['artifacts']['oldmask']))).cuda(),affected=torch.from_numpy(np.load(checked(p['artifacts']['affected']))).cuda())
    folder=FOLDER/'qualification-v2';folder.mkdir(exist_ok=False);radius=p['old_map_p95_radius'];results={}
    for arm in ['global','hard','soft']:
        coords=torch.nn.Parameter(origin.clone());opt=torch.optim.Adam([coords],lr=.02,foreach=False);checkpoint=folder/(arm+'-restart.pt')
        for i in range(16):
            step(coords,opt,data,i,arm,origin,radius,HORIZON)
            if i==7:torch.save(dict(coordinates=coords.detach(),optimizer=opt.state_dict(),next_step=8),checkpoint)
        other=torch.nn.Parameter(origin.clone());otheropt=torch.optim.Adam([other],lr=.02,foreach=False);state=torch.load(checkpoint,map_location='cuda',weights_only=False)
        other.data.copy_(state['coordinates']);otheropt.load_state_dict(state['optimizer'])
        for i in range(8,16):step(other,otheropt,data,i,arm,origin,radius,HORIZON)
        assert torch.equal(coords,other)
        for key,value in opt.state[coords].items():
            if torch.is_tensor(value):assert torch.equal(value.cpu(),otheropt.state[other][key].cpu())
        del other,otheropt,state;torch.cuda.synchronize();tick=time.monotonic()
        for i in range(16,256):step(coords,opt,data,i,arm,origin,radius,HORIZON)
        torch.cuda.synchronize();elapsed=time.monotonic()-tick
        fixed=data['oldmask'] if arm=='hard' else ~data['affected'] if arm=='soft' else None
        if fixed is not None:assert torch.equal(coords[fixed],origin[fixed])
        results[arm]=dict(exact_numeric_restart=True,measured_updates=240,wall_seconds=elapsed,forecast262144_seconds=elapsed/240*HORIZON,safety2_forecast_seconds=elapsed/240*HORIZON*2)
        print(arm,results[arm],flush=True);del coords,opt
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),preparation=bind(PREP),qualification_passed=True,arms=results,
        quality_outcomes_obtained=False,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
