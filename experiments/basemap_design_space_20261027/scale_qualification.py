"""Structural/restart qualification and timing before admitting scale fits."""
from .common import *
from .jobs import enqueue,spec
import sys
import time

REG=ROOT/'registrations/scale-student-qualification-v1.json'
OUT=ROOT/'reports/scale-student-qualification-v1.json'


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-P1-B-qualification-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),models=bind(Path(__file__).with_name('scale_models.py')),
        substrate=bind(ROOT/'reports/scale-student-data-v2.json'),
        qualification='All five arms: zero initial residual, exact overview, static-level identity where applicable, finite update/restart parity. Shared scale embedding must be structurally active under a fixed parameter perturbation. Fixed padded inference reorder parity. Time128 updates per arm for prospective production forecast.',
        scope='Qualification outputs are not scored for utility. One fit seed; deterministic data schedule. Restart is a fresh model/optimizer instance from an explicit numeric checkpoint in the same qualified process.',
        stopping='No production fit in this job; hard120s,0.1GiB; report forecast before subsequent admission.'))
    enqueue(spec('scale-student-qualification-v1',MODULE+'.scale_qualification',['run'],threads=4,memory=8,
        seconds=120,gpu=True,disk=.1,outputs=[OUT],card='P1',experiment='BDS-P1-B-qualification-v1',
        registration=REG,sources=[__file__,Path(__file__).with_name('scale_models.py'),Path(__file__).with_name('common.py')]))


def run():
    import numpy as np
    import torch
    from . import scale_models as sm
    r=read(REG);checked(r['source']);checked(r['models']);p=read(checked(r['substrate']))
    started=time.monotonic();sm.setup();data=sm.load_data(p);folder=ROOT/'qualification/scale-v1';folder.mkdir(parents=True,exist_ok=False)
    results={};sample=data['standard_features'][:257];base=data['parent_coordinates'][:257]
    for arm in sm.ARMS:
        model=sm.ResidualLevels(arm,p['bound']).cuda();opt=sm.optimizer(model)
        with torch.no_grad():
            assert torch.equal(model(sample,1),torch.zeros_like(base))
            assert torch.equal(base+model(sample,0),base)
        torch.cuda.synchronize();tick=time.monotonic();trace=[]
        for step in range(128):
            trace.append(sm.update(model,opt,data,step))
            if step==63:sm.save_checkpoint(folder/(arm+'.pt'),model,opt,64)
        torch.cuda.synchronize();elapsed=time.monotonic()-tick
        other=sm.ResidualLevels(arm,p['bound']).cuda();otheropt=sm.optimizer(other)
        resume=sm.restore(folder/(arm+'.pt'),other,otheropt);assert resume==64
        for step in range(resume,128):sm.update(other,otheropt,data,step)
        assert sm.state_equal(model,other)
        with torch.no_grad():
            assert torch.equal(base+model(sample,0),base)
            static_equal=torch.equal(model(sample,1),model(sample,2))
            if arm in ('static','width'):assert static_equal
            if arm=='shared':
                changed=sm.ResidualLevels(arm,p['bound']).cuda();changed.load_state_dict(model.state_dict())
                changed.embedding.weight[1].add_(1.)
                assert not torch.equal(changed(sample,1),changed(sample,2))
                del changed
        host=sample.cpu().numpy();a=sm.forward_fixed(model,host,1);reverse=sm.forward_fixed(model,host[::-1].copy(),1)[::-1]
        np.testing.assert_array_equal(a,reverse)
        params=sum(v.numel() for v in model.parameters())
        results[arm]=dict(parameters=params,updates128_wall_seconds=elapsed,
            forecast16384_fit_seconds=elapsed/128*16384*2+60,
            exact_restart=True,exact_overview=True,exact_request_reorder=True,
            levels_equal_after_qualification=static_equal,mean_loss_components=torch.stack(trace).mean(0).cpu().tolist())
        del model,other,opt,otheropt;torch.cuda.empty_cache()
    counts={k:v['parameters'] for k,v in results.items()}
    assert abs(counts['width']/counts['shared']-1)<.0004
    assert abs(counts['independent_matched']/counts['shared']-1)<.0004
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        substrate=bind(checked(r['substrate'])),arms=results,qualification_passed=True,
        utility_scored=False,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
