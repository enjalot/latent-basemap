"""Analytical-boundary and budget-admission witnesses before fitting."""
import tempfile
from unittest.mock import patch
import numpy as np
import torch
from .common import *
from .tiles import *
from . import scheduler

def main():
    results=[]
    for d in (2,3):
        grid=dict(origin=[-16.]*d,root_width=32.,dimensions=d,levels=[2,3])
        faces=np.arange(-80,81,4,dtype=np.float32)
        values=np.unique(np.r_[faces,np.nextafter(faces,np.float32(-np.inf)),np.nextafter(faces,np.float32(np.inf))])
        rng=np.random.default_rng(20261022)
        base=rng.choice(values,(12000,d));b=torch.from_numpy(base)
        for level in (2,3):
            zero=bounded_residual(b,torch.zeros_like(b),grid,level)
            assert torch.equal(zero,b)
            v=torch.from_numpy(rng.choice(np.array([-1e30,-100,-1,-1e-8,0,1e-8,1,100,1e30],np.float32),(len(b),d)))
            v.requires_grad_(True)
            y=bounded_residual(b,v,grid,level)
            y.sum().backward();assert torch.isfinite(v.grad).all()
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'coords.npy';np.save(path,y.detach().numpy());out=np.load(path)
            audit=audit_coordinates(base,out,grid,level)
            assert audit['ownership_violations']==0 and audit['finite']
            parent=numpy_owner(base,grid,2)
            child=numpy_owner(base,grid,3)
            np.testing.assert_array_equal(np.floor_divide(child,2),parent)
            # Output's containing parent must be its immutable ancestor.
            np.testing.assert_array_equal(numpy_owner(out,grid,2),parent)
            results.append(dict(dimensions=d,**audit,identity_bitwise=True,finite_gradients=True,
                adversarial_faces=True,export_reload=True,parent_child_identity=True))
        # Collocated overview addresses can separate using source features.
        net=TileResidual(8,d);x=torch.randn(32,8);bb=torch.zeros(32,d)
        assert torch.equal(net(x,bb,grid,0),bb)
        assert torch.equal(net(x,bb,grid,2),bb)
        net(x,bb,grid,2).sum().backward()
        assert net.net[-1].weight.grad.abs().sum()>0
    c=read(ROOT/'campaign.json')
    s=dict(id='fixture',argv=['python','x'],threads=4,memory_gib=1,disk_gib=0,seconds=60,gpu=False,is_fit=False)
    scheduler.validate(s,c)
    invalid={**s,'argv':['python','-m','experiments.tile_zoom_20261022.train']}
    try:scheduler.validate(invalid,c)
    except AssertionError:pass
    else:raise AssertionError('unmarked training admitted')
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);(root/'jobs/a').mkdir(parents=True)
        write(root/'jobs/a/receipt.json',dict(cpu_seconds=120*3600,gpu_stage_seconds=0))
        with patch.object(scheduler,'memory_available',return_value=200*1024**3),patch.object(scheduler.shutil,'disk_usage',return_value=type('D',(),dict(free=500*1024**3))()):
            assert scheduler.limits(s,c,root,[])=='remaining CPU core-hour budget'
            write(root/'jobs/a/receipt.json',dict(cpu_seconds=0,gpu_stage_seconds=8*3600))
            assert scheduler.limits({**s,'gpu':True},c,root,[])=='remaining GPU stage budget'
    write(ROOT/'reports/containment-scheduler-qualification-v1.json',dict(status='passed',
        decoder=bind(Path(__file__).with_name('tiles.py')),scheduler=bind(Path(scheduler.__file__)),
        witnesses=results,cpu_and_gpu_budget_exhaustion_rejected=True,fit_label_required=True,
        root_is_exact_branch=True,precision='FP64 convex interpolation to representable FP32 interior; FP32 export',
        completed_utc=now()))
    print('containment and scheduler qualification passed')

if __name__=='__main__':main()
