"""Independent saved-model replay, ownership census and inference cost."""
from __future__ import annotations
import os
os.environ.setdefault('NVIDIA_TF32_OVERRIDE','0')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
import time
import numpy as np
from .common import *
from .sources import Source
from .project import coordinates,load_parent_network,array

def run(key,dataset):
    from basemap.run_controller import require_active_lease
    require_active_lease();start=time.monotonic()
    import torch
    from .tiles import TileResidual,numpy_owner
    from .features import features
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp);assert fit['status']=='complete'
    assert sha(fit['model_path'])==fit['model_sha256']
    binding=fit['binding'];head='levels' in fit['inference_roles']['dev_queries']
    source=Source(dataset);replay=[];latency={};owner_results={}
    if head:
        assert bind(binding['parent']['path'])==binding['parent']
        parent=read(binding['parent']['path']);base_net=load_parent_network(dataset,parent['model_path']).model
        state=torch.load(fit['model_path'],map_location='cuda',weights_only=False)
        sd=state['state_dict'];d=binding['dimension'];h=sd['net.0.weight'].shape[0];inp=sd['net.0.weight'].shape[1]-d-2
        arm=binding['arm'];feature_reuse=arm.startswith('reuse_');context=arm.removeprefix('reuse_')
        model=TileResidual(inp,d,h,conditioned=context!='unconditioned').cuda();model.load_state_dict(sd);model.eval()
        fm,fs=state.get('feature_mean'),state.get('feature_scale')
        if feature_reuse:assert fm.shape==fs.shape==(1536,) and torch.isfinite(fm).all() and (fs>=.001).all()
        levels=sorted(int(l) for l in fit['inference_roles']['dev_queries']['levels'] if int(l)>0)
        assert fit['actual_updates']==binding['updates']
        qual=read(ROOT/'reports/containment-scheduler-qualification-v1.json')
        assert binding['decoder_source']==qual['decoder']
        def forward(x,b,level):
            inputs=torch.cat((x,(features(base_net,x)-fm)/fs),dim=1) if feature_reuse else x
            return model(inputs,b,fit['grid'],level,context!='unconstrained')
    else:
        base_net=load_parent_network(dataset,fit['model_path']).model;model=base_net;levels=[0]
        def forward(x,b,level):return model(x)
    with torch.inference_mode():
        for role,rec in fit['inference_roles'].items():
            count=rec['rows'];rows,ids,_,ip=source.arrays(role)
            assert bind(ip)==rec['stable_ids_prefix_of']
            assert len(ids)>=count
            # Reproduce the exact export batch shape/order. The initial small
            # parent and flat controls exported in role order; residuals and
            # large projection bundles exported in physical source order.
            physical=head or bool(fit.get('parent_training_reused'))
            selected=np.argsort(rows[:count],kind='stable')[:8192] if physical else np.arange(min(count,8192))
            if fit.get('parent_training_reused') and role!='proj_8m':
                from experiments.benchmark_20261019.parametric_fit import content_sha
                old=read(binding['parent_fit']['path'])
                alias='train' if role=='train_2m' else role
                expected_order=old['inference_roles'][alias]['physical_source_read_order_sha256']
                assert content_sha(np.argsort(rows[:count],kind='stable'))==expected_order
            x=torch.from_numpy(source.vectors(role,selected,normalize=True)).cuda()
            b=None if not head else torch.from_numpy(np.array(coordinates(parent,role)[selected],copy=True)).cuda()
            for level in levels:
                expected=coordinates(fit,role,level)[selected]
                actual=forward(x,b,level).cpu().numpy()
                np.testing.assert_array_equal(actual,expected)
                replay.append(dict(role=role,level=level,rows=len(selected),saved_projection_bitwise_equal=True))
            if head:
                assert torch.equal(forward(x,b,0),b)
                assert rec['levels']['0']==parent['inference_roles'][role]['coordinates']
                base=coordinates(parent,role)[:count]
                owner=numpy_owner(base,fit['grid'],3)
                checks={}
                for level in levels:
                    coords=coordinates(fit,role,level)
                    assert len(coords)==count and np.isfinite(coords).all()
                    violations=0
                    for first in range(0,count,262144):
                        expected_owner=numpy_owner(base[first:first+262144],fit['grid'],level)
                        got=numpy_owner(coords[first:first+262144],fit['grid'],level)
                        violations+=int(np.any(got!=expected_owner,axis=1).sum())
                    if context!='unconstrained':assert violations==0
                    checks[str(level)]=dict(rows=count,ownership_violations=violations,
                        exported_ID_count=count,unique_IDs_bound_to_preflight=True,
                        root_artifact_identical=True)
                owner_results[role]=checks
        xx=torch.from_numpy(source.vectors('dev_queries',slice(0,4096),normalize=True)).cuda()
        bb=base_net(xx)
        def time_call(fn):
            for _ in range(5):fn()
            values=[]
            for _ in range(30):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record();fn();b.record();b.synchronize();values.append(a.elapsed_time(b))
            return dict(median_ms=float(np.median(values)),p95_ms=float(np.quantile(values,.95)),timings_ms=values)
        latency['parent']=time_call(lambda:base_net(xx))
        if head:
            # Deployment: the frozen feature backbone is evaluated once and
            # shared by root and residual. No source search or fitting here.
            def deploy(level):
                if feature_reuse:
                    h=features(base_net,xx);b=base_net.proj_out(base_net.up(h))
                    inputs=torch.cat((xx,(h-fm)/fs),dim=1)
                    return model(inputs,b,fit['grid'],level,context!='unconstrained')
                b=base_net(xx);return model(xx,b,fit['grid'],level,context!='unconstrained')
            for level in levels:
                latency[str(level)]=time_call(lambda:deploy(level))
                latency[str(level)]['parent_ratio']=latency[str(level)]['median_ms']/latency['parent']['median_ms']
    output=ROOT/'reports'/f'{key}-fit-review-v1.json'
    assert not output.exists()
    write(output,dict(status='passed',fit=bind(fp),replay=replay,ownership=owner_results,latency=latency,
        latency_contract=read(ROOT/'registrations/evaluation-v1.json')['latency'],
        new_output_parameters=sum(p.numel() for p in model.parameters()),
        frozen_parent_parameters=sum(p.numel() for p in base_net.parameters()) if head else 0,
        all_coordinate_files_rehashed=True,all_exported_rows_owner_checked=head,
        sealed_test_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    source.close();print('fit review passed',key,[(k,v.get('parent_ratio')) for k,v in latency.items()])

if __name__=='__main__':run(*sys.argv[1:])
