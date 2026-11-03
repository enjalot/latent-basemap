"""Frozen H3/H4 density pair; canonical placement without retraining."""
from pathlib import Path
import mmap
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec,out,np,torch):
    from . import p1_components as components,p1_features_v2 as features
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    from .p1_pipeline_v1 import clamp_known_import_effects
    guard,_=clamp_known_import_effects()
    science=read(checked(spec['scientific']));source=read(spec['source_result'])['result']
    old=read(checked(science['existing_evidence_and_reuse']['projection']))['result']
    pair=science['selected_pair'];bindings=pair['candidate']['bindings_reported_by_completed_serving']
    def model(obj,binding,key='model'):
        state=torch.load(checked(binding),map_location='cpu',weights_only=False);obj.load_state_dict(state[key]);return obj.to('cuda:0').eval().requires_grad_(False)
    begun=time.monotonic()
    root=model(ResidualBottleneckMLP(768,1024,2,num_layers=3,neck_fraction=.75),pair['inherited_root'],'model_state_dict')
    code=model(components.Code(32,1729),bindings['code']);router=model(components.AffineRouter(32,16),bindings['router'])
    heads={name:model(components.LocalDecoder(name=='H3',16),pair[member]['bindings_reported_by_completed_serving']['head']) for name,member in [('H3','candidate'),('H4','control')]}
    loading=time.monotonic()-begun
    def emit(raw):
        y=features.model_block(root,raw,2);z=features.model_block(code,raw,32)
        with torch.no_grad():
            zd=torch.as_tensor(z,device='cuda:0');charts=components.canonical_projection(router,zd,batch_size=4096).argmax(-1)
            values={name:components.canonical_projection(head,zd,charts,batch_size=4096).cpu().numpy() for name,head in heads.items()}
        return dict(root=y,code=z,charts=charts.cpu().numpy().astype(np.int32),**values)
    pilot=spec['operation']=='projection-cost';n=8192 if pilot else 4000000
    reference=source['reference'];raw=np.load(checked(reference['canonical_parent']),mmap_mode='r',allow_pickle=False)
    expected={name:np.load(checked(old['coordinates']['reference_clean'][key]),mmap_mode='r',allow_pickle=False) for name,key in [('H3','H3-u81920'),('H4','H4-u81920'),('root','root2')]}
    expected['charts']=np.load(checked(science['existing_evidence_and_reuse']['R3_memberships_reported']['reference_clean']),mmap_mode='r',allow_pickle=False)
    outputs={k:np.lib.format.open_memmap(out/'retained'/(k+'.npy'),mode='w+',dtype=np.int32 if k=='charts' else np.float32,shape=(n,) if k=='charts' else (n,d)) for k,d in [('root',2),('code',32),('charts',1),('H3',2),('H4',2)]}
    times=[];started=time.monotonic()
    try:
        for first in range(0,n,4096):
            last=min(first+4096,n);t=time.monotonic();x=np.array(raw[first:last],copy=True);values=emit(x);torch.cuda.synchronize();times.append(time.monotonic()-t)
            for key,value in values.items():
                if not np.isfinite(value).all():raise ValueError('Nonfinite frozen density output')
                outputs[key][first:last]=value
                overlap=min(last,1000000)-first
                if overlap>0 and key in expected and not np.array_equal(value[:overlap],expected[key][first:first+overlap]):
                    raise ValueError('Canonical nested1M projection changed: '+key)
            if first%(4096*32)==0:
                raw._mmap.madvise(mmap.MADV_DONTNEED)
                for a in outputs.values():a.flush();a._mmap.madvise(mmap.MADV_DONTNEED)
                write(out/'progress.json',dict(rows=last,total=n,elapsed_seconds=time.monotonic()-started))
        for a in outputs.values():a.flush()
        # Same frozen point function under insertion/reordering, independent
        # of the reference tier and caller's physical batch size.
        indices=np.asarray([0,7,0,31]);reordered=emit(np.array(raw[indices],copy=True))
        for key,value in reordered.items():
            if not np.array_equal(value,outputs[key][indices]):raise ValueError('Mixed duplicate placement changed: '+key)
        if pilot:
            for i in range(16):
                singleton=emit(np.array(raw[i:i+1],copy=True))
                for key,value in singleton.items():
                    if not np.array_equal(value,outputs[key][i:i+1]):raise ValueError('Singleton placement changed: '+key)
    finally:
        raw._mmap.close()
        for a in expected.values():a._mmap.close()
        for a in outputs.values():a._mmap.close()
    files={key:bind(out/'retained'/(key+'.npy')) for key in outputs}
    forecast=loading+1.25*max(times)*((4000000+4095)//4096)+20
    return dict(scientific=spec['scientific'],source=bind(spec['source_result']),pilot=pilot,rows=n,reference=files,
                query=dict(H3=old['coordinates']['dev']['H3-u81920'],H4=old['coordinates']['dev']['H4-u81920'],root=old['coordinates']['dev']['root2'],charts=science['existing_evidence_and_reuse']['R3_memberships_reported']['dev']),
                model_bindings=dict(code=bindings['code'],router=bindings['router'],root=pair['inherited_root'],H3=bindings['head'],H4=pair['control']['bindings_reported_by_completed_serving']['head']),
                nested1M_recomputed_and_bit_equal_rows=min(n,1000000),mixed_duplicate_parity=True,singleton_parity=pilot,
                loading_seconds=loading,projection_seconds=sum(times),block_seconds=times if pilot else dict(min=min(times),max=max(times),mean=sum(times)/len(times),count=len(times)),full4M_forecast_seconds=forecast,
                scope='Same frozen native2D coordinates and top-one R3 membership at both densities; full overview retained. No inference-time source-neighbor lookup, reference fitting, rebalance, checkpoint selection or new relationship.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
