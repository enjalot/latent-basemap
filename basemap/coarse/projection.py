"""Materialize training targets and evaluate saved coarse request functions."""
from pathlib import Path
import time,io,subprocess,sys
import numpy as np
import torch
from .io import read,write,load,bind,checked
from .models import global_checkpoint,forward_global
from .measurement import coordinate_paths
from .packaging import CoarseMap
CHILD_PASS_FDS=()

def prepare_target(root,roster,spec):
    root=Path(root);ds=spec['dataset'];target=spec['target'];item=next(m for m in roster['maps'] if m['dataset']==ds and m['arm']==target);data=roster['data'][ds]
    out=root/'targets'/ds/'coarse';out.mkdir(parents=True,exist_ok=True);x=load(data['source_train']);path=out/'teacher-training.npy'
    if item['kind']=='global':
        model,_=global_checkpoint(checked(item['model']),spec.get('device','cpu'));y=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(x),item['dimension']))
        for start in range(0,len(x),65536):y[start:start+65536]=forward_global(model,x[start:start+65536],input_policy=item['input_policy'])
        y.flush();del y;y=load(path)
    elif 'train' in item['coordinates']:y=load(item['coordinates']['train']);np.save(path,y)
    else:
        t=item['training_target'];f=dict(np.load(t['frames']['path']));z=load(t['parent']);owner=load(t['owner'])
        y=(np.einsum('ni,nij->nj',np.asarray(z,np.float64),f['display_rotation'][owner],optimize=False)*f['display_scale'][owner,None]+f['display_translation'][owner]).astype(np.float32);np.save(path,y)
    center=np.asarray(y,np.float64).mean(0);scale=float(np.sqrt(np.mean(np.sum((np.asarray(y,np.float64)-center)**2,axis=1))))
    assert scale>0 and np.isfinite(y).all();normalized=((np.asarray(y,np.float64)-center)/scale).astype(np.float32);np.save(out/'normalized-training.npy',normalized)
    write(out/'manifest.json',dict(dataset=ds,target=target,dimension=item['dimension'],frame=dict(mean=center.tolist(),scale=scale),teacher_training=bind(path),normalized_training=bind(out/'normalized-training.npy'),support=len(y),source_training=data['source_train'],device=spec.get('device','cpu'),scope='Only2M A vectors/teacher labels determine the isotropic coordinate frame; no query labels or neighbor truth.'))

def project_fit(root,roster,spec):
    root=Path(root);ds,arm=spec['dataset'],spec['arm'];data=roster['data'][ds];model=root/'models'/ds/arm;fit=read(model/'fit.json');q=np.load(data['query_pack']['path'])
    modes=['none'] if fit['config']['mode']=='global' else ['hard','blend'];products={}
    for mode in modes:
        out=root/'coordinates'/ds/(arm+'__'+mode);out.mkdir(parents=True,exist_ok=True);m=CoarseMap(model/'package.pt','cuda','hard' if mode=='none' else mode);products[mode]={}
        for role,x in [('query',q['vectors']),('train',load(data['source_train'])),('reference',load(data['source_reference']))]:
            tick=time.monotonic();path=out/(role+'.npy');z=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(x),fit['config']['dimension']))
            for start in range(0,len(x),16384):z[start:start+16384]=m.place(x[start:start+16384])
            z.flush();del z;products[mode][role]=dict(**bind(path),seconds=time.monotonic()-tick)
        write(out/'manifest.json',dict(dataset=ds,arm=arm,routing=mode,package=fit['package'],coordinates=products[mode]))
        if mode=='hard' and spec.get('routing_diagnostics',False):
            from .routing import routing_exposure
            routing_exposure(m,[('query',q['vectors']),('train',load(data['source_train'])),('reference',load(data['source_reference']))],roster['panels'],root/'routing'/ds/arm)
        del m
    write(model/'projection.json',dict(dataset=ds,arm=arm,products=products))

def serve_fit(root,roster,spec):
    root=Path(root);ds,arm=spec['dataset'],spec['arm'];model=root/'models'/ds/arm;fit=read(model/'fit.json');data=roster['data'][ds];q=np.load(data['query_pack']['path']);base=np.arange(5632,5696);out=root/'serving'/ds/arm;out.mkdir(parents=True,exist_ok=True)
    modes=['none'] if fit['config']['mode']=='global' else ['hard','blend'];results={}
    for mode in modes:
        routing='hard' if mode=='none' else mode;m=CoarseMap(model/'package.pt','cuda',routing);expected=load(root/'coordinates'/ds/(arm+'__'+mode)/'query.npy')
        buffer=io.BytesIO();np.savez(buffer,x=q['vectors'][base]);cold=subprocess.run([sys.executable,'-m','basemap.coarse.packaging',str(model/'package.pt'),'cuda',routing],input=buffer.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=True,pass_fds=CHILD_PASS_FDS);cold=__import__('json').loads(cold.stdout)
        assert np.allclose(cold['coordinates'],expected[base],atol=1e-5,rtol=1e-6)
        for _ in range(3):m.place(q['vectors'][base[:1]]);m.place(q['vectors'][base])
        times={'singleton':[],'batch64':[]}
        for rep in range(5):
            torch.cuda.synchronize();tick=time.monotonic()
            for i in base:m.place(q['vectors'][i:i+1])
            torch.cuda.synchronize();times['singleton'].append((time.monotonic()-tick)/64);tick=time.monotonic();m.place(q['vectors'][base]);torch.cuda.synchronize();times['batch64'].append((time.monotonic()-tick)/64)
        errors=[];exact=True
        for ix in [base,base[::-1],np.array([5633,5632,5633])]+[np.array([i]) for i in base]:
            z=m.place(q['vectors'][ix]);e=expected[ix];errors.append(float(np.max(np.abs(z.astype(np.float64)-e))));exact=exact and np.array_equal(z,e);assert np.allclose(z,e,atol=1e-5,rtol=1e-6)
        results[mode]=dict(timings={k:dict(passes_seconds=v,median_seconds=float(np.median(v))) for k,v in times.items()},max_abs_replay_error=max(errors),replay_exact=exact,cold=cold,calibration_positions=base.tolist())
        del m
    write(out/'summary.json',dict(dataset=ds,arm=arm,package=bind(model/'package.pt'),package_bytes=(model/'package.pt').stat().st_size,canonical_input_bytes_per_point=768*4,modes=results,scope='Warm RTX5090 CUDA placement of canonical768 vectors. Three warmups/five passes/same64 calibration rows. Package excludes encoder/PCA and shared runtime. Isolated process denies all other /data or /data2 opens.'))
