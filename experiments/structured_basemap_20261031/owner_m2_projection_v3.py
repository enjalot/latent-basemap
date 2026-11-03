"""M2 independent singleton head graphs and immutable named-depth coordinates."""
from pathlib import Path
import sys
import time
import traceback
from .durable_common import bind,checked,read,write


class HeadGraph:
    def __init__(self,model,sigma,torch,batch=64):
        self.torch=torch;self.batch=batch;self.model=model
        self.h=torch.zeros((batch,16),device='cuda:0');self.yhat=torch.zeros((batch,2),device='cuda:0');self.root=torch.zeros((batch,2),device='cuda:0');self.codes=torch.zeros((batch,3),dtype=torch.int64,device='cuda:0');self.depth=torch.ones(batch,dtype=torch.int64,device='cuda:0');self.out=torch.empty((batch,2),device='cuda:0');self.sigma=torch.tensor(sigma,dtype=torch.float32,device='cuda:0')
        self.slots=torch.arange(24,device='cuda:0')[None,:];self.level_ids=torch.arange(3,device='cuda:0')[None,:];slots=self.slots;level_ids=self.level_ids
        def body():
            for i in range(batch):
                codes=self.codes[i:i+1];level=self.depth[i:i+1].clamp_min(1);bits=(level_ids==level[:,None]-1).to(torch.float32)
                if model.kind=='U':parts=(self.yhat[i:i+1],self.h[i:i+1],bits)
                else:
                    if model.kind=='C':context=torch.cat([model.tokens[j,codes[:,j]] for j in range(3)],dim=1)
                    else:
                        p1=1+codes[:,0];p2=17+16*codes[:,0]+codes[:,1];p3=273+256*codes[:,0]+16*codes[:,1]+codes[:,2];prefix=torch.where(level==1,p1,torch.where(level==2,p2,p3));idx=model.offsets[prefix,None]+slots;context=model.packed_context[idx.clamp_max(len(model.packed_context)-1)]
                    context=torch.where(slots<8*level[:,None],context,torch.zeros_like(context));parts=(self.yhat[i:i+1],self.h[i:i+1],context,bits)
                residual=model.core(torch.cat(parts,dim=1));scaled=self.sigma*residual;placed=self.root[i:i+1]+scaled
                self.out[i:i+1].copy_(torch.where((self.depth[i:i+1]>0)[:,None],placed,self.root[i:i+1]))
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream),torch.no_grad():
            for _ in range(3):body()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();self.graph=torch.cuda.CUDAGraph()
        with torch.no_grad(),torch.cuda.graph(self.graph):body()
        torch.cuda.synchronize()

    def __call__(self,h,yhat,root,codes,depth,np):
        n=len(h)
        if n>self.batch:raise ValueError('Canonical singleton graph block exceeded')
        for buffer,value in [(self.h,h),(self.yhat,yhat),(self.root,root),(self.codes,codes),(self.depth,depth)]:
            buffer.zero_();buffer[:n].copy_(self.torch.as_tensor(np.ascontiguousarray(value),device='cuda:0'))
        self.graph.replay();result=self.out[:n].cpu().numpy().copy()
        if not np.isfinite(result).all():raise FloatingPointError('Nonfinite M2 canonical head placement')
        return result


def run(spec,out,np,torch):
    from . import m2_components_v1 as components
    from .owner_r4_assets_v1 import save_array
    books=read(spec['books_result'])['result'];fit=read(spec['fit_result'])['result'];pilot=spec['operation']=='projection-cost'
    if not pilot and (fit['pilot'] or fit['successful_updates_each']!=spec['successful_updates']):raise ValueError('Complete selected production horizon required')
    def array(b):return np.load(checked(b),allow_pickle=False)
    active=array(books['registries']['RQ']['active']);sigma=books['statistics']['sigma'];models={};times={};parity={};coordinates={}
    names=['C','A','U'] if pilot else [f'{arm}-u{u}' for u in ([16384,65536] if spec['successful_updates']==65536 else [16384]) for arm in ('C','A','U')]
    roles=['train'] if pilot else ['train','reference','query','calibration']
    for name in names:
        arm=name.split('-')[0];begun=time.monotonic();model=components.ChartHead(2,torch.as_tensor(active),kind=arm)
        model.load_state_dict(torch.load(checked(fit['exports'][name]),map_location='cpu',weights_only=False)['model']);model=model.to('cuda:0').eval().requires_grad_(False);canonical=HeadGraph(model,sigma,torch);times[name]={'load_capture_seconds':time.monotonic()-begun};coordinates[name]={};parity[name]={}
        for role in roles:
            values={k:array(books['normalized'][role][k]) for k in ('h','yhat','root')};codes=array(books['routes']['RQ'][role]['codes']).astype(np.int64);paths=array(books['routes']['RQ'][role]['paths']);n=min(4096,len(codes)) if pilot else len(codes)
            output=np.lib.format.open_memmap(out/'retained'/f'{name}-{role}.npy',mode='w+',dtype=np.float32,shape=(n,3,2));begun=time.monotonic()
            for level in range(3):
                depth=np.where(active[paths[:n,level]],level+1,0).astype(np.int64)
                for first in range(0,n,64):
                    last=min(first+64,n);output[first:last,level]=canonical(*(values[k][first:last] for k in ('h','yhat','root')),codes[first:last],depth[first:last],np)
            torch.cuda.synchronize();elapsed=time.monotonic()-begun;times[name][role]=dict(rows=n,named_depth_placements=3*n,seconds=elapsed,seconds_per_named_depth=elapsed/(3*n))
            checks={}
            with torch.no_grad():
                for level in range(3):
                    for row in range(16):
                        expected=values['root'][row]
                        if active[paths[row,level]]:
                            expected=model(*(torch.as_tensor(values[k][row:row+1],device='cuda:0') for k in ('h','yhat','root')),torch.as_tensor(codes[row:row+1],device='cuda:0'),torch.tensor([level+1],device='cuda:0'),torch.tensor(sigma,dtype=torch.float32,device='cuda:0')).cpu().numpy()[0]
                        if not np.array_equal(expected,output[row,level]):
                            write(out/'mismatch.json',dict(name=name,role=role,row=row,level=level,expected=expected.tolist(),observed=output[row,level].tolist(),expected_bits=expected.view(np.int32).tolist(),observed_bits=output[row,level].view(np.int32).tolist(),sigma=sigma,active=bool(active[paths[row,level]]),codes=codes[row].tolist(),root=values['root'][row].tolist()))
                            raise ValueError('Head singleton graph differs from canonical eager '+name+'/'+role)
                    index=np.array([0,7,0,15]);depth=np.where(active[paths[index,level]],level+1,0).astype(np.int64)
                    result=canonical(*(values[k][index] for k in ('h','yhat','root')),codes[index],depth,np)
                    if not np.array_equal(result,output[index,level]):raise ValueError('Head mixed/repeated insertion differs')
                checks.update(eager_singleton_bits=True,mixed_duplicate_bits=True)
            output.flush();output._mmap.close();coordinates[name][role]=bind(out/'retained'/f'{name}-{role}.npy');parity[name][role]=checks
            write(out/'progress.json',dict(completed=list(coordinates),current=name,role=role,times=times))
        models[name]=fit['exports'][name];del model,canonical;torch.cuda.empty_cache()
    forecast=None
    if pilot:
        rate=max(times[name]['train']['seconds_per_named_depth'] for name in names);fixed=sum(times[name]['load_capture_seconds'] for name in names)*2
        forecast=dict(full65536=fixed+1.25*rate*2005120*3*6,short16384=fixed/2+1.25*rate*2005120*3*3,rate_seconds_per_named_depth=rate,headroom=1.25,roles='train1M,reference1M,query4096,calibration1024; all3depths;3heads x2savedendpoints forfull')
    return dict(scientific=spec['scientific'],fit=bind(spec['fit_result']),books=bind(spec['books_result']),pilot=pilot,coordinates=coordinates,models=models,times=times,parity=parity,forecast=forecast,scope='Independent FP32 singleton head arithmetic inside CUDAgraph64, eagerbitparity on designated samples. Coordinates stored for each actual active prefix depth, not per-reference requested-depth fallback: a query selectedview always uses its depth for every eligible reference. Inactive rawdepthslots contain root and cannot masquerade as activechart output. No retrievalquality or checkpoint selection.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=run(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
