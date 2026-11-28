"""Balanced warmed update benchmarks; no new scientific growth maps."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,setup
from . import growth,growth_models as gm
import numpy as np
import sys,time,itertools,gc,math
REG=ROOT/'registrations/growth-balanced-cost-v1.json'
METHODS=['compact_where','dense_mask','compact_concat']


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-growth-balanced-cost-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),growth_source=bind(growth.__file__),step_source=bind(gm.__file__),observed='First FineWeb qualification reports384-update compact_where=.447s anddense_mask=.185s. Compact parameter/state bytes do not imply a speedup. That first-order timing also lacks a deliberatelybalanced warm measurement.',hypothesis='Extra conditional gathers/kernel launches may dominate small2D updates; a contiguous old+new gather can retain compact optimizer state with a different time/temporary-memory tradeoff. Distinguish this from first-use/warmup effects.',protocol='After initialgrowth andbalancedserving timing, benchmark eachdataset on the identical all-visible2Mold+65536new graph. Same128-eventwarm state, samplerRNG, Adamstates andschedule. Untimed16updates perimplementation warm kernels, then reset. Twelve256-update blocks use all six method orders twice. Each timed block includes actual incident-edge/negative sampling and optimizer update, followed by synchronization. Restore the identical warmstate/RNG before every method; compare output coordinates at2e-5 and old exactimmobility. No production map is replaced or rescored.',methods='Originalcompact_where versusdense_mask andone newcompact_concat implementation. compact_concat uses concat(oldconstant,newparameter)[pairs], with the identical loss/Adam update. It can trade full intermediate gradients/copies for fewer indexing kernels. Report actualparameter/gradient/optimizerbytes, sharedconstantbytes, allocatedGPUincrement/peak, pairedelapsed ratios and rawtimings. No claim that sparse storage alone reduces every category ofwork.',uncertainty='10000 descriptive paired-temporal-block bootstrap intervals for median update-time ratios. This is fixed-state serving/training instrumentation, not a new scientific fitseed replication or hardware-general benchmark. Record co-running jobs. Production fit receipts remain the actual original end-to-end cost.',forecast=dict(gpu_wall_each=240,threads=4,host_gib=12,new_disk_gib=.01,total_gpu_h_upper=.2),stopping='One warmed comparison and one concat implementation only. Numerical mismatch blocks that prototype claim. No kernel/optimizer/autotuning sweep and no new model selection.'))
    for ds in DATASETS:
        j=spec('29-growth-balanced-cost-'+ds,MODULE+'.growth_cost',['run',ds],threads=4,memory=12,seconds=240,disk=.003,gpu=True,fit=True,outputs=[ROOT/'reports'/f'growth-balanced-cost-{ds}.json'],card='P6',experiment='BDS-R2-growth-balanced-cost-v1',registration=REG,sources=[__file__,growth.__file__,gm.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')]);j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(j,[dict(path=str(ROOT/'reports/serving-balanced-latency-v1.json'),status='complete')])


def concat_step(new,old,opt,pair,a,b,step,horizon):
    import torch
    z=torch.cat((old,new))[pair];d=(z[:,0]-z[:,1]).square().sum(1).clamp_min(1e-12);q=(1/(1+a*d.pow(b))).clamp(1e-7,1-1e-7);loss=.5*(-torch.log(q[:512]).mean()-torch.log1p(-q[512:]).mean())
    for group in opt.param_groups:group['lr']=.02*.5*(1+math.cos(math.pi*step/horizon))
    opt.zero_grad(set_to_none=True);loss.backward()
    if not torch.isfinite(new.grad).all():raise FloatingPointError('gradient')
    opt.step();return loss.detach()


def run(ds):
    import torch,copy
    started=time.monotonic();setup();g,a,old,new,edges,weights,native=growth.load(ds);visible=torch.arange(len(new),device='cuda');data=growth.visible_data(edges,weights,len(old),visible);torch.manual_seed(2026102797);value=torch.nn.Parameter(new.clone());opt=torch.optim.Adam([value],lr=.02,foreach=False)
    for i in range(128):gm.step(value,old,opt,gm.sample(data,visible),native['a'],native['b'],i,growth.HORIZON)
    warmcoords=value.detach().clone();warmstate={k:v.detach().clone() for k,v in opt.state[value].items()};rngstate=torch.cuda.get_rng_state();del value,opt;gc.collect();torch.cuda.synchronize();before=[p.parent.name for p in (ROOT/'jobs').glob('*/state.json') if read(p)['status']=='running']
    def measure(method,count):
        baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats();dense=method=='dense_mask';value=torch.nn.Parameter(torch.cat((old,warmcoords)) if dense else warmcoords.clone());opt=torch.optim.Adam([value],lr=.02,foreach=False);state={}
        for key,v in warmstate.items():state[key]=torch.cat((torch.zeros_like(old),v)) if dense and key in ['exp_avg','exp_avg_sq'] else v.clone()
        opt.state[value]=state;torch.cuda.set_rng_state(rngstate);torch.cuda.synchronize();tick=time.perf_counter()
        for j in range(count):
            pair=gm.sample(data,visible)
            if method=='compact_concat':concat_step(value,old,opt,pair,native['a'],native['b'],128+j,growth.HORIZON)
            else:gm.step(value,old,opt,pair,native['a'],native['b'],128+j,growth.HORIZON,dense)
        torch.cuda.synchronize();elapsed=time.perf_counter()-tick;peak=torch.cuda.max_memory_allocated()-baseline
        if dense:assert torch.equal(value[:len(old)],old)
        out=(value[len(old):] if dense else value).detach().cpu().numpy().copy();finalrng=torch.cuda.get_rng_state().cpu().numpy().copy();sizes=dict(parameter_bytes=value.numel()*value.element_size(),gradient_bytes=value.grad.numel()*value.grad.element_size(),optimizer_bytes=sum(v.numel()*v.element_size() for v in state.values()),allocated_gpu_increment_peak_bytes=peak,shared_old_coordinate_bytes=old.numel()*old.element_size(),shared_incident_edge_bytes=edges.numel()*edges.element_size()+weights.numel()*weights.element_size());return elapsed,out,finalrng,sizes
    for method in METHODS:measure(method,16)
    timings=np.zeros((12,3));memory={};maxerror=0;orders=list(itertools.permutations(range(3)))*2;expected=None;expectedrng=None
    for block,order in enumerate(orders):
        for index in order:
            elapsed,coords,finalrng,sizes=measure(METHODS[index],256);timings[block,index]=elapsed;memory.setdefault(METHODS[index],[]).append(sizes)
            if expected is None:expected=coords.copy();expectedrng=finalrng.copy()
            error=float(np.max(np.abs(coords-expected)));maxerror=max(maxerror,error);assert error<2e-5,(ds,METHODS[index],error);np.testing.assert_array_equal(finalrng,expectedrng)
    ratio=timings/timings[:,1:2];rng=np.random.default_rng(20261027100);draw=rng.integers(12,size=(10000,12));boot=np.median(ratio[draw],axis=1);path=ROOT/'reports'/f'growth-balanced-cost-{ds}.npz';np.savez(path,timing_seconds=timings,method_order=np.asarray(orders),ratios_vs_dense=ratio)
    immutable(ROOT/'reports'/f'growth-balanced-cost-{ds}.json',dict(status='complete',experiment_id='BDS-R2-growth-balanced-cost-v1',registration=bind(REG),methods=METHODS,arrays=bind(path),median_256_update_seconds=np.median(timings,axis=0).tolist(),median_ratio_vs_dense=np.median(ratio,axis=0).tolist(),ratio_ci95=np.quantile(boot,[.025,.975],axis=0).tolist(),coordinate_max_error=maxerror,sampler_rng_endpoints_equal=True,old_exactly_unchanged=True,memory=memory,live_jobs_before=before,live_jobs_after=[p.parent.name for p in (ROOT/'jobs').glob('*/state.json') if read(p)['status']=='running'],production_maps_changed=False,scope='Warmed all-visible sampling+update cost for fixed paired events; excludes source loading, graph construction, qualification, serialization and scoring. Original production receipts retain those costs. Prototype numerical parity is qualified on these blocks, not a new full-horizon scientific fit.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
