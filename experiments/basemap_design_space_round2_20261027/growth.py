"""Matched arrival structure and active-versus-dense resource qualification."""
from .common import *
from .jobs import enqueue,spec
from .substrate import DATASETS,setup
from . import growth_models as gm
import numpy as np
import sys,time
REG=ROOT/'registrations/growth-v1.json'
ARMS=['simultaneous','random_batches','coherent_batches']
HORIZON=81920

def register():
    from . import growth_scores
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-growth-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),models=bind(gm.__file__),evaluation=bind(growth_scores.__file__),arms=ARMS,
      hypothesis='Arrival age and geometric coherence change the hard-anchor quality/cost tradeoff even when original old rows are exactly immobile. Compact new-row optimizer state can reduce actual work versus dense masked updates.',
      training='Old2M native coordinates never become parameters in production. New65,536 coordinate parameters, Adam.02 noWD, cosine81,920 updates. Same512 weighted existing incident positive+512 uniform directed new-to-visible nonself negatives per update. Incident positive edges renormalized over currently visible rows. No old-old gradients; their constant loss omitted. Seed2026102797. No new data or graph edges.',
      arrivals='Simultaneous all visible throughout. Four batches of16,384 random or frozen-native-x coherent families, exposed at updates0/16384/32768/49152; common final all-visible block65536..81919. Previously arrived new rows may keep moving; original old2M are fixed. One arrival-order instance per rule, an idea test, not seed replication. Late cohorts have shorter exposure; per-batch profiles retain that intended mechanism.',
      qualification='Synthetic and real-data active versus dense masked Adam share identical paired events; report coordinate and loss differences, threshold2e-5 coordinates after128 updates, old coordinates exactly unchanged. Timing256 real updates afterwarmup with identical schedule; conservative safety2 forecast production under900seconds. Exact interrupted checkpoint restart tested. Dense full fit not necessary to establish compact-state byte count; speed claims only measured stage.',
      evaluation_profile='Frozen512 old and1024 new family queries against all2,065,536 references. Complete exact source/map ties, six budgets, zero/inverse tails, source excess, density and degree cohorts, all-old exactimmobility and new movement/collisions. Fitted-coordinate population; no pointwise heldout or confirmation claim.',
      primary='For each of three arms newB15 gain>.005 and oldB15 noninferiority>-.005 versusfrozen insertion, sixtests99.1667% family intervals per dataset. Old max displacement must be exactly0. NewB250/B2000 and zero tails alwaysreported; useful tight gain cannot hide broad harm. Compare random/coherent arrival descriptively withpaired99% intervals; no family-wide rejection.',
      stopping='Three fixed arrival rules, same overall horizon. No seed sweep or furtherqueryexpansion onthese fits. A failed broad-tail result motivates at mostone separatelyregistered change in objective/sampling, not more unchanged updates. No extensionoforiginaldeadline.',
      forecast=dict(qualification_gpu_seconds_each=240,fit_gpu_seconds_each=900,score_cpu_seconds_each=900,threads=4,score_threads=2,host_gib=12,new_disk_gib=.2,total_gpu_h_upper=2.45,total_cpu_h_upper=17)))
    for ds in DATASETS:
        out=ROOT/'reports'/f'growth-qualification-{ds}.json';j=spec('13-growth-qualify-'+ds,MODULE+'.growth',['qualify',ds],threads=4,memory=12,seconds=240,gpu=True,disk=.02,fit=True,outputs=[out],card='P6',experiment='BDS-R2-growth-v1',registration=REG,sources=[__file__,gm.__file__,growth_scores.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')]);j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(j,[dict(path=str(ROOT/'data'/ds/'growth.json'),status='complete')])

def load(ds):
    import torch
    folder=ROOT/'data'/ds;g=read(folder/'growth.json');a=read(checked(g['audit']));old=torch.as_tensor(np.load(checked(a['old_native'])),device='cuda');new=torch.as_tensor(np.load(checked(g['new_native'])),device='cuda');e=np.load(checked(a['edges']));edges=torch.as_tensor(np.column_stack((e['sources'],e['targets'])),device='cuda').long();w=torch.as_tensor(e['weights'],device='cuda');native=read(folder/'native.json');return g,a,old,new,edges,w,native

def visible_data(edges,weights,nold,visible):
    import torch
    active=torch.ones(nold+65536,device='cuda',dtype=torch.bool);active[nold:]=False;active[nold+visible]=True;mask=active[edges].all(1);keep=edges[mask];w=weights[mask];cdf=torch.cumsum(w.double(),0);cdf=(cdf/cdf[-1]).float();cdf[-1]=1
    return dict(edges=keep,cdf=cdf,old_count=nold,visible_sorted=torch.sort(visible).values)

def qualify(ds):
    import torch
    from experiments.basemap_design_space_20261027.scale_models import save_checkpoint,restore
    started=time.monotonic();setup();g,a,old,initial,edges,weights,native=load(ds);visible=torch.arange(len(initial),device='cuda');data=visible_data(edges,weights,len(old),visible);torch.manual_seed(2026102797);pairs=[gm.sample(data,visible) for _ in range(384)];outputs={};times={}
    for dense in [False,True]:
        value=torch.nn.Parameter(torch.cat((old,initial)).clone() if dense else initial.clone());opt=torch.optim.Adam([value],lr=.02,foreach=False);tick=time.monotonic()
        for step,pair in enumerate(pairs):gm.step(value,old,opt,pair,native['a'],native['b'],step,HORIZON,dense)
        torch.cuda.synchronize();times[str(dense)]=time.monotonic()-tick;outputs[str(dense)]=value.detach()[len(old):].clone() if dense else value.detach().clone()
        if dense:assert torch.equal(value[:len(old)],old)
    error=float((outputs['False']-outputs['True']).abs().max());assert error<2e-5,(ds,error)
    forecast=times['False']/384*HORIZON*2;assert forecast<840,(ds,forecast)
    # Restart uses explicit state dictionaries and RNG; no stochastic hidden loader.
    value=torch.nn.Parameter(initial.clone());opt=torch.optim.Adam([value],lr=.02,foreach=False)
    for i in range(8):gm.step(value,old,opt,pairs[i],native['a'],native['b'],i,HORIZON)
    checkpoint=dict(coords=value.detach().clone(),optimizer=__import__('copy').deepcopy(opt.state_dict()))
    for i in range(8,16):gm.step(value,old,opt,pairs[i],native['a'],native['b'],i,HORIZON)
    expected=value.detach().clone()
    with torch.no_grad():value.copy_(checkpoint['coords'])
    opt.load_state_dict(checkpoint['optimizer'])
    for i in range(8,16):gm.step(value,old,opt,pairs[i],native['a'],native['b'],i,HORIZON)
    assert torch.equal(value,expected)
    out=ROOT/'reports'/f'growth-qualification-{ds}.json';immutable(out,dict(status='complete',qualification_passed=True,experiment_id='BDS-R2-growth-v1',registration=bind(REG),active_dense_coordinate_max_error=error,old_exactly_unchanged=True,checkpoint_replay_exact=True,benchmark384_seconds=times,forecast_fit_safety2=forecast,optimizer_coordinate_row_ratio=len(initial)/(len(initial)+len(old)),elapsed_seconds=time.monotonic()-started,completed_utc=now()));admit(ds)

def admit(ds):
    from . import growth_scores
    for arm in ARMS:
        fit=ROOT/'fits'/f'growth-{ds}-{arm}'/'fit.json';common=dict(card='P6',experiment='BDS-R2-growth-v1',registration=REG,sources=[__file__,gm.__file__,growth_scores.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')])
        j=spec(f'14-growth-fit-{ds}-{arm}',MODULE+'.growth',['fit',ds,arm],threads=4,memory=12,seconds=900,gpu=True,disk=.015,fit=True,outputs=[fit],**common);j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(j,[dict(path=str(ROOT/'reports'/f'growth-qualification-{ds}.json'),status='complete')])
        enqueue(spec(f'15-growth-score-{ds}-{arm}',MODULE+'.growth_scores',['run',ds,arm],threads=2,memory=12,seconds=900,disk=.02,outputs=[ROOT/'scores'/f'growth-{ds}-{arm}.json'],**common),[dict(path=str(fit),status='complete')])

def fit(ds,arm):
    import torch
    started=time.monotonic();setup();g,a,old,initial,edges,weights,native=load(ds);orders=np.load(checked(g['arrival_orders']));order=np.arange(65536) if arm=='simultaneous' else orders['random_order' if arm=='random_batches' else 'coherent_order'];value=torch.nn.Parameter(initial.clone());opt=torch.optim.Adam([value],lr=.02,foreach=False);torch.manual_seed(2026102797);folder=ROOT/'fits'/f'growth-{ds}-{arm}';folder.mkdir(exist_ok=True);trace=[];saved={};start=0;phase_before=-1;losses=[]
    if (folder/'latest.pt').exists():
        c=torch.load(folder/'latest.pt',map_location='cuda',weights_only=False);value.data.copy_(c['coordinates']);opt.load_state_dict(c['optimizer']);torch.cuda.set_rng_state(c['rng'].cpu());start=c['step'];trace=c['trace']
    for step in range(start,HORIZON):
        phase=min(step//16384,3);count=65536 if arm=='simultaneous' else (phase+1)*16384
        if phase!=phase_before:visible=torch.as_tensor(order[:count],device='cuda');data=visible_data(edges,weights,len(old),visible);phase_before=phase
        pair=gm.sample(data,visible);losses.append(gm.step(value,old,opt,pair,native['a'],native['b'],step,HORIZON))
        if (step+1)%4096==0:
            trace.append(dict(step=step+1,visible=count,incident_edges=len(data['edges']),mean_loss=float(torch.stack(losses).mean().cpu())));losses=[]
            tmp=folder/'latest.tmp';torch.save(dict(coordinates=value.detach(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),step=step+1,trace=trace),tmp);os.replace(tmp,folder/'latest.pt');write(folder/'progress.json',dict(step=step+1,updated_utc=now()))
        if (step+1)%16384==0:
            p=folder/f'new-{step+1}.npy';np.save(p,value.detach().cpu().numpy());saved[str(step+1)]=bind(p)
    checked(a['old_native']);assert torch.equal(old,torch.as_tensor(np.load(checked(a['old_native'])),device='cuda'))
    immutable(folder/'fit.json',dict(status='complete',experiment_id='BDS-R2-growth-v1',registration=bind(REG),dataset=ds,arm=arm,old_native=a['old_native'],new_coordinates=saved[str(HORIZON)],checkpoints=saved,trace=trace,updates=HORIZON,pair_events=HORIZON*1024,old_max_movement=0,trainable_coordinate_rows=65536,optimizer_state_bytes=sum(v.numel()*v.element_size() for s in opt.state.values() for v in s.values() if isinstance(v,torch.Tensor)),elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
