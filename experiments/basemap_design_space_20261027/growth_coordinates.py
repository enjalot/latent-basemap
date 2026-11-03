"""Old-only coordinate map, frozen insertion and matched anchored arrival updates."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import math
import numpy as np

PREPREG=ROOT/'registrations/growth-coordinate-preparation-v1.json'
PREP=ROOT/'reports/growth-coordinate-preparation-v1.json'
QUAL=ROOT/'reports/growth-coordinate-qualification-v1.json'
REG=ROOT/'registrations/growth-coordinate-screen-v1.json'
OUT=ROOT/'reports/growth-coordinate-screen-v1.json'
ARMS=['global','hard','soft']


def register_prepare():
    from experiments.benchmark_20261019 import metrics,truth
    from . import scale_models
    v=read(ROOT/'registrations/p1-useful-detail-full-support-v1.json');base=read(checked(v['base']))
    immutable(PREPREG,dict(status='registered',experiment_id='BDS-P6-coordinate-preparation-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),checkpoint_adapter=bind(scale_models.__file__),metric=bind(metrics.__file__),truth_source=bind(truth.__file__),
        substrate=bind(ROOT/'reports/pilot-substrate-v1.json'),roles=bind(ROOT/'reports/data-roles-v1.json'),
        locality=bind(ROOT/'reports/growth-affected-sets-v1.json'),parent_stable_ids=bind(base['roles']['train']['ids']),
        hypothesis='With an actual old-only coordinate map, quantify new-record fidelity versus old-record movement under frozen insertion, global replay, hard old anchors and soft affected-coordinate updates.',
        old_baseline='Use the family-closed131075 old rows only. Fit PCA2 on65536 fixed old rows in normalized original768D space, canonical signs, center by training mean and scale training p95 radius to10. Optimize free coordinates for16384 native-kernel updates using only existing old-old source edges and old-only negatives. No inherited2M coordinates or new rows enter old fit/calibration/sampler.',
        frozen_insertion='For each arriving row, weighted average of its old-neighbor coordinates using existing induced source-edge weights; if no old neighbor, use the old-only PCA projection. Report this fallback cohort. This is source-aware coordinate interpolation, not a learned projector.',
        arrival='All131076 new rows, same family-closed identities for every arm. Existing full pilot source graph only. Source locality audit shows every chart touched and91.46% of old rows reached within two hops; no selective-work saving is assumed.',
        controls=dict(global_replay='All old/new coordinates may move; all source edges and uniform negatives retained.',
            hard='Every old coordinate exactly fixed; update new coordinates only.',
            soft='Only new and two-hop affected old rows can move.4096 fixed evenly spaced old anchors get MSE displacement penalty1.0 after division by old-map p95 radius;128 anchor draws per step. Other old coordinates are fixed.',
            work='Identical full-graph positive/negative draws and forward arithmetic for all arms, including cross-boundary constraints. Gradient masks change permitted motion, not the counted work. This first comparison studies the movement/fidelity frontier; it cannot claim sparse solver speedup.'),
        objective='Nativea1.9328083975541204,b.7904949734010681 BCE;512 weighted existing positive edges plus512 uniform nonself negative pairs per update. Adam lr.02, no weight decay, cosine16384 horizon. Fresh optimizer at arrival in all arms, checkpoints8192/16384. No momentum inherited from old fit.',
        evaluation='Freeze128 evenly spaced old and128 new coordinate audit queries before fitting; all262151 pilot rows eligible as references, excluding self. OriginalFP32 source top15 truth and six budgets; old/new and source-density/old-isolate/fallback cohorts. Fitted coordinate study, not unseen projection or historical arrival time.',
        old_audit='Also score128 old queries against old-only references for the old baseline. This reference population differs from after-arrival profiles and is never subtracted as a matched quality effect.',
        forecast=dict(preparation_cpu_wall_seconds=1200,threads=4,host_gib=10,new_storage_gib=.45,qualification_gpu_hard_seconds=180)))
    sources=[__file__,scale_models.__file__,metrics.__file__,truth.__file__,Path(__file__).with_name('common.py')]
    enqueue(spec('growth-coordinate-prepare-v1',MODULE+'.growth_coordinates',['prepare'],threads=4,memory=10,seconds=1200,disk=.45,
        outputs=[PREP],card='P6',experiment='BDS-P6-coordinate-preparation-v1',registration=PREPREG,sources=sources))
    job=spec('growth-coordinate-qualify-v1',MODULE+'.growth_coordinates',['qualify'],threads=4,memory=6,seconds=180,gpu=True,disk=.02,
        outputs=[QUAL],card='P6',experiment='BDS-P6-coordinate-preparation-v1',registration=PREPREG,sources=sources)
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,dependencies=[dict(path=str(PREP),status='complete')])


def pair_schedule(src,dst,weight,eligible,seed):
    rng=np.random.default_rng(seed);n=len(eligible);cdf=np.cumsum(weight,dtype=np.float64);cdf/=cdf[-1]
    result=np.empty((16384,1024,2),np.int32)
    for step in range(16384):
        edge=np.searchsorted(cdf,rng.random(512));left=rng.integers(n,size=512);right=rng.integers(n-1,size=512);right+=right>=left
        result[step,:512,0]=src[edge];result[step,:512,1]=dst[edge]
        result[step,512:,0]=eligible[left];result[step,512:,1]=eligible[right]
    assert np.all(result[:,:,0]!=result[:,:,1]);return result


def prepare():
    from scipy.linalg import eigh
    from scipy.sparse import csr_matrix
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019 import truth
    started=time.monotonic();r=read(PREPREG);checked(r['source']);p=read(checked(r['substrate']));roles=read(checked(r['roles']))
    local=read(checked(r['locality']));route=np.load(checked(local['artifacts']));old=route['old_pilot_positions'];new=route['new_pilot_positions']
    fit=np.load(checked(roles['arrays']['fit.parent_positions']));ids=np.load(checked(r['parent_stable_ids']))[fit]
    identity=np.load(checked(roles['arrays']['parent_train.components']))[fit];x=np.load(checked(p['arrays']['fit.vectors.f32']),mmap_mode='r')
    assert len(old)==131075 and len(new)==131076 and len(np.intersect1d(identity[old],identity[new]))==0
    oldmask=np.zeros(len(x),bool);oldmask[old]=True;sample=old[np.linspace(0,len(old)-1,65536,dtype=np.int64)]
    folder=ROOT/'data/growth-coordinate-v1';folder.mkdir(exist_ok=False);artifacts={}
    with threadpool_limits(limits=4):
        train=np.asarray(x[sample],np.float64);mean=train.mean(0);center=train-mean;cov=center.T@center/len(train)
        eig,basis=eigh(cov,subset_by_index=[766,767]);basis=basis[:,::-1];basis*=np.sign(basis[np.argmax(np.abs(basis),axis=0),np.arange(2)])
        projected=(np.asarray(x,np.float64)-mean)@basis;radius=float(np.quantile(np.linalg.norm(projected[sample],axis=1),.95));scale=10/radius
        initial=(projected*scale).astype(np.float32);np.savez(folder/'old-pca.npz',mean=mean,basis=basis,scale=scale,training_pilot_positions=sample)
        with np.load(checked(p['arrays']['fuzzy_edges'])) as e:src=e['sources'];dst=e['targets'];weight=e['weights']
        oe=oldmask[src]&oldmask[dst];olddegree=np.bincount(src[oe],minlength=len(x));degree=np.bincount(src,minlength=len(x))
        touched=~oldmask.copy()
        for _ in range(2):touched[dst[touched[src]]]=True
        cross=(~oldmask[src])&oldmask[dst];w=csr_matrix((weight[cross],(src[cross],dst[cross])),shape=(len(x),len(x)))
        counts=np.asarray(w.sum(1)).ravel();fallback=(~oldmask)&(counts==0)
        from scipy.sparse import save_npz
        save_npz(folder/'insertion-weights.npz',w)
        oldpairs=pair_schedule(src[oe],dst[oe],weight[oe],old,2026102762)
        assert np.all(oldmask[oldpairs]);arrivalpairs=pair_schedule(src,dst,weight,np.arange(len(x)),2026102763)
        anchors=old[np.linspace(0,len(old)-1,4096,dtype=np.int64)];rng=np.random.default_rng(2026102764)
        anchor_draws=anchors[rng.integers(len(anchors),size=(16384,128))].astype(np.int32)
        qp=np.r_[old[np.linspace(0,len(old)-1,128,dtype=np.int64)],new[np.linspace(0,len(new)-1,128,dtype=np.int64)]]
        tr=truth.build_truth(x[qp],x,ids[qp],ids,'cosine');truth.save_truth(tr,folder/'truth-full')
        oldtr=truth.build_truth(x[qp[:128]],x[old],ids[qp[:128]],ids[old],'cosine');truth.save_truth(oldtr,folder/'truth-old')
    values=dict(initial=initial,old=old,new=new,oldmask=oldmask,affected=touched,old_degree=olddegree,degree=degree,fallback=fallback,
        insertion_mass=counts,old_pairs=oldpairs,arrival_pairs=arrivalpairs,anchor_draws=anchor_draws,anchors=anchors,
        query_positions=qp,ids=ids,identity_components=identity)
    for name,a in values.items():path=folder/(name+'.npy');np.save(path,a);artifacts[name]=bind(path)
    immutable(PREP,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(PREPREG),artifacts=artifacts,
        pca=bind(folder/'old-pca.npz'),insertion_weights=bind(folder/'insertion-weights.npz'),
        truth_full=bind(folder/'truth-full/truth.json'),truth_old=bind(folder/'truth-old/truth.json'),
        old_rows=len(old),new_rows=len(new),old_isolates=int(np.sum(olddegree[old]==0)),full_isolates=int(np.sum(degree==0)),
        insertion_fallback_rows=int(fallback.sum()),affected_old_rows=int(np.sum(touched&oldmask)),
        raw_old_pca_p95_radius=radius,initial_old_pca_calibration_radius=10.,exact_old_only_source_calibration=True,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def load_data(phase):
    import torch
    p=read(PREP);a=p['artifacts'];data={}
    for k in ['oldmask','affected','anchor_draws','anchors','initial']:
        v=np.load(checked(a[k]));data[k]=torch.from_numpy(v.astype(np.int64) if k in ['anchor_draws','anchors'] else v).cuda()
    data['pairs']=torch.from_numpy(np.load(checked(a['old_pairs' if phase=='old' else 'arrival_pairs'])).astype(np.int64)).cuda()
    return p,data


def step(coords,opt,data,i,arm,origin,radius):
    import torch
    z=coords[data['pairs'][i]];d2=(z[:,0]-z[:,1]).square().sum(1)
    q=1/(1+1.9328083975541204*d2.clamp_min(1e-12).pow(.7904949734010681))
    loss=(-torch.log(q[:512].clamp_min(1e-7)).mean()-torch.log((1-q[512:]).clamp_min(1e-7)).mean())*.5
    anchor=((coords[data['anchor_draws'][i]]-origin[data['anchor_draws'][i]])/radius).square().mean()
    total=loss+anchor if arm=='soft' else loss
    if not torch.isfinite(total):raise FloatingPointError(arm)
    for group in opt.param_groups:group['lr']=.02*.5*(1+math.cos(math.pi*i/16384))
    opt.zero_grad(set_to_none=True);total.backward()
    active=data['oldmask'] if arm=='old' else ~data['oldmask'] if arm=='hard' else data['affected'] if arm=='soft' else torch.ones_like(data['oldmask'])
    coords.grad.mul_(active[:,None]);norm=torch.nn.utils.clip_grad_norm_([coords],float('inf'),error_if_nonfinite=True);opt.step()
    return torch.stack((loss.detach(),anchor.detach(),norm.detach()))


def qualify():
    import torch
    from .scale_models import setup
    started=time.monotonic();r=read(PREPREG);checked(r['source']);setup();p,data=load_data('arrival');results={}
    for arm in ['old',*ARMS]:
        if arm=='old':data['pairs']=torch.from_numpy(np.load(checked(p['artifacts']['old_pairs'])).astype(np.int64)).cuda()
        else:data['pairs']=torch.from_numpy(np.load(checked(p['artifacts']['arrival_pairs'])).astype(np.int64)).cuda()
        origin=data['initial'].clone();coords=torch.nn.Parameter(origin.clone());opt=torch.optim.Adam([coords],lr=.02,foreach=False);tick=time.monotonic();checkpoint=None
        for i in range(256):
            step(coords,opt,data,i,arm,origin,10.)
            if i==127:
                import copy
                checkpoint=(coords.detach().clone(),copy.deepcopy(opt.state_dict()))
        torch.cuda.synchronize();seconds=time.monotonic()-tick
        other=torch.nn.Parameter(checkpoint[0].clone());o=torch.optim.Adam([other],lr=.02,foreach=False);o.load_state_dict(checkpoint[1])
        for i in range(128,256):step(other,o,data,i,arm,origin,10.)
        assert torch.equal(coords,other)
        fixed=~data['oldmask'] if arm=='old' else data['oldmask'] if arm=='hard' else ~data['affected'] if arm=='soft' else None
        if fixed is not None:assert torch.equal(coords[fixed],origin[fixed])
        results[arm]=dict(exact_optimizer_restart=True,exact_fixed_coordinates=fixed is not None,updates256_seconds=seconds,forecast16384_seconds=seconds*128+60)
        del coords,opt,other,o;torch.cuda.empty_cache()
    immutable(QUAL,dict(status='complete',experiment_id='BDS-P6-coordinate-qualification-v1',registration=bind(PREPREG),preparation=bind(PREP),
        qualification_passed=True,arms=results,no_quality_outcomes=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def register_screen():
    from experiments.benchmark_20261019 import metrics,truth,density_curve_score_v4
    from experiments.openalex_scale48_20261024 import recall_budget_core
    from . import scale_models,code_learning_screen
    q=read(QUAL);assert q['qualification_passed'];assert all(v['forecast16384_seconds']<300 for v in q['arms'].values())
    immutable(REG,{**read(PREPREG),'experiment_id':'BDS-P6-coordinate-screen-v1','created_utc':now(),'preparation':bind(PREP),'qualification':bind(QUAL),
        'primary':'Final hard/soft/global minus frozen insertion new-record B15 gain>.005 with old-record B15 loss no worse than.005 and old p95 native drift<=.05 times old-map p95 radius. Six quality comparisons use99.166667% family intervals; movement allowance deterministic on fitted old population. Report profiles even if frontier gate fails.',
        'stopping':'One old-only fit plus three matched arrival fits at common8192/16384 checkpoints. No anchor-strength or arrival-order sweep. No useful speedup claim from masking dense optimizer gradients.',
        'forecast':dict(per_fit_gpu_hard_seconds=300,per_score_cpu_seconds=450,report_seconds=240,new_storage_gib=.2)})
    sources=[__file__,scale_models.__file__,code_learning_screen.__file__,metrics.__file__,truth.__file__,density_curve_score_v4.__file__,recall_budget_core.__file__,Path(__file__).with_name('common.py')]
    oldout=ROOT/'fits/growth-coordinate-old-v1/fit.json';insert=ROOT/'reports/growth-frozen-insertion-v1.json'
    job=spec('growth-coordinate-old-v1',MODULE+'.growth_coordinates',['fit','old'],threads=4,memory=6,seconds=300,gpu=True,disk=.04,fit=True,
        outputs=[oldout],card='P6',experiment='BDS-P6-coordinate-screen-v1',registration=REG,sources=sources)
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job)
    enqueue(spec('growth-frozen-insertion-v1',MODULE+'.growth_coordinates',['insert'],threads=2,memory=4,seconds=180,disk=.02,
        outputs=[insert],card='P6',experiment='BDS-P6-coordinate-screen-v1',registration=REG,sources=sources),dependencies=[dict(path=str(oldout),status='complete')])
    for arm in ARMS:
        fitout=ROOT/'fits'/f'growth-coordinate-{arm}-v1'/'fit.json'
        job=spec(f'growth-coordinate-fit-{arm}-v1',MODULE+'.growth_coordinates',['fit',arm],threads=4,memory=6,seconds=300,gpu=True,disk=.04,fit=True,
            outputs=[fitout],card='P6',experiment='BDS-P6-coordinate-screen-v1',registration=REG,sources=sources)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,dependencies=[dict(path=str(insert),status='complete')])
    for arm in ['old','frozen',*ARMS]:
        dependency=insert if arm=='frozen' else ROOT/'fits'/f'growth-coordinate-{arm}-v1'/'fit.json'
        enqueue(spec(f'growth-coordinate-score-{arm}-v1',MODULE+'.growth_coordinates',['score',arm],threads=2,memory=6,seconds=450,disk=.02,
            outputs=[ROOT/'scores/growth-coordinate-v1'/arm/'summary.json'],card='P6',experiment='BDS-P6-coordinate-screen-v1',registration=REG,sources=sources),dependencies=[dict(path=str(dependency),status='complete'),dict(path=str(insert),status='complete')])
    enqueue(spec('growth-coordinate-report-v1',MODULE+'.growth_coordinates',['report'],threads=2,memory=4,seconds=240,disk=.02,
        outputs=[OUT],card='P6',experiment='BDS-P6-coordinate-screen-v1',registration=REG,sources=sources),dependencies=[dict(path=str(ROOT/'scores/growth-coordinate-v1'/a/'summary.json'),status='complete') for a in ['old','frozen',*ARMS]])


def fit(arm):
    import torch
    from .scale_models import setup
    started=time.monotonic();r=read(REG);checked(r['source']);setup();p,data=load_data('old' if arm=='old' else 'arrival')
    if arm=='old':origin=data['initial'].clone();radius=10.
    else:
        frozen=read(ROOT/'reports/growth-frozen-insertion-v1.json');origin=torch.from_numpy(np.load(checked(frozen['coordinates']))).cuda();radius=frozen['old_map_p95_radius']
    coords=torch.nn.Parameter(origin.clone());opt=torch.optim.Adam([coords],lr=.02,foreach=False)
    folder=ROOT/'fits'/f'growth-coordinate-{arm}-v1';folder.mkdir(exist_ok=True);start=0
    if (folder/'latest.pt').exists():
        state=torch.load(folder/'latest.pt',map_location='cuda',weights_only=False);coords.data.copy_(state['coordinates']);opt.load_state_dict(state['optimizer']);start=state['next_step']
    block=[];trace=[];maps={};tick=time.monotonic()
    for i in range(start,16384):
        block.append(step(coords,opt,data,i,arm,origin,radius))
        if (i+1)%1024==0:
            trace.append(dict(updates=i+1,mean_loss_anchor_gradient=torch.stack(block).mean(0).cpu().tolist()));block=[]
            temp=folder/'latest.tmp';torch.save(dict(coordinates=coords.detach(),optimizer=opt.state_dict(),next_step=i+1),temp);os.replace(temp,folder/'latest.pt')
            write(folder/f'trace-through-{i+1}.json',trace)
            if i+1 in [8192,16384]:np.save(folder/f'coordinates-{i+1}.npy',coords.detach().cpu().numpy())
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick
    for u in [8192,16384]:maps[str(u)]=bind(folder/f'coordinates-{u}.npy')
    fixed=~data['oldmask'] if arm=='old' else data['oldmask'] if arm=='hard' else ~data['affected'] if arm=='soft' else None
    if fixed is not None:assert torch.equal(coords[fixed],origin[fixed])
    immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,maps=maps,
        trace=trace,fit_seconds=fit_seconds,successful_updates=16384,pair_events=16384*1024,
        pair_schedule=p['artifacts']['old_pairs' if arm=='old' else 'arrival_pairs'],exact_fixed_coordinate_check=fixed is not None,
        movement_radius=radius,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def insert():
    from scipy.sparse import load_npz
    started=time.monotonic();r=read(REG);p=read(PREP);a=p['artifacts'];f=read(ROOT/'fits/growth-coordinate-old-v1/fit.json')
    old=np.load(checked(a['old']));new=np.load(checked(a['new']));oldmask=np.load(checked(a['oldmask']));fallback=np.load(checked(a['fallback']))
    base=np.load(checked(f['maps']['16384']));weights=load_npz(checked(p['insertion_weights']));mass=np.load(checked(a['insertion_mass']))
    target=weights@base;has=(~oldmask)&(~fallback);target[has]/=mass[has,None]
    frozen=np.load(checked(a['initial'])).copy();frozen[old]=base[old];frozen[has]=target[has]
    np.testing.assert_array_equal(frozen[old],base[old]);center=np.median(base[old],axis=0);radius=float(np.quantile(np.linalg.norm(base[old]-center,axis=1),.95))
    path=ROOT/'fits/growth-frozen-insertion-v1.npy';np.save(path,frozen)
    immutable(ROOT/'reports/growth-frozen-insertion-v1.json',dict(status='complete',registration=bind(REG),old_fit=bind(ROOT/'fits/growth-coordinate-old-v1/fit.json'),
        coordinates=bind(path),fallback_rows=int(fallback.sum()),old_map_center=center.tolist(),old_map_p95_radius=radius,
        exact_old_immobility=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score(arm):
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from .code_learning_screen import interval
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_scale48_20261024 import recall_budget_core
    started=time.monotonic();r=read(REG);p=read(PREP);a={k:np.load(checked(v)) for k,v in p['artifacts'].items() if k not in ['old_pairs','arrival_pairs','anchor_draws']}
    pilot=read(checked(r['substrate']));x=np.load(checked(pilot['arrays']['fit.vectors.f32']),mmap_mode='r');ids=a['ids'];qp=a['query_positions']
    frozen=read(ROOT/'reports/growth-frozen-insertion-v1.json');baseline=np.load(checked(frozen['coordinates']));oldmap=read(ROOT/'fits/growth-coordinate-old-v1/fit.json')
    if arm=='old':maps=oldmap['maps'];reference_positions=a['old'];qp=qp[:128];tmeta,ta=_load_truth_panel(checked(p['truth_old']).parent)
    else:
        maps={'16384':frozen['coordinates']} if arm=='frozen' else read(ROOT/'fits'/f'growth-coordinate-{arm}-v1'/'fit.json')['maps']
        reference_positions=np.arange(len(x));tmeta,ta=_load_truth_panel(checked(p['truth_full']).parent)
    t={**tmeta,**ta};groups=a['identity_components'][qp];folder=ROOT/'scores/growth-coordinate-v1'/arm;folder.mkdir(parents=True,exist_ok=True);scores={}
    density_threshold=np.quantile(ta['cutoff'],[.25,.75]);density=np.digitize(ta['cutoff'],density_threshold)
    e=np.load(checked(pilot['arrays']['fuzzy_edges']));edge_population=np.arange(len(e['sources']))
    if arm=='old':edge_population=edge_population[a['oldmask'][e['sources']]&a['oldmask'][e['targets']]]
    edge_indices=edge_population[np.linspace(0,len(edge_population)-1,min(16384,len(edge_population)),dtype=np.int64)]
    with threadpool_limits(limits=2):
        for update,binding in maps.items():
            z=np.load(checked(binding));q=z[qp];refs=z[reference_positions]
            result=metrics.score_exact(q,refs,ids[qp],ids[reference_positions],t,scaled_fractions=(.0001,.001,.01),query_source=x[qp],reference_source=x[reference_positions],source_metric='cosine')
            inverse=recall_budget_core.inverse(result);path=folder/f'{update}.npz';np.savez(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)},**{'inverse-'+k:v for k,v in inverse.items() if isinstance(v,np.ndarray)})
            rho=float(spearmanr(ta['cutoff'],np.sqrt(result['map_top15_distance_squared'][:,-1])).statistic)
            movement=np.linalg.norm(z-baseline,axis=1);old=a['old'];new=a['new'];anchor=a['anchors']
            cohorts={'old':a['oldmask'][qp],'new':~a['oldmask'][qp],'old_isolate':a['oldmask'][qp]&(a['old_degree'][qp]==0),
                'new_fallback':a['fallback'][qp],**{f'source_density_{k}':density==k for k in [0,1,2]}}
            record=dict(arrays=bind(path),means=result['recall'].mean(0).tolist(),zero_fraction=(result['recall']==0).mean(0).tolist(),
                intervals=interval(result['recall'],groups),coverage_mean=float(result['coverage'].mean()),inverse=recall_budget_core.describe(inverse),
                source_excess=metrics._distance_excess_summary(result['top15_source_distance_excess']),
                density=dict(source_map_k15_radius_spearman=rho if np.isfinite(rho) else None,exact_reference_collisions=len(refs)-len(np.unique(refs,axis=0))),
                cohorts={k:dict(rows=int(mask.sum()),recall=interval(result['recall'][mask],groups[mask]),zero_fraction=(result['recall'][mask]==0).mean(0).tolist()) for k,mask in cohorts.items() if np.any(mask)},
                native_frame_movement={k:np.quantile(movement[v],[.5,.95,.99,1]).tolist() for k,v in [('old',old),('new',new),('anchors',anchor)]},
                movement_reference='Frozen insertion, same full support. Old-only prefix maps have separate population.',
                source_edge_distance_quantiles=np.quantile(np.linalg.norm(z[e['sources'][edge_indices]]-z[e['targets'][edge_indices]],axis=1),[.1,.5,.9,.99]).tolist())
            if arm=='hard':assert np.max(movement[old])==0
            scores[update]=record
    immutable(folder/'summary.json',dict(status='complete',registration=bind(REG),arm=arm,scores=scores,
        query_rows=len(qp),reference_rows=len(reference_positions),source_density_cutoff_thresholds=density_threshold.tolist(),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def report():
    from .code_learning_screen import interval
    r=read(REG);p=read(PREP);a=p['artifacts'];qp=np.load(checked(a['query_positions']));groups=np.load(checked(a['identity_components']))[qp]
    old=np.load(checked(a['oldmask']))[qp];summaries={arm:read(ROOT/'scores/growth-coordinate-v1'/arm/'summary.json') for arm in ['old','frozen',*ARMS]}
    baseline=np.load(checked(summaries['frozen']['scores']['16384']['arrays']));contrasts={};decisions={};turnover={}
    radius=read(ROOT/'reports/growth-frozen-insertion-v1.json')['old_map_p95_radius']
    for arm in ARMS:
        for step,s in summaries[arm]['scores'].items():
            result=np.load(checked(s['arrays']));key=f'{arm}-{step}';delta=result['recall']-baseline['recall'];contrasts[key]={}
            for label,mask in [('old',old),('new',~old)]:
                contrasts[key][label]=interval(delta[mask],groups[mask],.05/6)
                top=result['map_top15_reference_ids'][mask];previous=baseline['map_top15_reference_ids'][mask]
                value=np.array([1-len(set(a)&set(b))/15 for a,b in zip(top,previous)]);turnover[f'{key}-{label}']=interval(value,groups[mask])
            if step=='16384':
                new=contrasts[key]['new'];oldc=contrasts[key]['old'];movement=s['native_frame_movement']['old'][1]
                decisions[arm]=dict(useful_new_supported=new['adjusted_ci'][0][0]>.005,old_quality_noninferiority=oldc['adjusted_ci'][0][0]>-.005,
                    old_p95_drift=movement,drift_allowance=.05*radius,drift_pass=movement<=.05*radius,
                    interpretation='Profile frontier; failure of this joint use-case gate does not reject incremental mapping.')
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        scores={a:bind(ROOT/'scores/growth-coordinate-v1'/a/'summary.json') for a in summaries},contrasts=contrasts,turnover=turnover,
        decisions=dict(validity='Old-only calibration/objective, family-closed arrivals, same full-reference after-arrival truth and matched pair events; hard old immobility checked.',
            mechanism='Permitted old motion and fixed soft anchors varied at common full-graph work.',utility=decisions,promotion='not_assessed'),
        limitations=['Fitted coordinate-level mechanism study; no reusable projector, historical arrival sequence or external generalization.',
            'Sparse induced old graph and fallback insertions retained. All charts touched; dense masked optimizer does not implement sparse work saving.',
            'One seed and128old/128new audit queries. Old-only reference panel is a separate population.'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
