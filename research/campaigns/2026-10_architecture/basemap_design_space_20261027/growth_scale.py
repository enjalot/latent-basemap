"""Large-support matched arrival updates from an inherited old-only neural map."""
from .common import *
from .jobs import enqueue,spec
from .growth_scale_prepare import FOLDER,PREP,PROJECT,TRUTH,HORIZON
import numpy as np
import sys
import time

QUAL=ROOT/'reports/growth-scale-qualification-v2.json'
REG=ROOT/'registrations/growth-scale-comparison-v1.json'
OUT=ROOT/'reports/growth-scale-comparison-v1.json'
SCHEDULE=ROOT/'reports/growth-scale-schedule-v1.json'
ARMS=['global','hard','soft']
STEPS=[65536,131072,262144]


def register():
    from . import growth_scale_model,scale_models,code_learning_screen,growth_scale_prepare
    from experiments.benchmark_20261019 import metrics,truth,density_curve_score_v4
    from experiments.openalex_scale48_20261024 import public_source,recall_budget_core,cpu_box_rank_v2
    from experiments.scale_explained_20261026 import map_score,rank_f64
    q=read(QUAL);assert q['qualification_passed'];assert all(v['safety2_forecast_seconds']<3600 for v in q['arms'].values())
    bounds={arm:max(300,int(np.ceil(q['arms'][arm]['safety2_forecast_seconds']/60))*60+120) for arm in ARMS}
    immutable(REG,dict(status='registered',experiment_id='BDS-P6-scale-comparison-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),preparation=bind(PREP),parent_projection=bind(PROJECT),qualification=bind(QUAL),preparation_registration=bind(ROOT/'registrations/growth-scale-preparation-v1.json'),
        optimizer=bind(growth_scale_model.__file__),setup=bind(scale_models.__file__),uncertainty=bind(code_learning_screen.__file__),metric=bind(metrics.__file__),truth_source=bind(truth.__file__),
        truth_loader=bind(density_curve_score_v4.__file__),reader=bind(public_source.__file__),inverse=bind(recall_budget_core.__file__),map_score=bind(map_score.__file__),ranker=bind(rank_f64.__file__),tree_core=bind(cpu_box_rank_v2.__file__),
        hypothesis='Source-driven arrival updates with exact old coordinates may improve new-family retrieval beyond a frozen2M neural inserter at nearly4M support. Hard versus global/soft identifies the movement/fidelity tradeoff; static IDW is an insertion control.',
        population='Actual2M old support plus1999942 new-family arrivals;58 old-family duplicates excluded before numerical outcomes.512 old/512 new audit queries, all3999942 fitted references with self exclusion and full source/map ties. All dev/heldout roles excluded from fitting. Simulated all-at-once arrival, not historical time or unseen projection.',
        controls='Frozen neural insertion is the common initial state and primary baseline. Static weighted source-IDW old-neighbor insertion is a descriptive second baseline. Three fits use the same full-graph positive/uniform-negative schedule: global, hard old, soft affected with fixed4096 old anchors. No local eligibility filter or sparse-compute claim.',
        schedule=dict(updates=HORIZON,checkpoints=STEPS,pairs_per_update=1024,positives=512,negatives=512,seed=2026102794,anchor_seed=2026102795,
            generation='In fixed blocks1024 updates, draw512 weighted edgeCDF uniforms per update, then512 uniform nonself negative left/right positions; anchors128/update from the same4096 old IDs. Persist one shared int32 schedule, count actual events. No outcome-selected work horizon.'),
        objective='Exactly qualified nativea1.9328083975541204,b.7904949734010681 BCE; Adam.02,no weight decay,cosine262144. Soft anchorMSE/R95² coefficient1; hard masks all old gradients. Same full-map dense optimizer arithmetic. Coordinates are free parameters; no learned projector.',
        primary=dict(description='Final each-arm minus frozen-neural new B15 useful gain>.005, old B15 noninferiority>-.005, and all-old p95 native drift<=.05*oldR95. Six quality tests use99.166667% family intervals. Hard additionally requires every old coordinate bitwise unchanged.',alpha=.05/6,new_gain=.005,old_allowance=-.005,drift_fraction=.05),
        secondary='Other checkpoints and all six budgets are descriptive95% work profiles, never replacements for the final gate. Preserve fixed-source-density, fallback and isolate cohorts, zero/inverse tails, source excess, eligibility and top15 turnover. Full old/new/anchor native drift; aligned drift only an additional diagnostic.',
        mechanism='Full inherited-edge weighted positive native loss by old-old/new-new/cross stratum, fixed8192 uniform negative probes, actual affected fraction and graph/optimizer work. Exact collisions and source/map density-radius agreement. No promotion or confirmation.',
        stopping='One fixed3-arm comparison, no learning-rate/anchor-strength/arrival-order sweep. Numerical failure stops its arm while independent arms continue. Safe checkpoints every8192 updates; common65536/131072/262144 prefixes retained. Resource stop is unresolved, not rejection. Any changed hypothesis needs a new identity.',
        forecast=dict(measured_qualification=q['arms'],gpu_hard_seconds=bounds,schedule_cpu_hard_seconds=1800,schedule_threads=4,
            per_arm_evaluation_cpu_hard_seconds=1200,baseline_evaluation_cpu_hard_seconds=600,report_cpu_hard_seconds=300,score_threads=2,
            max_gpu_stage_hours=sum(bounds.values())/3600,max_cpu_core_hours=(4*sum(bounds.values())+4*1800+2*(3*1200+2*600+300))/3600,
            new_storage_gib=3.1,host_gib_schedule=12,host_gib_fit=12,host_gib_score=8,
            excluded_from_this_increment='All preparation, truth, projection, qualification, predecessor map and original graph costs remain separately charged and linked.')))
    sources=[__file__,growth_scale_model.__file__,growth_scale_prepare.__file__,scale_models.__file__,code_learning_screen.__file__,metrics.__file__,truth.__file__,density_curve_score_v4.__file__,public_source.__file__,recall_budget_core.__file__,map_score.__file__,rank_f64.__file__,cpu_box_rank_v2.__file__,Path(__file__).with_name('common.py')]
    common=dict(card='P6',experiment='BDS-P6-scale-comparison-v1',registration=REG,sources=sources,category='followup')
    enqueue(spec('growth-scale-schedule-v1',MODULE+'.growth_scale',['schedule'],threads=4,memory=12,seconds=1800,disk=2.15,outputs=[SCHEDULE],**common))
    for arm in ARMS:
        fitout=ROOT/'fits'/('growth-scale-'+arm+'-v1')/'fit.json'
        job=spec('growth-scale-fit-'+arm+'-v1',MODULE+'.growth_scale',['fit',arm],threads=4,memory=12,seconds=bounds[arm],gpu=True,disk=.23,fit=True,outputs=[fitout],**common)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,dependencies=[dict(path=str(SCHEDULE),status='complete')])
    for arm in ['neural','idw',*ARMS]:
        dep=PROJECT if arm in ['neural','idw'] else ROOT/'fits'/('growth-scale-'+arm+'-v1')/'fit.json'
        enqueue(spec('growth-scale-score-'+arm+'-v1',MODULE+'.growth_scale',['score',arm],threads=2,memory=8,seconds=600 if arm in ['neural','idw'] else 1200,disk=.03,
            outputs=[ROOT/'scores/growth-scale-v1'/arm/'summary.json'],**common),dependencies=[dict(path=str(dep),status='complete'),dict(path=str(TRUTH),status='complete')])
    enqueue(spec('growth-scale-report-v1',MODULE+'.growth_scale',['report'],threads=2,memory=5,seconds=300,disk=.02,outputs=[OUT],**common),
        dependencies=[dict(path=str(ROOT/'scores/growth-scale-v1'/a/'summary.json'),status='complete') for a in ['neural','idw',*ARMS]])


def schedule():
    started=time.monotonic();r=read(REG);checked(r['source']);p=read(checked(r['preparation']));pr=read(checked(r['preparation_registration']));a=read(checked(pr['audit']))
    inverse=np.load(checked(p['artifacts']['inverse_full']));cdf=np.load(checked(p['artifacts']['edge_cdf']));anchors=np.load(checked(p['artifacts']['anchors']))
    with np.load(checked(a['full_edges'])) as e:src=e['sources'];dst=e['targets']
    folder=FOLDER/'schedule';folder.mkdir(exist_ok=False);pairpath=folder/'pairs.npy';apath=folder/'anchors.npy'
    pairs=np.lib.format.open_memmap(pairpath,mode='w+',dtype=np.int32,shape=(HORIZON,1024,2));draws=np.lib.format.open_memmap(apath,mode='w+',dtype=np.int32,shape=(HORIZON,128))
    rng=np.random.default_rng(2026102794);arng=np.random.default_rng(2026102795)
    for begin in range(0,HORIZON,1024):
        count=min(1024,HORIZON-begin);edge=np.searchsorted(cdf,rng.random((count,512)),side='right');left=rng.integers(p['rows'],size=(count,512));right=rng.integers(p['rows']-1,size=(count,512));right+=right>=left
        pairs[begin:begin+count,:512,0]=inverse[src[edge]];pairs[begin:begin+count,:512,1]=inverse[dst[edge]]
        pairs[begin:begin+count,512:,0]=left;pairs[begin:begin+count,512:,1]=right;draws[begin:begin+count]=anchors[arng.integers(len(anchors),size=(count,128))]
        assert np.all(pairs[begin:begin+count]>=0) and np.all(pairs[begin:begin+count,:,0]!=pairs[begin:begin+count,:,1])
        if (begin+count)%16384==0:pairs.flush();draws.flush();print('schedule',begin+count,flush=True)
    pairs.flush();draws.flush();immutable(SCHEDULE,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),pairs=bind(pairpath),anchors=bind(apath),
        updates=HORIZON,positive_pair_events=HORIZON*512,negative_pair_events=HORIZON*512,pair_events_per_reference=HORIZON*1024/p['rows'],
        exclusions_enforced=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def fit(arm):
    import torch
    from .scale_models import setup
    from .growth_scale_model import step
    started=time.monotonic();r=read(REG);checked(r['source']);setup();p=read(checked(r['preparation']));proj=read(checked(r['parent_projection']));s=read(SCHEDULE)
    origin=torch.from_numpy(np.load(checked(proj['neural']))).cuda();coords=torch.nn.Parameter(origin.clone());opt=torch.optim.Adam([coords],lr=.02,foreach=False)
    data=dict(pairs=torch.from_numpy(np.load(checked(s['pairs']))).cuda(),anchor_draws=torch.from_numpy(np.load(checked(s['anchors']))).cuda(),
        oldmask=torch.from_numpy(np.load(checked(p['artifacts']['oldmask']))).cuda(),affected=torch.from_numpy(np.load(checked(p['artifacts']['affected']))).cuda())
    folder=ROOT/'fits'/('growth-scale-'+arm+'-v1');folder.mkdir(exist_ok=True);latest=folder/'latest.pt';start=0
    if latest.exists():
        state=torch.load(latest,map_location='cuda',weights_only=False);coords.data.copy_(state['coordinates']);opt.load_state_dict(state['optimizer']);start=int(state['next_step']);del state
    block=[];trace=[];tick=time.monotonic()
    for i in range(start,HORIZON):
        block.append(step(coords,opt,data,i,arm,origin,p['old_map_p95_radius'],HORIZON))
        if (i+1)%8192==0:
            record=dict(updates=i+1,mean_loss_anchor_gradient=torch.stack(block).mean(0).cpu().tolist());block=[];trace.append(record);write(folder/f'trace-{i+1}.json',record)
            if i+1 in STEPS:
                with (folder/'coordinate.tmp').open('wb') as f:np.save(f,coords.detach().cpu().numpy())
                os.replace(folder/'coordinate.tmp',folder/f'coordinates-{i+1}.npy')
            torch.save(dict(coordinates=coords.detach(),optimizer=opt.state_dict(),next_step=i+1),folder/'latest.tmp');os.replace(folder/'latest.tmp',latest)
            print(arm,i+1,record['mean_loss_anchor_gradient'],flush=True)
    torch.cuda.synchronize();elapsed=time.monotonic()-tick
    fixed=data['oldmask'] if arm=='hard' else ~data['affected'] if arm=='soft' else None
    if fixed is not None:assert torch.equal(coords[fixed],origin[fixed])
    immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,schedule=bind(SCHEDULE),
        maps={str(u):bind(folder/f'coordinates-{u}.npy') for u in STEPS},restart_qualification=r['qualification'],successful_updates=HORIZON,
        positive_pair_events=HORIZON*512,negative_pair_events=HORIZON*512,fit_seconds_this_invocation=elapsed,start_step_this_invocation=start,
        frozen_coordinates_exact=fixed is not None,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def edge_profile(z,src,dst,weight,inverse,oldmask):
    sums=np.zeros(3);mass=np.zeros(3);count=np.zeros(3,np.int64)
    for begin in range(0,len(src),1048576):
        ss=inverse[src[begin:begin+1048576]];tt=inverse[dst[begin:begin+1048576]];ww=weight[begin:begin+1048576].astype(np.float64);ok=(ss>=0)&(tt>=0);ss=ss[ok];tt=tt[ok];ww=ww[ok]
        d2=np.sum((z[ss].astype(np.float64)-z[tt])**2,axis=1);loss=np.minimum(np.log1p(1.9328083975541204*np.maximum(d2,1e-12)**.7904949734010681),-np.log(1e-7))
        kinds=np.where(oldmask[ss]&oldmask[tt],0,np.where((~oldmask[ss])&(~oldmask[tt]),1,2))
        for c in range(3):m=kinds==c;sums[c]+=np.sum(loss[m]*ww[m]);mass[c]+=ww[m].sum();count[c]+=m.sum()
    rng=np.random.default_rng(2026102796);left=rng.integers(len(z),size=8192);right=rng.integers(len(z)-1,size=8192);right+=right>=left
    d2=np.sum((z[left].astype(np.float64)-z[right])**2,axis=1);q=1/(1+1.9328083975541204*np.maximum(d2,1e-12)**.7904949734010681)
    return dict(weighted_positive_loss=dict(zip(['old_old','new_new','cross'],(sums/mass).tolist())),edge_counts=dict(zip(['old_old','new_new','cross'],count.tolist())),
        uniform_negative_loss=float(np.mean(-np.log(np.maximum(1-q,1e-7)))),arithmetic='FP64 diagnostic, original native kernel and loss clipping; full retained existing edge weights')


def score(arm):
    from scipy.stats import spearmanr
    from .code_learning_screen import interval
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.openalex_scale48_20261024 import recall_budget_core
    from experiments.scale_explained_20261026.map_score import global_score
    started=time.monotonic();r=read(REG);checked(r['source']);p=read(checked(r['preparation']));proj=read(checked(r['parent_projection']));tr=read(TRUTH)
    meta,arrays=_load_truth_panel(checked(tr['truth']).parent);truth={**meta,**arrays}
    a={k:np.load(checked(p['artifacts'][k])) for k in ['ids','query_positions','components','oldmask','anchors','source_rows','query_raw','inverse_full','old_induced_degree','insertion_mass']}
    ids=a['ids'];qp=a['query_positions'];groups=a['components'][qp];old=a['oldmask'];baseline=np.load(checked(proj['neural']));center=np.asarray(p['old_map_center'])
    maps={'0':proj[arm]} if arm in ['neural','idw'] else read(ROOT/'fits'/('growth-scale-'+arm+'-v1')/'fit.json')['maps']
    pr=read(checked(r['preparation_registration']));audit=read(checked(pr['audit']))
    with np.load(checked(audit['full_edges'])) as e:src=e['sources'];dst=e['targets'];weight=e['weights']
    folder=ROOT/'scores/growth-scale-v1'/arm;folder.mkdir(parents=True,exist_ok=True);scores={};density=np.empty(len(qp),np.int64);thresholds={}
    for label,mask in [('old',old[qp]),('new',~old[qp])]:thresholds[label]=np.quantile(truth['cutoff'][mask],[.25,.75]).tolist();density[mask]=np.digitize(truth['cutoff'][mask],thresholds[label])
    source=Source('openalex-denseon')
    for update,binding in maps.items():
        z=np.load(checked(binding));result,receipt=global_score(z[qp],z,ids[qp],ids,truth,dict(registration=bind(REG),arm=arm,step=update))
        excess,exreceipt=metrics._top15_source_excess(source.store,a['source_rows'],a['query_raw'],result,truth['cutoff'],'cosine');result['top15_source_distance_excess']=excess
        inv=recall_budget_core.inverse(result);path=folder/(update+'.npz');np.savez(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)},**{'inverse-'+k:v for k,v in inv.items() if isinstance(v,np.ndarray)})
        movement=np.linalg.norm(z-baseline,axis=1);radii=np.sqrt(result['map_top15_distance_squared'][:,-1]);rho=float(spearmanr(truth['cutoff'],radii).statistic)
        cohorts={'old':old[qp],'new':~old[qp],'old_induced_isolate':old[qp]&(a['old_induced_degree'][qp]==0),'new_no_old_neighbor':(~old[qp])&(a['insertion_mass'][qp]==0)}
        for label,mask in [('old',old[qp]),('new',~old[qp])]:
            for c in [0,1,2]:cohorts[label+'_source_density_'+str(c)]=mask&(density==c)
        profiles={}
        for name,mask in cohorts.items():
            if not np.any(mask):continue
            profiles[name]=dict(rows=int(mask.sum()),recall=interval(result['recall'][mask],groups[mask]),zero=interval((result['recall'][mask]==0).astype(float),groups[mask]),
                inverse=recall_budget_core.describe({k:inv[k][mask] for k in ['budgets','fractions','coverage','attainable']}),
                source_excess=metrics._distance_excess_summary(excess[mask]),coverage_mean=float(result['coverage'][mask].mean()))
        movement_profile={name:np.quantile(movement[mask],[.5,.95,.99,1]).tolist() for name,mask in [('old',old),('new',~old),('anchors',a['anchors'])]}
        if arm=='hard':assert np.max(movement[old])==0 and np.array_equal(z[old],baseline[old])
        # Occupancy is descriptive in the fixed native frame; no coordinate alignment or rescaling.
        hist=np.histogram2d(z[:,0],z[:,1],bins=128,range=[[center[0]-2*p['old_map_p95_radius'],center[0]+2*p['old_map_p95_radius']],[center[1]-2*p['old_map_p95_radius'],center[1]+2*p['old_map_p95_radius']]])[0]
        probs=hist.ravel()/len(z);positive=probs[probs>0]
        scores[update]=dict(arrays=bind(path),means=result['recall'].mean(0).tolist(),cohorts=profiles,coverage_mean=float(result['coverage'].mean()),
            native_frame_movement=movement_profile,density=dict(radius_spearman=rho if np.isfinite(rho) else None,exact_reference_collisions=len(z)-len(np.unique(z,axis=0)),
                fixed_native_grid_nonempty_cells=int(np.count_nonzero(hist)),fixed_native_grid_entropy=float(-np.sum(positive*np.log(positive))),outside_grid_fraction=float(1-probs.sum())),
            source_edge_profile=edge_profile(z,src,dst,weight,a['inverse_full'],old),rank_receipt=receipt,source_excess_receipt=exreceipt)
        print(arm,update,'old/new B15',profiles['old']['recall']['mean'][0],profiles['new']['recall']['mean'][0],flush=True)
    source.close();immutable(folder/'summary.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,scores=scores,truth=bind(TRUTH),
        density_thresholds=thresholds,population=dict(queries=len(qp),references=len(ids),fitted_coordinates=True),elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def report():
    from .code_learning_screen import interval
    r=read(REG);p=read(checked(r['preparation']));qp=np.load(checked(p['artifacts']['query_positions']));groups=np.load(checked(p['artifacts']['components']))[qp];old=np.load(checked(p['artifacts']['oldmask']))[qp]
    summaries={a:read(ROOT/'scores/growth-scale-v1'/a/'summary.json') for a in ['neural','idw',*ARMS]};baseline=np.load(checked(summaries['neural']['scores']['0']['arrays']));contrasts={};decisions={};turnover={}
    for arm in ['idw',*ARMS]:
        for update,v in summaries[arm]['scores'].items():
            x=np.load(checked(v['arrays']));key=arm+'-'+update;contrasts[key]={};turnover[key]={}
            for label,mask in [('old',old),('new',~old)]:
                contrasts[key][label]=interval((x['recall']-baseline['recall'])[mask],groups[mask],alpha=r['primary']['alpha'] if update==str(HORIZON) else .05)
                top=x['map_top15_reference_ids'][mask];prior=baseline['map_top15_reference_ids'][mask];turnover[key][label]=interval(1-np.mean(np.any(top[:,:,None]==prior[:,None,:],axis=2),axis=1),groups[mask])
            if update==str(HORIZON):
                lo_new=contrasts[key]['new']['adjusted_ci'][0][0];lo_old=contrasts[key]['old']['adjusted_ci'][0][0];drift=v['native_frame_movement']['old'][1]
                decisions[arm]=dict(useful_new_supported=lo_new>.005,old_quality_noninferiority=lo_old>-.005,old_p95_drift=drift,
                    drift_allowance=.05*p['old_map_p95_radius'],drift_pass=drift<=.05*p['old_map_p95_radius'],hard_exact_immobility=(v['native_frame_movement']['old'][-1]==0) if arm=='hard' else None)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),scores={a:bind(ROOT/'scores/growth-scale-v1'/a/'summary.json') for a in summaries},
        contrasts=contrasts,turnover=turnover,decisions=dict(validity='Family-separated arrivals, inherited old-only model, same full eligible references/truth and successful pair work; exact hard immobility.',
            mechanism='Frozen neural versus source-IDW insertion and matched global/hard/soft coordinate movement; no sparse work claim.',utility=decisions,promotion='not_assessed'),
        limitations=['One fit seed and512old/512new coordinate audit identities; no unseen projector, confirmation or historical-arrival claim.','Every primary interval is final-checkpoint and prespecified; work prefixes remain descriptive.','58 old-family arrivals excluded, giving3999942 eligible reference rows.'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
