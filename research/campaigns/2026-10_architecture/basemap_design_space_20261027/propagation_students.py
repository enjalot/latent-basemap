"""Distinct propagation targets versus equal-target controls and direct source loss."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import math
import numpy as np

PREPREG=ROOT/'registrations/propagation-student-preparation-v1.json'
PREP=ROOT/'reports/propagation-student-preparation-v1.json'
QUAL=ROOT/'reports/propagation-student-qualification-v1.json'
REG=ROOT/'registrations/propagation-student-screen-v1.json'
OUT=ROOT/'reports/propagation-student-screen-v1.json'
ARMS=['time1_both','average_both','distinct16_1']


def register_prepare():
    from . import teacher_students,scale_models,student_evaluation,propagation_targets
    from experiments.benchmark_20261019 import metrics,truth
    from experiments.openalex_scale48_20261024 import recall_budget_core
    base=read(teacher_students.PREPREG)
    parent_spec=read(checked(read(checked(base['parent_contract']))['base']))
    immutable(PREPREG,dict(status='registered',experiment_id='BDS-P3-student-preparation-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),training_adapter=bind(teacher_students.__file__),models=bind(scale_models.__file__),evaluation=bind(student_evaluation.__file__),
        producer_source=bind(propagation_targets.__file__),metric=bind(metrics.__file__),truth_source=bind(truth.__file__),inverse=bind(recall_budget_core.__file__),
        substrate=base['substrate'],teacher=base['teacher'],parent_contract=base['parent_contract'],parent_projection=base['parent_projection'],cohorts=base['cohorts'],
        propagation=bind(ROOT/'reports/propagation-targets-v1.json'),graph=bind(ROOT/'reports/allowed-training-graph-v1.json'),
        common_draws=bind(teacher_students.PREP),roles=bind(ROOT/'reports/data-roles-v1.json'),parent_stable_ids=bind(parent_spec['roles']['train']['ids']),
        target='Decode each saved128-group probability signature toFP32, normalize each row to unitL2, and use exp(-(1-cosine)/.1). Fixed temperature.1 for all times and both groupings; no stationary centering or outcome-dependent temperature. These are approximate group-signature affinities, not exact diffusion distances.',
        roster='t1 at both learned levels; arithmetic mean of t1/t4/t16 affinities at both; t16 medium/t1 fine. Reuse the identical native context-source control from P2A when its fit and full profiles finish. No teacher-quality prerequisite.',
        common_control='Shared512 student and original16384 pair/context/third/anchor draws from P2A. All arms forward the same1536 triplet rows plus32 anchors. Native-kernel BCE replaces only its pair target; same.001 anchor penalty,AdamW3e-4/cosine,FP32,8192/16384 checkpoints.',
        target_diagnostic='Before student outcomes, freeze256 evenly spaced allowed-graph query rows plus all36 small-component rows;16384 evenly spaced allowed reference rows plus all36 small-component rows. Source-self exclusion and complete FP32 source ties. Score original-source recovery of unit signatures for each time/grouping and the same native parent. Conditional training-graph diagnostic, not unseen utility.',
        components='Include every row of both18-row components. Reconstruct exact dense lazy powers locally and compare savedFP16 signatures at all times; report probability error, unit-signature spread and full target retrieval. Never silently discard these components.',
        ambiguity='One fixed temperature means stationary dominance can change affinity prevalence across time. Record target distributions by size/time and distinguish target geometry from calibration; no claim that time alone is causally isolated from this fixed target parameterization.',
        stopping='Three fixed propagation times/two groupings for target audit, only first grouping for student supervision. No target or temperature sweep. Qualification and measured forecast before student fits.',
        forecast=dict(preparation_cpu_wall_seconds=900,threads=4,host_gib=10,new_storage_gib=.25,qualification_gpu_hard_seconds=180)))
    sources=[__file__,teacher_students.__file__,scale_models.__file__,student_evaluation.__file__,propagation_targets.__file__,metrics.__file__,truth.__file__,recall_budget_core.__file__,Path(__file__).with_name('common.py')]
    enqueue(spec('propagation-student-prepare-v1',MODULE+'.propagation_students',['prepare'],threads=4,memory=10,seconds=900,disk=.25,
        outputs=[PREP],card='P3',experiment='BDS-P3-student-preparation-v1',registration=PREPREG,sources=sources))
    job=spec('propagation-student-qualify-v1',MODULE+'.propagation_students',['qualify'],threads=4,memory=8,seconds=180,gpu=True,disk=.02,
        outputs=[QUAL],card='P3',experiment='BDS-P3-student-preparation-v1',registration=PREPREG,sources=sources)
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    enqueue(job,dependencies=[dict(path=str(PREP),status='complete')])


def normalized(x):
    a=np.asarray(x,np.float32);return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)


def prepare():
    from scipy.sparse import csr_matrix
    from scipy.stats import spearmanr
    from threadpoolctl import threadpool_limits
    from . import propagation_targets as producer
    from .code_learning_screen import interval
    from experiments.benchmark_20261019 import metrics,truth
    from experiments.openalex_scale48_20261024 import recall_budget_core
    started=time.monotonic();r=read(PREPREG)
    for k in ['source','producer_source','metric','truth_source','inverse']:checked(r[k])
    p=read(checked(r['substrate']));g=read(checked(r['graph']));prop=read(checked(r['propagation']));roles=read(checked(r['roles']))
    positions=np.load(checked(g['parent_positions']));components=np.load(checked(g['components']));counts=np.bincount(components)
    trainrows=np.load(checked(p['artifacts']['parent_positions']));ix=np.searchsorted(positions,trainrows);assert np.array_equal(positions[ix],trainrows)
    pairs=np.load(checked(p['artifacts']['pairs']));identity=np.load(checked(roles['arrays']['parent_train.components']))[positions]
    v=read(checked(r['parent_contract']));pilot=read(checked(v['pilot']));pr=read(checked(pilot['registration']))
    raw=np.load(checked(pr['gathered_vectors']),mmap_mode='r');parent=np.load(checked(pr['parent_train_coordinates']),mmap_mode='r')
    small=np.flatnonzero(counts[components]<100);assert len(small)==36
    qp=np.unique(np.r_[np.linspace(0,len(positions)-1,256,dtype=np.int64),small]);rp=np.unique(np.r_[np.linspace(0,len(positions)-1,16384,dtype=np.int64),small])
    ids=np.load(checked(r['parent_stable_ids']))[positions]
    qi,ri=ids[qp],ids[rp];groups=identity[qp]
    folder=ROOT/'targets/propagation-student-v1';folder.mkdir(parents=True,exist_ok=False)
    np.savez(folder/'roles.npz',query_graph_positions=qp,reference_graph_positions=rp,query_ids=qi,reference_ids=ri,query_components=groups,graph_components=components[qp])
    with threadpool_limits(limits=4):
        qx=normalized(raw[positions[qp]]);rx=normalized(raw[positions[rp]])
        t=truth.build_truth(qx,rx,qi,ri,'cosine');tr=truth.save_truth(t,folder/'truth')
        e=np.load(checked(g['edges']));local_graph={}
        for c in np.unique(components[small]):
            subset=np.flatnonzero(components==c);mask=np.isin(e['sources'],subset)&np.isin(e['targets'],subset)
            w=csr_matrix((e['weights'][mask],(np.searchsorted(subset,e['sources'][mask]),np.searchsorted(subset,e['targets'][mask]))),shape=(len(subset),len(subset))).toarray().astype(np.float64)
            degree=w.sum(1);transition=.5*(np.eye(len(subset))+w/degree[:,None]);local_graph[int(c)]=(subset,transition)
        del e
        scores={};small_diagnostics=[];artifacts={};prevalence={}
        for record in prop['artifacts']:
            seed,timestep=record['seed'],record['time'];signature=np.load(checked(record['signature']),mmap_mode='r')
            for c,(subset,transition) in local_graph.items():
                group=producer.groups(identity[subset],seed);exact=np.linalg.matrix_power(transition,timestep)@np.eye(128)[group]
                saved=np.asarray(signature[subset],np.float64);error=float(np.max(np.abs(exact-saved)));assert error<.001
                unit=normalized(saved);distance=1-unit@unit.T
                small_diagnostics.append(dict(seed=seed,time=timestep,component=c,rows=len(subset),max_fp16_probability_error=error,
                    unique_saved_signatures=len(np.unique(saved,axis=0)),offdiagonal_cosine_distance_quantiles=np.quantile(distance[~np.eye(len(subset),dtype=bool)],[0,.5,1]).tolist(),
                    raw_centered_rank=int(np.linalg.matrix_rank(saved-saved.mean(0),tol=1e-5))))
            key=f'groups{seed}-t{timestep}';qm=normalized(signature[qp]);rm=normalized(signature[rp])
            result=metrics.score_exact(qm,rm,qi,ri,t,scaled_fractions=(.0001,.001,.01),query_source=qx,reference_source=rx,source_metric='cosine')
            inverse=recall_budget_core.inverse(result);path=folder/(key+'-scores.npz');np.savez(path,**{k:a for k,a in result.items() if isinstance(a,np.ndarray)})
            rho=float(spearmanr(t['cutoff'],np.sqrt(result['map_top15_distance_squared'][:,-1])).statistic)
            scores[key]=dict(arrays=bind(path),means=result['recall'].mean(0).tolist(),intervals=interval(result['recall'],groups),
                zero_fraction=(result['recall']==0).mean(0).tolist(),coverage_mean=float(result['coverage'].mean()),inverse=recall_budget_core.describe(inverse),
                source_excess=metrics._distance_excess_summary(result['top15_source_distance_excess']),source_map_radius_spearman=rho if np.isfinite(rho) else None,
                exact_reference_collisions=len(rm)-len(np.unique(rm,axis=0)),
                by_component={str(c):dict(rows=int((components[qp]==c).sum()),means=result['recall'][components[qp]==c].mean(0).tolist()) for c in np.unique(components[qp])})
            if seed==2026102731:
                unit=normalized(signature[ix]);target=np.empty((16384,512),np.float32)
                for step in range(16384):
                    cosine=(unit[pairs[step,:,0]]*unit[pairs[step,:,1]]).sum(1);target[step]=np.exp(-(1-np.clip(cosine,-1,1))/.1)
                path=folder/f'target-t{timestep}.npy';np.save(path,target);artifacts[f't{timestep}']=bind(path)
                prevalence[str(timestep)]={str(size):dict(mean=float(target[offset::2].mean()),quantiles=np.quantile(target[offset::2],[0,.1,.5,.9,1]).tolist()) for size,offset in [(256,0),(32,1)]}
        result=metrics.score_exact(parent[positions[qp]],parent[positions[rp]],qi,ri,t,scaled_fractions=(.0001,.001,.01),query_source=qx,reference_source=rx,source_metric='cosine')
        path=folder/'native-parent-scores.npz';np.savez(path,**{k:a for k,a in result.items() if isinstance(a,np.ndarray)})
        scores['native_parent']=dict(arrays=bind(path),means=result['recall'].mean(0).tolist(),intervals=interval(result['recall'],groups),zero_fraction=(result['recall']==0).mean(0).tolist())
    immutable(PREP,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(PREPREG),artifacts=artifacts,
        roles=bind(folder/'roles.npz'),truth=tr,scores=scores,small_components=small_diagnostics,target_prevalence=prevalence,
        query_rows=len(qp),reference_rows=len(rp),source_population='Allowed training graph only, with all36 small-component rows added deliberately. Not unseen generalization.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def load_data():
    import torch
    from .teacher_students import load_data as common_data
    p,data=common_data();prep=read(PREP)
    for name,binding in prep['artifacts'].items():data[name]=torch.from_numpy(np.load(checked(binding))).cuda()
    return p,data


def update(model,opt,data,step,arm):
    import torch
    level=1 if step%2==0 else 2;pairs=data['pairs'][step];tri=torch.cat((pairs,data['third'][step,:,None]),dim=1);anchors=data['anchor_draws'][step]
    indices=torch.cat((tri.reshape(-1),anchors));delta=model(data['standard_features'][indices],level)
    z=data['parent_coordinates'][tri]+delta[:tri.numel()].reshape(-1,3,2);d2=(z[:,0]-z[:,1]).square().sum(1)
    q=1/(1+1.9328083975541204*d2.clamp_min(1e-12).pow(.7904949734010681))
    if arm=='time1_both':target=data['t1'][step]
    elif arm=='average_both':target=(data['t1'][step]+data['t4'][step]+data['t16'][step])/3
    elif arm=='distinct16_1':target=data['t16'][step] if level==1 else data['t1'][step]
    else:raise ValueError(arm)
    loss=-(target*torch.log(q.clamp_min(1e-7))+(1-target)*torch.log((1-q).clamp_min(1e-7))).mean()
    anchor=(delta[tri.numel():]/model.bound).square().mean();total=loss+.001*anchor
    if not torch.isfinite(total):raise FloatingPointError(arm)
    for group in opt.param_groups:group['lr']=3e-4*.5*(1+math.cos(math.pi*step/16384))
    opt.zero_grad(set_to_none=True);total.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
    return torch.stack((loss.detach(),anchor.detach(),norm.detach()))


def qualify():
    import torch
    from . import scale_models as sm
    started=time.monotonic();r=read(PREPREG);checked(r['source']);sm.setup();p,data=load_data();results={}
    folder=ROOT/'data/propagation-student-qualification-v1';folder.mkdir(exist_ok=True)
    for arm in ARMS:
        m=sm.ResidualLevels('shared',p['bound']).cuda();opt=sm.optimizer(m);tick=time.monotonic();loss=[]
        for i in range(256):
            loss.append(update(m,opt,data,i,arm))
            if i==127:sm.save_checkpoint(folder/(arm+'.pt'),m,opt,128)
        torch.cuda.synchronize();seconds=time.monotonic()-tick
        other=sm.ResidualLevels('shared',p['bound']).cuda();o=sm.optimizer(other);start=sm.restore(folder/(arm+'.pt'),other,o)
        for i in range(start,256):update(other,o,data,i,arm)
        assert all(torch.equal(v,other.state_dict()[k]) for k,v in m.state_dict().items())
        results[arm]=dict(exact_restart=True,updates256_seconds=seconds,forecast_fit_seconds=seconds*128+60,mean_loss_anchor_gradient=torch.stack(loss).mean(0).cpu().tolist())
        del m,opt,other,o;torch.cuda.empty_cache()
    immutable(QUAL,dict(status='complete',experiment_id='BDS-P3-student-qualification-v1',registration=bind(PREPREG),preparation=bind(PREP),
        qualification_passed=True,arms=results,no_student_quality_outcomes=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def register_screen():
    from . import scale_models,teacher_students,student_evaluation,code_learning_screen,p1_evaluate
    from experiments.benchmark_20261019 import metrics,truth
    from experiments.scale_explained_20261026 import map_score
    from experiments.openalex_scale48_20261024 import public_source
    q=read(QUAL);assert q['qualification_passed'];assert all(a['forecast_fit_seconds']+45<300 for a in q['arms'].values())
    previous=read(PREPREG)
    immutable(REG,{**previous,'experiment_id':'BDS-P3-student-screen-v1','created_utc':now(),
        'qualification':bind(QUAL),'preparation':bind(PREP),'preparation_registration':bind(PREPREG),
        'native_control_registration':bind(teacher_students.REG),'native_control_fit':str(ROOT/'fits/teacher-student-native-v1/fit.json'),
        'native_control_score':str(ROOT/'scores/teacher-student-v1/native/summary.json'),
        'cost_reuse':'Direct source control was charged to current-campaign P2A. Reusing its exact matched fit/profiles adds no fitting charge and is distinct from predecessor inherited cost. All new target construction and student scoring charged P3.',
        'primary':'Final distinct16/1 minus time1_both,average_both,native at each learned level:6 B15 contrasts, useful margin.005,99.166667% paired family intervals. Report the frontier, both checkpoints/all budgets; no all-level conjunction.',
        'mechanism':'External source recovery, fitted and held original-teacher relation error, component target behavior, affinity prevalence and scale-output differences. Agreement with propagation is a new-target fit measure, never semantic validation.',
        'stopping':'Three fixed fits and a checked reused native control. No changed temperature/normalization or extra grouping fit without new identity and discrimination rationale.',
        'forecast':dict(per_fit_gpu_hard_seconds=300,per_score_cpu_wall_seconds=450,report_seconds=240,storage_gib=1.2)})
    sources=[__file__,scale_models.__file__,teacher_students.__file__,student_evaluation.__file__,code_learning_screen.__file__,p1_evaluate.__file__,metrics.__file__,truth.__file__,map_score.__file__,public_source.__file__,Path(__file__).with_name('common.py')]
    for arm in ARMS:
        fitout=ROOT/'fits'/f'propagation-student-{arm}-v1'/'fit.json';scoreout=ROOT/'scores/propagation-student-v1'/arm/'summary.json'
        job=spec('propagation-student-fit-'+arm+'-v1',MODULE+'.propagation_students',['fit',arm],threads=4,memory=10,seconds=300,gpu=True,disk=.3,fit=True,
            outputs=[fitout],card='P3',experiment='BDS-P3-student-screen-v1',registration=REG,sources=sources)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job)
        enqueue(spec('propagation-student-score-'+arm+'-v1',MODULE+'.propagation_students',['score',arm],threads=2,memory=8,seconds=450,disk=.1,
            outputs=[scoreout],card='P3',experiment='BDS-P3-student-screen-v1',registration=REG,sources=sources),dependencies=[dict(path=str(fitout),status='complete')])
    enqueue(spec('propagation-student-report-v1',MODULE+'.propagation_students',['report'],threads=2,memory=4,seconds=240,disk=.02,
        outputs=[OUT],card='P3',experiment='BDS-P3-student-screen-v1',registration=REG,sources=sources),dependencies=[dict(path=str(ROOT/'scores/propagation-student-v1'/a/'summary.json'),status='complete') for a in ARMS]+[dict(path=str(ROOT/'scores/teacher-student-v1/native/summary.json'),status='complete')])


def fit(arm):
    import torch
    from . import scale_models as sm,student_evaluation
    started=time.monotonic();r=read(REG);checked(r['source']);sm.setup();p,data=load_data()
    model=sm.ResidualLevels('shared',p['bound']).cuda();opt=sm.optimizer(model);folder=ROOT/'fits'/f'propagation-student-{arm}-v1';folder.mkdir(exist_ok=True)
    start=sm.restore(folder/'latest.pt',model,opt) if (folder/'latest.pt').exists() else 0;trace=[];block=[];tick=time.monotonic()
    for step in range(start,16384):
        block.append(update(model,opt,data,step,arm))
        if (step+1)%1024==0:
            trace.append(dict(updates=step+1,mean_loss_anchor_gradient=torch.stack(block).mean(0).cpu().tolist()));block=[]
            sm.save_checkpoint(folder/'latest.pt',model,opt,step+1)
            if step+1 in [8192,16384]:sm.save_checkpoint(folder/f'step-{step+1}.pt',model,opt,step+1)
            write(folder/f'trace-through-{step+1}.json',trace)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick;del data,opt;torch.cuda.empty_cache()
    checkpoints={str(u):bind(folder/f'step-{u}.pt') for u in [8192,16384]};projections=student_evaluation.project(model,folder,r,p,checkpoints)
    immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,**projections,
        checkpoints=checkpoints,trace=trace,fit_seconds=fit_seconds,pair_schedule=p['artifacts']['pairs'],triplet_schedule=read(checked(r['common_draws']))['artifacts']['third'],
        anchor_schedule=p['artifacts']['anchor_draws'],successful_updates=16384,pairs_per_level=8192*512,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score(arm):
    from .student_evaluation import score as evaluate
    evaluate(REG,ROOT/'fits'/f'propagation-student-{arm}-v1'/'fit.json',ROOT/'scores/propagation-student-v1'/arm)


def report():
    from .code_learning_screen import interval
    r=read(REG);summaries={a:read(ROOT/'scores/propagation-student-v1'/a/'summary.json') for a in ARMS}
    summaries['native']=read(r['native_control_score']);fits={a:read(checked(s['fit'])) for a,s in summaries.items()}
    for a in ARMS:
        for key in ['pair_schedule','triplet_schedule','anchor_schedule']:assert fits[a][key]==fits['native'][key]
        assert fits[a]['exact_overview'] and fits[a]['successful_updates']==fits['native']['successful_updates']
    groups=np.load(checked(read(checked(r['cohorts']))['arrays']['identity_components']));contrasts={};decisions={}
    for step in ['8192','16384']:
        for level in ['1','2']:
            candidate=np.load(checked(summaries['distinct16_1']['panels'][step][level]['arrays']['recall']))
            for control in ['time1_both','average_both','native']:
                base=np.load(checked(summaries[control]['panels'][step][level]['arrays']['recall']));key=f'distinct16_1 minus {control} step{step} level{level}'
                c=interval(candidate-base,groups,.05/6);contrasts[key]=c
                if step=='16384':decisions[key]='useful_margin_supported' if c['adjusted_ci'][0][0]>.005 else 'useful_margin_excluded_in_this_recipe' if c['adjusted_ci'][1][0]<.005 else 'unresolved'
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        arms={a:bind(ROOT/'scores/propagation-student-v1'/a/'summary.json') for a in ARMS},native_control=bind(r['native_control_score']),
        target_audit=r['preparation'],primary=contrasts,
        decisions=dict(validity='Same architecture, sampled pairs/third rows/anchors and update horizon; exact source-control reuse checked.',
            mechanism='Raw normalized transition signatures with fixed temperature, including explicit component and target-prevalence diagnostics.',utility=decisions,promotion='not_assessed'),
        limitations=['One trained seed and exposed development panel; no FineWeb transfer or confirmation.',
            'Time changes both target geometry and prevalence under the fixed temperature; a failure does not close stationary-centered or recalibrated targets.',
            'Signatures are approximate group affinities, not exact diffusion or semantic ground truth.'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
