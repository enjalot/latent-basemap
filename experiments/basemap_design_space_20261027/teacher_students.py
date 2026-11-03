"""Matched teacher losses: fit, transfer and source recovery remain distinct."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import math
import numpy as np

PREPREG=ROOT/'registrations/teacher-student-preparation-v1.json'
PREP=ROOT/'reports/teacher-student-preparation-v1.json'
QUAL=ROOT/'reports/teacher-student-qualification-v1.json'
REG=ROOT/'registrations/teacher-student-screen-v1.json'
OUT=ROOT/'reports/teacher-student-screen-v1.json'
ARMS=['native','coordinate','huber','relative_angle']


def register_prepare():
    from . import scale_models,student_evaluation
    original=read(ROOT/'registrations/scale-sharing-screen-v1.json')
    immutable(PREPREG,dict(status='registered',experiment_id='BDS-P2A-student-preparation-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),models=bind(scale_models.__file__),evaluation=bind(student_evaluation.__file__),
        substrate=original['substrate'],teacher=original['teacher'],parent_contract=original['parent_contract'],
        parent_projection=original['parent_projection'],cohorts=original['cohorts'],
        question='Can the original useful but imperfect local teachers be distilled by different losses? Separate fitted surrogate mismatch, fitted source quality and unseen transfer.',
        roster=ARMS,architecture='Same qualified shared512 residual with32D scale embedding, exact frozen overview, training-only standardization, same bound and initialization for all four losses.',
        draw_control='Reuse the original16384-step pairs, contexts and32 fixed-anchor draws. Add one third distinct reference per pair from that same context using independent seed2026102781. All arms forward the identical1536 triplet rows plus32 anchors per update. All retain collapsed teacher contexts.',
        targets=dict(native='Binary symmetric source-k15 affinity inside each existing context, rebuilt from the same normalized source embeddings with stable-ID ties; nativea=1.9328083975541204,b=.7904949734010681 kernel BCE on the common sampled pair. This context sampler differs from global P1-A.',
            coordinate='Center and orthogonally align teacher references to frozen parent references, after multiplication by training parent_scale/teacher_scale. MSE on the same three points divided by fixed parent_scale squared.',
            huber='Original teacher pair distance/teacher_scale versus map pair distance/parent_scale;Huber delta=.1.',
            relative_angle='Huber delta=.1 on each sampled pair length divided by its own three-side mean, plus equally weighted Huber on cosine angle at its first point. Epsilon1e-6 for zero sides; collapsed targets kept. Three side lengths are accounted as extra relation work, not extra source rows.'),
        absolute_frame='Every arm uses the same.001 mean squared anchor displacement/bound squared. Rotation/reflection alignment only for coordinate control and evaluation; no teacher-coordinate changes for relational losses.',
        optimization='AdamW3e-4,weight_decay.01,cosine16384 updates,8192/16384 checkpoints,FP32,noAMP/TF32. No entropy term or alternate teacher construction. Loss coefficients fixed; no outcome-dependent tuning.',
        qualification='Finite losses/gradients, exact checkpoint replay for all arms; context/ID/role checks; target-source positive fraction recorded by size. Time256 updates and forecast before production admission.',
        preparation_forecast=dict(cpu_hard_seconds=900,threads=4,storage_gib=.6,qualification_gpu_hard_seconds=180)))
    sources=[__file__,scale_models.__file__,student_evaluation.__file__,Path(__file__).with_name('common.py')]
    enqueue(spec('teacher-student-prepare-v1',MODULE+'.teacher_students',['prepare'],threads=4,memory=6,seconds=900,disk=.6,
        outputs=[PREP],card='P2A',experiment='BDS-P2A-student-preparation-v1',registration=PREPREG,sources=sources))
    job=spec('teacher-student-qualify-v1',MODULE+'.teacher_students',['qualify'],threads=4,memory=8,seconds=180,gpu=True,disk=.02,
        outputs=[QUAL],card='P2A',experiment='BDS-P2A-student-preparation-v1',registration=PREPREG,sources=sources)
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    enqueue(job,dependencies=[dict(path=str(PREP),status='complete')])


def prepare():
    from .student_evaluation import aligned_target
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(PREPREG);checked(r['source']);checked(r['evaluation'])
    p=read(checked(r['substrate']));teacher=read(checked(r['teacher']))
    rows=np.load(checked(p['artifacts']['parent_positions']));base=np.load(checked(p['artifacts']['parent_coordinates']))
    x=np.load(checked(p['artifacts']['unit_features']));pairs=np.load(checked(p['artifacts']['pairs']));contexts=np.load(checked(p['artifacts']['context_draws']))
    records=[a for a in teacher['records'] if a['role']=='fit' and a['view']==0];tables={}
    with threadpool_limits(limits=4):
        for record in records:
            with np.load(checked(record['arrays'])) as a:
                parentrows=a['rows'][1:];ids=a['ids'][1:];z=a['teacher_reference_coordinates'].astype(np.float64)
                ix=np.searchsorted(rows,parentrows);assert np.array_equal(rows[ix],parentrows)
                source=x[ix];distance=1-source@source.T;np.fill_diagonal(distance,np.inf)
                order=np.argsort(ids,kind='stable');rank=order[np.argsort(distance[:,order],axis=1,kind='stable')[:,:15]]
                affinity=np.zeros(distance.shape,bool);affinity[np.arange(len(ix))[:,None],rank]=True;affinity|=affinity.T.copy()
                size=str(record['size']);aligned=aligned_target(z,base[ix],p['training_scales']['teacher'][size],p['training_scales']['parent'][size])
                tables[record['index']]=dict(rows=ix,z=z,aligned=aligned,affinity=affinity,lookup={int(v):i for i,v in enumerate(ix)},size=int(size))
    third=np.empty((16384,512),np.int32);relative=np.empty((16384,512),np.float32);angle=relative.copy();native=np.empty((16384,512),np.uint8)
    coordinate=np.empty((16384,512,3,2),np.float32);rng=np.random.default_rng(2026102781)
    for step in range(16384):
        table=tables[int(contexts[step])];n=len(table['rows']);i=np.array([table['lookup'][int(v)] for v in pairs[step,:,0]])
        j=np.array([table['lookup'][int(v)] for v in pairs[step,:,1]])
        k=rng.integers(n-2,size=512);lo=np.minimum(i,j);hi=np.maximum(i,j);k+=k>=lo;k+=k>=hi
        assert np.all(k!=i) and np.all(k!=j)
        third[step]=table['rows'][k];tri=np.column_stack((i,j,k));coord=table['z'][tri]
        d01=np.linalg.norm(coord[:,0]-coord[:,1],axis=1);d02=np.linalg.norm(coord[:,0]-coord[:,2],axis=1);d12=np.linalg.norm(coord[:,1]-coord[:,2],axis=1)
        relative[step]=d01/np.maximum((d01+d02+d12)/3,1e-6)
        u=coord[:,1]-coord[:,0];v=coord[:,2]-coord[:,0]
        u/=np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1e-6);v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6)
        angle[step]=(u*v).sum(1);native[step]=table['affinity'][i,j];coordinate[step]=table['aligned'][tri]
    folder=ROOT/'data/teacher-student-v1';folder.mkdir(parents=True,exist_ok=False);artifacts={}
    for name,a in [('third',third),('relative',relative),('angle',angle),('native',native),('coordinate',coordinate)]:
        assert np.isfinite(a).all();path=folder/(name+'.npy');np.save(path,a);artifacts[name]=bind(path)
    immutable(PREP,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(PREPREG),artifacts=artifacts,
        source_positive_fraction={str(size):float(native[offset::2].mean()) for size,offset in [(256,0),(32,1)]},
        identity_context_checks=True,original_pair_schedule=p['artifacts']['pairs'],original_anchor_schedule=p['artifacts']['anchor_draws'],
        original_targets_retained=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def load_data():
    import torch
    from . import scale_models as sm
    r=read(PREPREG);p=read(checked(r['substrate']));data=sm.load_data(p);prep=read(PREP)
    for key,binding in prep['artifacts'].items():
        a=np.load(checked(binding));data[key]=torch.from_numpy(a.astype(np.int64) if key=='third' else a.astype(np.float32)).cuda()
    return p,data


def update(model,opt,data,step,arm):
    import torch
    from torch.nn import functional as F
    level=1 if step%2==0 else 2;size=256 if level==1 else 32
    pairs=data['pairs'][step];tri=torch.cat((pairs,data['third'][step,:,None]),dim=1);anchors=data['anchor_draws'][step]
    indices=torch.cat((tri.reshape(-1),anchors));delta=model(data['standard_features'][indices],level)
    z=data['parent_coordinates'][tri]+delta[:tri.numel()].reshape(-1,3,2)
    d01=torch.linalg.vector_norm(z[:,0]-z[:,1],dim=1)
    if arm=='native':
        q=1/(1+1.9328083975541204*d01.square().clamp_min(1e-12).pow(.7904949734010681))
        target=data['native'][step];loss=-(target*torch.log(q.clamp_min(1e-7))+(1-target)*torch.log((1-q).clamp_min(1e-7))).mean()
    elif arm=='coordinate':loss=F.mse_loss(z/data['scales'][size],data['coordinate'][step]/data['scales'][size])
    elif arm=='huber':loss=F.huber_loss(d01/data['scales'][size],data['target_distances'][step],delta=.1)
    elif arm=='relative_angle':
        d02=torch.linalg.vector_norm(z[:,0]-z[:,2],dim=1);d12=torch.linalg.vector_norm(z[:,1]-z[:,2],dim=1)
        distance=d01/((d01+d02+d12)/3).clamp_min(1e-6)
        angle=(F.normalize(z[:,1]-z[:,0],dim=1,eps=1e-6)*F.normalize(z[:,2]-z[:,0],dim=1,eps=1e-6)).sum(1)
        loss=.5*F.huber_loss(distance,data['relative'][step],delta=.1)+.5*F.huber_loss(angle,data['angle'][step],delta=.1)
    else:raise ValueError(arm)
    anchor=(delta[tri.numel():]/model.bound).square().mean();total=loss+.001*anchor
    if not torch.isfinite(total):raise FloatingPointError(arm)
    for group in opt.param_groups:group['lr']=3e-4*.5*(1+math.cos(math.pi*step/16384))
    opt.zero_grad(set_to_none=True);total.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
    return torch.stack((loss.detach(),anchor.detach(),norm.detach()))


def qualify():
    import torch
    from . import scale_models as sm
    started=time.monotonic();r=read(PREPREG);checked(r['source']);checked(r['models']);sm.setup();p,data=load_data();result={}
    folder=ROOT/'data/teacher-student-qualification-v1';folder.mkdir(exist_ok=True)
    for arm in ARMS:
        model=sm.ResidualLevels('shared',p['bound']).cuda();opt=sm.optimizer(model);tick=time.monotonic();loss=[]
        for i in range(256):
            loss.append(update(model,opt,data,i,arm))
            if i==127:sm.save_checkpoint(folder/(arm+'.pt'),model,opt,128)
        torch.cuda.synchronize();seconds=time.monotonic()-tick
        other=sm.ResidualLevels('shared',p['bound']).cuda();o=sm.optimizer(other);start=sm.restore(folder/(arm+'.pt'),other,o)
        for i in range(start,256):update(other,o,data,i,arm)
        assert all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items())
        result[arm]=dict(updates256_seconds=seconds,forecast_fit_seconds=seconds*64*2+60,numeric_restart_exact=True,
            mean_loss_anchor_gradient=torch.stack(loss).mean(0).cpu().tolist(),parameters=sum(v.numel() for v in model.parameters()))
        del model,opt,other,o;torch.cuda.empty_cache()
    immutable(QUAL,dict(status='complete',experiment_id='BDS-P2A-student-qualification-v1',registration=bind(PREPREG),preparation=bind(PREP),
        qualification_passed=True,arms=result,no_quality_outcomes=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def register_screen():
    from . import scale_models,student_evaluation,code_learning_screen,p1_evaluate
    from experiments.benchmark_20261019 import metrics,truth
    from experiments.scale_explained_20261026 import map_score
    from experiments.openalex_scale48_20261024 import public_source
    q=read(QUAL);assert q['qualification_passed'];assert all(a['forecast_fit_seconds']+45<300 for a in q['arms'].values())
    previous=read(PREPREG)
    immutable(REG,{**previous,'experiment_id':'BDS-P2A-student-screen-v1','created_utc':now(),
        'preparation':bind(PREP),'qualification':bind(QUAL),'preparation_registration':bind(PREPREG),
        'metric_source':bind(metrics.__file__),'truth_source':bind(truth.__file__),'rank_source':bind(map_score.__file__),
        'source_reader':bind(public_source.__file__),'uncertainty_source':bind(code_learning_screen.__file__),
        'primary':'Final coordinate/Huber/relative-angle minus native at each learned scale:6 B15 contrasts, useful margin.005,99.166667% paired family intervals. Both checkpoints and all six budgets retained. No all-level conjunction or promotion.',
        'mechanism':'Measure coordinate error, normalized relation Huber, fitted-view0 source recovery, held-view2 fitted/anchor recovery and global recovery separately.10% relational-error reduction is a mechanism margin only. Original teacher values remain frozen.',
        'population':'Original256 fit-view0 training contexts; validation-anchor contexts never supervise the residual. Historical overview may have seen their parent rows. External1024 exposed development queries versus1M references, onefitseed.',
        'stopping':'One fixed four-loss roster, common16384 successful updates; no reweighting from exposed results. New failure explanation requires one bounded separately registered diagnostic. Original P1 sharing gates unchanged.',
        'forecast':dict(per_arm_gpu_hard_seconds=300,per_arm_cpu_score_seconds=450,report_seconds=240,storage_gib=1.6,
            measured_fit_forecast={a:v['forecast_fit_seconds'] for a,v in q['arms'].items()})})
    sources=[__file__,scale_models.__file__,student_evaluation.__file__,code_learning_screen.__file__,p1_evaluate.__file__,
        public_source.__file__,metrics.__file__,truth.__file__,map_score.__file__,Path(__file__).with_name('common.py')]
    for arm in ARMS:
        fitout=ROOT/'fits'/f'teacher-student-{arm}-v1'/'fit.json';scoreout=ROOT/'scores/teacher-student-v1'/arm/'summary.json'
        job=spec('teacher-student-fit-'+arm+'-v1',MODULE+'.teacher_students',['fit',arm],threads=4,memory=10,seconds=300,gpu=True,disk=.3,
            fit=True,outputs=[fitout],card='P2A',experiment='BDS-P2A-student-screen-v1',registration=REG,sources=sources)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job)
        enqueue(spec('teacher-student-score-'+arm+'-v1',MODULE+'.teacher_students',['score',arm],threads=2,memory=8,seconds=450,disk=.1,
            outputs=[scoreout],card='P2A',experiment='BDS-P2A-student-screen-v1',registration=REG,sources=sources),dependencies=[dict(path=str(fitout),status='complete')])
    enqueue(spec('teacher-student-report-v1',MODULE+'.teacher_students',['report'],threads=2,memory=4,seconds=240,disk=.02,
        outputs=[OUT],card='P2A',experiment='BDS-P2A-student-screen-v1',registration=REG,sources=sources),dependencies=[dict(path=str(ROOT/'scores/teacher-student-v1'/a/'summary.json'),status='complete') for a in ARMS])


def fit(arm):
    import torch
    from . import scale_models as sm,student_evaluation as evaluation
    started=time.monotonic();r=read(REG)
    for k in ['source','models','evaluation']:checked(r[k])
    sm.setup();p,data=load_data();model=sm.ResidualLevels('shared',p['bound']).cuda();opt=sm.optimizer(model)
    folder=ROOT/'fits'/f'teacher-student-{arm}-v1';folder.mkdir(exist_ok=True);start=0
    if (folder/'latest.pt').exists():start=sm.restore(folder/'latest.pt',model,opt)
    tick=time.monotonic();trace=[];block=[]
    for step in range(start,16384):
        block.append(update(model,opt,data,step,arm))
        if (step+1)%1024==0:
            trace.append(dict(updates=step+1,mean_loss_anchor_gradient=torch.stack(block).mean(0).cpu().tolist()));block=[]
            sm.save_checkpoint(folder/'latest.pt',model,opt,step+1)
            if step+1 in [8192,16384]:sm.save_checkpoint(folder/f'step-{step+1}.pt',model,opt,step+1)
            write(folder/f'trace-through-{step+1}.json',trace)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick;del data,opt;torch.cuda.empty_cache()
    checkpoints={str(u):bind(folder/f'step-{u}.pt') for u in [8192,16384]}
    projections=evaluation.project(model,folder,r,p,checkpoints)
    immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,
        **projections,checkpoints=checkpoints,trace=trace,fit_seconds=fit_seconds,
        pair_schedule=p['artifacts']['pairs'],triplet_schedule=read(PREP)['artifacts']['third'],anchor_schedule=p['artifacts']['anchor_draws'],
        parameters=sum(a.numel() for a in model.parameters()),successful_updates=16384,pairs_per_level=8192*512,
        triplet_rows_per_update=1536,extra_angle_events=16384*512 if arm=='relative_angle' else 0,
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score(arm):
    from .student_evaluation import score as evaluate
    evaluate(REG,ROOT/'fits'/f'teacher-student-{arm}-v1'/'fit.json',ROOT/'scores/teacher-student-v1'/arm)


def report():
    from .code_learning_screen import interval
    from .scale_screen import relative_reduction
    r=read(REG);summaries={a:read(ROOT/'scores/teacher-student-v1'/a/'summary.json') for a in ARMS}
    cohort=read(checked(r['cohorts']));groups=np.load(checked(cohort['arrays']['identity_components']))
    contrasts={};mechanism={};decisions={}
    for step in ['8192','16384']:
        for level in ['1','2']:
            base=np.load(checked(summaries['native']['panels'][step][level]['arrays']['recall']))
            for arm in ARMS[1:]:
                a=np.load(checked(summaries[arm]['panels'][step][level]['arrays']['recall']));key=f'{arm} minus native step{step} level{level}'
                c=interval(a-base,groups,.05/6);contrasts[key]=c
                if step=='16384':decisions[key]='useful_margin_supported' if c['adjusted_ci'][0][0]>.005 else 'useful_margin_excluded_in_this_recipe' if c['adjusted_ci'][1][0]<.005 else 'unresolved'
            records={a:read(checked(summaries[a]['local'][step][level])) for a in ARMS}
            for role,view in [('fit',0),('fit',2),('validation',2)]:
                base=[a for a in records['native'] if a['role']==role and a['view']==view]
                for arm in ARMS[1:]:
                    a=[v for v in records[arm] if v['role']==role and v['view']==view];assert [v['index'] for v in a]==[v['index'] for v in base]
                    mechanism[f'{arm}-step{step}-level{level}-{role}-view{view}']=dict(
                        relative_huber_reduction=relative_reduction([v['normalized_relation_huber']['student'] for v in a],[v['normalized_relation_huber']['student'] for v in base]),
                        fitted_minus_native=interval(np.array([v['fitted_recall'] for v in a])-np.array([v['fitted_recall'] for v in base]),np.array([v['anchor'] for v in a])),
                        anchor_minus_native=interval(np.array([v['anchor_recall'] for v in a])-np.array([v['anchor_recall'] for v in base]),np.array([v['anchor'] for v in a])))
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        arms={a:bind(ROOT/'scores/teacher-student-v1'/a/'summary.json') for a in ARMS},primary=contrasts,mechanism=mechanism,
        decisions=dict(validity='Matched architecture, draws, rows, checkpoints and original teachers; exact overview and numerical restart qualification.',
            mechanism='Fitted coordinate/relation error, source recovery and unseen transfer measured separately.',utility=decisions,promotion='not_assessed'),
        limitations=['Direct native uses a matched context source-k15 sampler, not the earlier global native sampler.',
            'Different loss scales and pair/angle arithmetic are fixed recipe differences; one seed and conditional exposed-panel intervals.',
            'Historical overview already saw some internal validation rows; no newly supervised validation contexts or fresh confirmation.'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
