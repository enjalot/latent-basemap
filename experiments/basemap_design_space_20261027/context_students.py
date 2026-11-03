"""Context aggregation, direct display structure and an auxiliary collapse control."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .scale_models import ResidualLevels

PREPREG=ROOT/'registrations/context-student-preparation-v1.json'
PREP=ROOT/'reports/context-student-preparation-v1.json'
QUAL=ROOT/'reports/context-student-qualification-v1.json'
REG=ROOT/'registrations/context-student-screen-v1.json'
OUT=ROOT/'reports/context-student-screen-v1.json'
ARMS=['single','consensus','structure','auxiliary']


class ContextStudent(ResidualLevels):
    def __init__(self,bound):
        super().__init__('shared',bound);torch.manual_seed(2026102782);self.auxiliary=nn.Linear(512,32)

    def with_aux(self,x,level):
        emb=self.embedding.weight[level-1].expand(len(x),-1);h=torch.cat((x,emb),dim=1)
        for layer in list(self.heads[0])[:-1]:h=layer(h)
        return self.bound*torch.tanh(self.heads[0][-1](h)),self.auxiliary(h)


def register_prepare():
    from . import scale_models,student_evaluation,context_disagreement
    base=read(ROOT/'registrations/teacher-student-preparation-v1.json')
    immutable(PREPREG,dict(status='registered',experiment_id='BDS-P2B-student-preparation-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),base_models=bind(scale_models.__file__),evaluation=bind(student_evaluation.__file__),target_math=bind(context_disagreement.__file__),
        original_substrate=base['substrate'],teacher=base['teacher'],parent_contract=base['parent_contract'],parent_projection=base['parent_projection'],cohorts=base['cohorts'],
        disagreement=bind(ROOT/'reports/context-disagreement-v1.json'),pilot=bind(ROOT/'reports/pilot-substrate-v1.json'),
        question='Does teacher context aggregation improve transfer, and do direct source-structure or auxiliary variance/covariance terms add value beyond the exact consensus objective?',
        training='Only fit-anchor views0/1. Shared IDs are their intersection, without consulting view2. Retain every original context including collapsed teachers. Student receives only x and learned scale. Use the qualified shared512 architecture with an auxiliary32D linear readout included in every arm for matched capacity.',
        targets='Original row-normalized1/(1+(teacher_distance/training_teacher_scale)^2), diagonal zero. Preserve training-only per-size scales from the completed context diagnostic. Same map kernel with its fixed training parent scale defines student q.',
        controls=dict(single='KL(p0||q).',consensus='KL((p0+p1)/2||q).',
            two_target='Average KL(p0||q),KL(p1||q) is the same trainable cross-entropy plus a constant. Qualify explicit losses/gradients, then represent this exact control with the SAME consensus checkpoint. No duplicate unchanged fit and no new consistency-effect claim.',
            structure='Consensus plus Huber(delta.1) between direct map distances/parent_scale and original-source Euclidean distances/source_scale. Source scale is the median of fit-context median distances. Loss acts directly on displayed coordinates.',
            auxiliary='Structure plus variance hinge at standard deviation1 and off-diagonal covariance penalty on32D auxiliary outputs. The hidden encoder is shared with the map head; report auxiliary behavior separately. No uniform2D occupancy term.'),
        coefficients='Before any new quality outcome, calibrate each added coefficient to0.1 times the ratio of median consensus-gradient norm to its own median norm over16 fixed training contexts at initialization, using common model parameters excluding auxiliary readout. Clip coefficients to[.0001,100] and report clipping. Fixed thereafter; same.001 anchor displacement penalty in every arm.',
        schedule='Reuse16384 alternating size/context selections and32 fixed-anchor draws. Forward all shared IDs, padded to256, plus32 anchors in every arm. Same architecture/initialization/update count andAdamW3e-4/cosine16384,FP32.8192/16384 checkpoints. Pair/event counts differ from P2A; no isolated loss-only cross-study claim.',
        qualification='Exact numeric checkpoint restart, finite losses/gradients, explicit two-target/consensus scalar identity and gradient parity, deterministic pointwise self-consistency zero. Only training contexts calibrate coefficients. Measure256 updates per arm before admission.',
        forecast=dict(preparation_cpu_wall_seconds=600,threads=4,new_storage_gib=.3,qualification_gpu_hard_seconds=180)))
    sources=[__file__,scale_models.__file__,student_evaluation.__file__,context_disagreement.__file__,Path(__file__).with_name('common.py')]
    enqueue(spec('context-student-prepare-v1',MODULE+'.context_students',['prepare'],threads=4,memory=6,seconds=600,disk=.3,
        outputs=[PREP],card='P2B',experiment='BDS-P2B-student-preparation-v1',registration=PREPREG,sources=sources))
    job=spec('context-student-qualify-v1',MODULE+'.context_students',['qualify'],threads=4,memory=8,seconds=180,gpu=True,disk=.03,
        outputs=[QUAL],card='P2B',experiment='BDS-P2B-student-preparation-v1',registration=PREPREG,sources=sources)
    job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,dependencies=[dict(path=str(PREP),status='complete')])


def prepare():
    from .context_disagreement import affinity
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(PREPREG);checked(r['source']);old=read(checked(r['original_substrate']));pilot=read(checked(r['pilot']))
    teacher=read(checked(r['teacher']));records={a['index']:a for a in teacher['records']};meta=read(checked(pilot['arrays']['contexts_metadata']))
    oldrows=np.load(checked(old['artifacts']['parent_positions']));oldx=np.load(checked(old['artifacts']['unit_features']))
    oldstandard=np.load(checked(old['artifacts']['standard_features']));oldparent=np.load(checked(old['artifacts']['parent_coordinates']))
    oldanchors=np.load(checked(old['artifacts']['anchor_indices']));draws=np.load(checked(old['artifacts']['context_draws']));adraws=np.load(checked(old['artifacts']['anchor_draws']))
    calibration=read(checked(r['disagreement']))['calibration'];contexts=[];source_scales={32:[],256:[]}
    with threadpool_limits(limits=4):
        for m in meta:
            if m['status']!='complete' or m['role']!='fit':continue
            arrays=[np.load(checked(records[i]['arrays'])) for i in m['context_indices'][:2]]
            common=np.intersect1d(arrays[0]['rows'][1:],arrays[1]['rows'][1:]);z=[]
            for a in arrays:
                lookup={int(v):i for i,v in enumerate(a['rows'][1:])};z.append(a['teacher_reference_coordinates'][[lookup[int(v)] for v in common]])
            indices=np.searchsorted(oldrows,common);assert np.array_equal(oldrows[indices],common)
            x=oldx[indices];d=np.sqrt(np.maximum(0,2-2*x@x.T));positive=d[np.triu_indices(len(d),1)];positive=positive[positive>0]
            source_scales[m['size']].append(float(np.median(positive)))
            contexts.append(dict(index=m['context_indices'][0],anchor=m['anchor'],size=m['size'],rows=common,z=z,source_distances=d))
    assert len(contexts)==256
    source_scales={s:float(np.median(v)) for s,v in source_scales.items()};union=np.unique(np.concatenate([oldrows[oldanchors]]+[c['rows'] for c in contexts]))
    where=np.searchsorted(oldrows,union);assert np.array_equal(oldrows[where],union)
    rows=np.zeros((256,256),np.int32);sizes=np.empty(256,np.int32);counts=np.empty(256,np.int32)
    p0=np.zeros((256,256,256),np.float32);p1=np.zeros_like(p0);source_distance=np.zeros_like(p0)
    lookup={c['index']:i for i,c in enumerate(contexts)}
    for i,c in enumerate(contexts):
        n=len(c['rows']);assert 2<=n<=256;rows[i,:n]=np.searchsorted(union,c['rows']);sizes[i]=c['size'];counts[i]=n
        scale=calibration[str(c['size'])]['teacher_median_scale'];p0[i,:n,:n]=affinity(c['z'][0],scale);p1[i,:n,:n]=affinity(c['z'][1],scale)
        source_distance[i,:n,:n]=c['source_distances']/source_scales[c['size']]
    folder=ROOT/'data/context-student-v1';folder.mkdir(exist_ok=False);artifacts={}
    values=dict(parent_positions=union,unit_features=oldx[where],standard_features=oldstandard[where],parent_coordinates=oldparent[where],
        context_rows=rows,context_sizes=sizes,context_counts=counts,p0=p0,p1=p1,source_distances=source_distance,
        context_draws=np.array([lookup[int(v)] for v in draws],np.int32),anchor_draws=np.searchsorted(union,oldrows[adraws]).astype(np.int32))
    for name,a in values.items():path=folder/(name+'.npy');np.save(path,a);artifacts[name]=bind(path)
    artifacts['feature-transform']=old['artifacts']['feature-transform'];write(folder/'contexts.json',[{k:c[k] for k in ['index','anchor','size']} for c in contexts])
    artifacts['contexts']=bind(folder/'contexts.json')
    immutable(PREP,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(PREPREG),artifacts=artifacts,
        training_scales=old['training_scales'],bound=old['bound'],rows=len(union),training_contexts=256,
        context_calibration=calibration,source_scales={str(k):v for k,v in source_scales.items()},shared_id_count_range=[int(counts.min()),int(counts.max())],
        training_selection_uses_only_views01=True,padded_width=256,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def load_data():
    p=read(PREP);data={}
    for key in ['standard_features','parent_coordinates','context_rows','context_sizes','context_counts','p0','p1','source_distances','context_draws','anchor_draws']:
        a=np.load(checked(p['artifacts'][key]));data[key]=torch.from_numpy(a.astype(np.int64) if np.issubdtype(a.dtype,np.integer) else a).cuda()
    data['scales']={int(k):v['parent_median_scale'] for k,v in p['context_calibration'].items()};return p,data


def losses(model,data,step):
    context=int(data['context_draws'][step]);size=int(data['context_sizes'][context]);n=int(data['context_counts'][context]);level=1 if size==256 else 2
    indices=torch.cat((data['context_rows'][context],data['anchor_draws'][step]));delta,aux=model.with_aux(data['standard_features'][indices],level)
    coords=data['parent_coordinates'][indices]+delta;z=coords[:n];d2=(z[:,None]-z[None,:]).square().sum(-1)
    mask=~torch.eye(n,dtype=torch.bool,device='cuda');kernel=1/(1+d2/data['scales'][size]**2);kernel=kernel*mask
    q=kernel/kernel.sum(1,keepdim=True);logq=torch.log(q.clamp_min(1e-12));p0=data['p0'][context,:n,:n];p1=data['p1'][context,:n,:n];mean=(p0+p1)/2
    single=-(p0*logq).sum()/n;consensus=-(mean*logq).sum()/n
    distance=torch.sqrt(d2.clamp_min(1e-12))/data['scales'][size]
    structural=F.huber_loss(distance[mask],data['source_distances'][context,:n,:n][mask],delta=.1)
    a=aux[:n];center=a-a.mean(0);std=torch.sqrt(a.var(0,unbiased=True)+1e-4);cov=center.T@center/(n-1)
    auxiliary=F.relu(1-std).mean()+(cov-torch.diag(torch.diag(cov))).square().sum()/32
    anchor=(delta[256:]/model.bound).square().mean()
    return dict(single=single,consensus=consensus,structure=structural,auxiliary=auxiliary,anchor=anchor,
        p0=p0,p1=p1,mean=mean,logq=logq,n=n,aux_std=std.mean())


def update(model,opt,data,step,arm,coefficients):
    a=losses(model,data,step);loss=a['single' if arm=='single' else 'consensus']+.001*a['anchor']
    if arm in ['structure','auxiliary']:loss+=coefficients['structure']*a['structure']
    if arm=='auxiliary':loss+=coefficients['auxiliary']*a['auxiliary']
    if not torch.isfinite(loss):raise FloatingPointError(arm)
    for group in opt.param_groups:group['lr']=3e-4*.5*(1+math.cos(math.pi*step/16384))
    opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True);opt.step()
    return torch.stack((a['single'].detach(),a['consensus'].detach(),a['structure'].detach(),a['auxiliary'].detach(),a['anchor'].detach(),norm.detach()))


def qualify():
    from . import scale_models as sm
    started=time.monotonic();r=read(PREPREG);checked(r['source']);sm.setup();p,data=load_data()
    model=ContextStudent(p['bound']).cuda();parameters=[v for k,v in model.named_parameters() if not k.startswith('auxiliary.')];norms={k:[] for k in ['consensus','structure','auxiliary']};identity_errors=[];gradient_errors=[]
    for step in range(16):
        loss=losses(model,data,step)
        for k in norms:
            grad=torch.autograd.grad(loss[k],parameters,retain_graph=True,allow_unused=True);norms[k].append(float(torch.sqrt(sum(g.square().sum() for g in grad if g is not None))))
        p0,p1,mean,logq=[loss[k].double() for k in ['p0','p1','mean','logq']];n=loss['n']
        kl=lambda a:((a*(torch.log(a.clamp_min(1e-30))-logq)).sum()/n)
        js=((p0*(torch.log(p0.clamp_min(1e-30))-torch.log(mean.clamp_min(1e-30)))).sum()+(p1*(torch.log(p1.clamp_min(1e-30))-torch.log(mean.clamp_min(1e-30)))).sum())/(2*n)
        error=float(torch.abs((kl(p0)+kl(p1))/2-kl(mean)-js));identity_errors.append(error);assert error<1e-6
        l=loss['logq'];two=-(loss['p0']*l+loss['p1']*l).sum()/(2*n)
        g1=torch.autograd.grad(two,parameters,retain_graph=True,allow_unused=True);g2=torch.autograd.grad(loss['consensus'],parameters,allow_unused=True)
        error=max(float(torch.max(torch.abs(a-b))) for a,b in zip(g1,g2) if a is not None);gradient_errors.append(error);assert error<1e-5
    raw={k:.1*np.median(norms['consensus'])/np.median(norms[k]) for k in ['structure','auxiliary']};assert all(np.isfinite(v) and v>0 for v in raw.values())
    coefficients={k:float(np.clip(v,.0001,100)) for k,v in raw.items()};results={};folder=ROOT/'data/context-student-qualification-v1';folder.mkdir(exist_ok=True)
    for arm in ARMS:
        model=ContextStudent(p['bound']).cuda();opt=sm.optimizer(model);tick=time.monotonic();values=[]
        for i in range(256):
            values.append(update(model,opt,data,i,arm,coefficients))
            if i==127:sm.save_checkpoint(folder/(arm+'.pt'),model,opt,128)
        torch.cuda.synchronize();seconds=time.monotonic()-tick
        other=ContextStudent(p['bound']).cuda();o=sm.optimizer(other);start=sm.restore(folder/(arm+'.pt'),other,o)
        for i in range(start,256):update(other,o,data,i,arm,coefficients)
        assert all(torch.equal(v,other.state_dict()[k]) for k,v in model.state_dict().items())
        with torch.inference_mode():
            x=data['standard_features'][:256];assert torch.equal(model(x,1),model(x,1))
        results[arm]=dict(exact_restart=True,updates256_seconds=seconds,forecast16384_seconds=seconds*128+60,
            parameters=sum(v.numel() for v in model.parameters()),mean_single_consensus_structure_aux_anchor_gradient=torch.stack(values).mean(0).cpu().tolist())
        del model,opt,other,o;torch.cuda.empty_cache()
    immutable(QUAL,dict(status='complete',experiment_id='BDS-P2B-student-qualification-v1',registration=bind(PREPREG),preparation=bind(PREP),
        qualification_passed=True,coefficients=coefficients,unclipped_coefficients=raw,calibration_gradient_norms=norms,
        max_two_target_consensus_scalar_identity_error=max(identity_errors),max_gradient_error=max(gradient_errors),
        exact_self_consistency_zero=True,two_target_control='Exactly represented by consensus optimizer/checkpoint after algebraic aggregation; no new consistency mechanism.',
        arms=results,no_quality_outcomes=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def register_screen():
    from . import scale_models,student_evaluation,code_learning_screen,p1_evaluate,context_disagreement
    from experiments.benchmark_20261019 import metrics,truth
    from experiments.scale_explained_20261026 import map_score
    from experiments.openalex_scale48_20261024 import public_source
    q=read(QUAL);assert q['qualification_passed'];assert all(v['forecast16384_seconds']+60<360 for v in q['arms'].values())
    immutable(REG,{**read(PREPREG),'experiment_id':'BDS-P2B-student-screen-v1','created_utc':now(),'substrate':bind(PREP),'qualification':bind(QUAL),
        'coefficients':q['coefficients'],'primary':'Final consensus minus single, structure minus consensus, auxiliary minus structure, each learned level:6 global B15 contrasts, useful margin.005,99.166667% paired family intervals. Preserve both checkpoints/all six budgets.',
        'mechanism':'Held view2 KL error on corresponding IDs, relative10% mechanism margin, plus direct source-distance error and auxiliary std/rank. Evaluate source recovery on full original contexts and global references separately. A deterministic student disagrees with itself by zero; that is not the measured benefit.',
        'two_target_control':'The mean-target checkpoint is also the exact aggregated two-target control. Explicit target/log-loss and gradient parity are qualified; report aggregation only.',
        'stopping':'One fixed roster and common horizon. No EMA/context encoder, coefficient sweep or alternate teacher. Structural/auxiliary failure remains scoped to calibrated recipe.',
        'forecast':dict(per_fit_gpu_hard_seconds=360,per_score_cpu_wall_seconds=600,report_seconds=240,new_storage_gib=1.6)})
    sources=[__file__,scale_models.__file__,student_evaluation.__file__,code_learning_screen.__file__,p1_evaluate.__file__,context_disagreement.__file__,metrics.__file__,truth.__file__,map_score.__file__,public_source.__file__,Path(__file__).with_name('common.py')]
    for arm in ARMS:
        fitout=ROOT/'fits'/f'context-student-{arm}-v1'/'fit.json';scoreout=ROOT/'scores/context-student-v1'/arm/'context-summary.json'
        job=spec(f'context-student-fit-{arm}-v1',MODULE+'.context_students',['fit',arm],threads=4,memory=10,seconds=360,gpu=True,disk=.3,fit=True,
            outputs=[fitout],card='P2B',experiment='BDS-P2B-student-screen-v1',registration=REG,sources=sources)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job)
        enqueue(spec(f'context-student-score-{arm}-v1',MODULE+'.context_students',['score',arm],threads=2,memory=8,seconds=600,disk=.1,
            outputs=[scoreout],card='P2B',experiment='BDS-P2B-student-screen-v1',registration=REG,sources=sources),dependencies=[dict(path=str(fitout),status='complete')])
    enqueue(spec('context-student-report-v1',MODULE+'.context_students',['report'],threads=2,memory=4,seconds=240,disk=.02,
        outputs=[OUT],card='P2B',experiment='BDS-P2B-student-screen-v1',registration=REG,sources=sources),dependencies=[dict(path=str(ROOT/'scores/context-student-v1'/a/'context-summary.json'),status='complete') for a in ARMS])


def fit(arm):
    from . import scale_models as sm,student_evaluation
    started=time.monotonic();r=read(REG);checked(r['source']);sm.setup();p,data=load_data();model=ContextStudent(p['bound']).cuda();opt=sm.optimizer(model)
    folder=ROOT/'fits'/f'context-student-{arm}-v1';folder.mkdir(exist_ok=True);start=sm.restore(folder/'latest.pt',model,opt) if (folder/'latest.pt').exists() else 0
    tick=time.monotonic();block=[];trace=[]
    for i in range(start,16384):
        block.append(update(model,opt,data,i,arm,r['coefficients']))
        if (i+1)%1024==0:
            trace.append(dict(updates=i+1,mean_single_consensus_structure_aux_anchor_gradient=torch.stack(block).mean(0).cpu().tolist()));block=[]
            sm.save_checkpoint(folder/'latest.pt',model,opt,i+1)
            if i+1 in [8192,16384]:sm.save_checkpoint(folder/f'step-{i+1}.pt',model,opt,i+1)
            write(folder/f'trace-through-{i+1}.json',trace)
    torch.cuda.synchronize();fit_seconds=time.monotonic()-tick;del data,opt;torch.cuda.empty_cache()
    checkpoints={str(u):bind(folder/f'step-{u}.pt') for u in [8192,16384]};projections=student_evaluation.project(model,folder,r,p,checkpoints)
    rows=np.load(checked(projections['context_positions']));pilot=read(checked(r['pilot']));pr=read(checked(pilot['registration']));raw=np.load(checked(pr['gathered_vectors']),mmap_mode='r')
    transform=np.load(checked(p['artifacts']['feature-transform']));x=np.asarray(raw[rows],np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True);x=(x-transform['mean'])/transform['std'];aux={}
    for step,binding in checkpoints.items():
        model.load_state_dict(torch.load(checked(binding),map_location='cuda',weights_only=False)['model']);aux[step]={}
        for level in [1,2]:
            output=[]
            with torch.inference_mode():
                for begin in range(0,len(x),8192):
                    part=torch.from_numpy(x[begin:begin+8192]).cuda();padded=torch.zeros((8192,768),device='cuda');padded[:len(part)]=part
                    output.append(model.with_aux(padded,level)[1][:len(part)].cpu().numpy())
            path=folder/f'aux-{step}-level{level}.npy';np.save(path,np.concatenate(output));aux[step][str(level)]=bind(path)
    immutable(folder/'fit.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),arm=arm,**projections,
        auxiliary_maps=aux,checkpoints=checkpoints,trace=trace,fit_seconds=fit_seconds,successful_updates=16384,
        actual_training_rows=p['rows'],context_schedule=p['artifacts']['context_draws'],anchor_schedule=p['artifacts']['anchor_draws'],
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def score(arm):
    from . import student_evaluation
    from .context_disagreement import affinity,kl,distances
    from .code_learning_screen import interval
    from threadpoolctl import threadpool_limits
    folder=ROOT/'scores/context-student-v1'/arm;fp=ROOT/'fits'/f'context-student-{arm}-v1'/'fit.json'
    if not (folder/'summary.json').exists():student_evaluation.score(REG,fp,folder)
    started=time.monotonic();r=read(REG);p=read(PREP);f=read(fp);teacher=read(checked(r['teacher']));records={v['index']:v for v in teacher['records']}
    pilot=read(checked(r['pilot']));meta=read(checked(pilot['arrays']['contexts_metadata']));pr=read(checked(pilot['registration']));raw=np.load(checked(pr['gathered_vectors']),mmap_mode='r')
    positions=np.load(checked(f['context_positions']));parent=np.load(checked(f['context_parent']));result=[]
    with threadpool_limits(limits=2):
        for step in ['8192','16384']:
            for level,size in [('1',256),('2',32)]:
                coordinates=np.load(checked(f['context_maps'][step][level]));aux=np.load(checked(f['auxiliary_maps'][step][level]))
                for m in meta:
                    if m['status']!='complete' or m['size']!=size:continue
                    arrays=[np.load(checked(records[i]['arrays'])) for i in m['context_indices']]
                    common=sorted(set(arrays[0]['rows'][1:])&set(arrays[1]['rows'][1:])&set(arrays[2]['rows'][1:]))
                    z=[]
                    for a in arrays:
                        lookup={int(v):i for i,v in enumerate(a['rows'][1:])};z.append(a['teacher_reference_coordinates'][[lookup[v] for v in common]])
                    ix=np.searchsorted(positions,common);assert np.array_equal(positions[ix],common);c=coordinates[ix];b=parent[ix]
                    calibration=p['context_calibration'][str(size)];target=[affinity(v,calibration['teacher_median_scale']) for v in z]
                    q=affinity(c,calibration['parent_median_scale']);parentq=affinity(b,calibration['parent_median_scale'])
                    x=np.asarray(raw[common],np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True);sd=np.sqrt(np.maximum(0,2-2*x@x.T))/p['source_scales'][str(size)]
                    mask=~np.eye(len(common),dtype=bool);error=np.abs(distances(c)/calibration['parent_median_scale']-sd)
                    h=aux[ix].astype(np.float64);std=np.std(h,axis=0,ddof=1);center=h-h.mean(0);cov=center.T@center/(len(h)-1);eig=np.maximum(np.linalg.eigvalsh(cov),0)
                    result.append(dict(step=step,level=level,role=m['role'],anchor=m['anchor'],size=size,common_ids=len(common),
                        heldout_third_kl=kl(target[2],q),parent_heldout_third_kl=kl(target[2],parentq),
                        training_view_mean_kl=(kl(target[0],q)+kl(target[1],q))/2,
                        direct_source_structure_huber=float(np.where(error[mask]<=.1,.5*error[mask]**2,.1*(error[mask]-.05)).mean()),
                        auxiliary_mean_std=float(std.mean()),auxiliary_min_std=float(std.min()),
                        auxiliary_effective_rank=float(eig.sum()**2/max(float(eig@eig),1e-30)),display_exact_collisions=len(c)-len(np.unique(c,axis=0))))
    path=folder/'context-records.json';write(path,result)
    immutable(folder/'context-summary.json',dict(status='complete',registration=bind(REG),profile=bind(folder/'summary.json'),records=bind(path),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


def report():
    from .code_learning_screen import interval
    from .scale_screen import relative_reduction
    r=read(REG);summaries={a:read(ROOT/'scores/context-student-v1'/a/'context-summary.json') for a in ARMS}
    profiles={a:read(checked(s['profile'])) for a,s in summaries.items()};records={a:read(checked(s['records'])) for a,s in summaries.items()}
    groups=np.load(checked(read(checked(r['cohorts']))['arrays']['identity_components']));contrasts={};mechanism={};decisions={}
    for step in ['8192','16384']:
        for level in ['1','2']:
            for candidate,control in [('consensus','single'),('structure','consensus'),('auxiliary','structure')]:
                a=np.load(checked(profiles[candidate]['panels'][step][level]['arrays']['recall']));b=np.load(checked(profiles[control]['panels'][step][level]['arrays']['recall']))
                key=f'{candidate} minus {control} step{step} level{level}';c=interval(a-b,groups,.05/6);contrasts[key]=c
                if step=='16384':decisions[key]='useful_margin_supported' if c['adjusted_ci'][0][0]>.005 else 'useful_margin_excluded_in_this_recipe' if c['adjusted_ci'][1][0]<.005 else 'unresolved'
                for role in ['fit','validation']:
                    av=[v for v in records[candidate] if v['step']==step and v['level']==level and v['role']==role]
                    bv=[v for v in records[control] if v['step']==step and v['level']==level and v['role']==role];assert [v['anchor'] for v in av]==[v['anchor'] for v in bv]
                    mechanism[key+' '+role]=dict(relative_heldout_kl_reduction=relative_reduction([v['heldout_third_kl'] for v in av],[v['heldout_third_kl'] for v in bv]),
                        source_structure_delta=interval(np.array([v['direct_source_structure_huber'] for v in av])-np.array([v['direct_source_structure_huber'] for v in bv]),np.array([v['anchor'] for v in av])),
                        auxiliary_std_means=[float(np.mean([v['auxiliary_mean_std'] for v in values])) for values in [av,bv]],
                        auxiliary_rank_means=[float(np.mean([v['auxiliary_effective_rank'] for v in values])) for values in [av,bv]])
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        arms={a:bind(ROOT/'scores/context-student-v1'/a/'context-summary.json') for a in ARMS},primary=contrasts,mechanism=mechanism,
        two_target_control=dict(equivalent_to='consensus',qualification=r['qualification'],interpretation='Target aggregation with identical trainable objective; self-consistency is trivially zero.'),
        decisions=dict(validity='Training-only context intersection/calibration; qualified optimizer restart; explicit consensus equivalence and retained full eligibility.',
            mechanism='Held-third-context KL, direct display-source structure and auxiliary std/rank measured separately.',utility=decisions,promotion='not_assessed'),
        limitations=['One fit seed and original frozen teacher recipe; no context encoder or EMA teacher.',
            'P2B shares fewer training IDs than P2A and changes relation objective/sampler; only within-roster contrasts isolate interventions.',
            'Auxiliary variance/rank is not display fidelity; common-ID small-context B15 would saturate, so full-context and global profiles remain utility readouts.'],completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
