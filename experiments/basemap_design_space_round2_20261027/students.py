"""Matched teacher mechanism factorial and calibrated diffusion students."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,setup,normalized
from . import models
import sys,time
import numpy as np
ARMS={'teacher':['native','relational','frame','anchor','frame_anchor'],
      'propagation':['native','raw_distinct','cal_distinct','cal_distinct_bias','cal_average_bias']}
HORIZON=32768

def regpath(kind):return ROOT/'registrations'/(kind+'-students-v1.json')
def register(kind):
    from . import panels
    from experiments.basemap_design_space_20261027 import scale_models
    reg=regpath(kind)
    immutable(reg,dict(status='registered',experiment_id='BDS-R2-'+kind+'-students-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),models=bind(models.__file__),evaluation=bind(panels.__file__),checkpoint=bind(scale_models.__file__),arms=ARMS[kind],datasets=DATASETS,
      teacher_hypothesis='2x2 factorial among relation-only, context-frame coordinate supervision, dense parent anchors, and both; native source15 target is a matched context/pair/schedule control. Frame/anchor effects on local fit versus full-reference generalization distinguish inconsistent local coordinates and outsider placement. Coverage explicit.',
      propagation_hypothesis='Original distinct time16/time1 targets, prevalence-calibrated distinct targets with fixed native kernel, calibrated distinct targets with learned per-level logit bias, and calibrated averaged targets with learned bias. Native target control. The two learned levels share actual weights plus distinct embeddings; averaged target control distinguishes target differences from scale naming. No self-consistency objective.',
      training='Same source65,536 selected rows, normalized then per-dimension training-only standardization. One seed2026102795;512x512SiLU MLP with16D level embedding, zero final layer. One learned teacher level; two conditioned propagation levels. Delta bound=.25 training nativeR95. Original overview is an unchanged coordinate cache. AdamW3e-4/.01WD, cosine32768 successful updates,512 pairs/update,512 random anchors. Fixed16384/32768 checkpoints; no model selection between them. Each arm same RNG draws.',
      teacher_objective='512 contexts uniform each update; random nonself reference pair per sample. Huber relative distance delta.1 normalized by each native context RMS radius. Frame adds.5 coordinateMSE in that frame. Dense-anchor variants add.1 mean squared delta/nativeR95; others.001. Native target is membership in source15 neighbors, same context-pair distribution. Report positive fraction and examples seen.',
      propagation_objective='BCE of native q=1/(1+a*d²^b); optional learned level-specific additive logit bias. Raw/cal targets from fixed training pairs; t16 medium andt1 fine, or their arithmetic mean at both levels. Bias modifies calibration, not ranking for a fixed geometry. Add.001 parent movement penalty. Constant predictor uses training target prevalence for both fitted and dev pair evaluations.',
      qualification='Exact16 uninterrupted updates versus8/checkpoint/reload/8 for all arms; finite gradients, nonzero learned effects, overview identity and scale outputs. Time256 updates; each720s production cap and forecast safety2 required. No numerical fit admitted before qualification receipt.',
      evaluation_profile='All four frozen query/reference panels:256 historical fitted training queries and1024 exposed dev versus training/heldout65,536 references. Full profiles, saved per-query arrays, density/tails, movement. Mechanism pair losses report fitted and held dev separately. Fit support is not a1M-reference production test. Fit/native source exposure kept explicit.',
      primary='Development B15 andB250 paired contrasts against native control, query identity-family99.5% intervals across10 tests per dataset/question. UsefulB15>.005; B250 allowance>-.005. These diagnose utility of this recipe, not promotion. Nativefrozen and fitted-training endpoints descriptive. No seed or dataset-universality inference.',
      propagation_mechanism='Beat training-mean constant in fitted KL by10% and preserve useful scale ordering; compare calibrated minusraw and bias minusfixed. Average-vs-distinct differences and actual level disagreement separately reported. Failed constant test motivates a registered free-coordinate diagnostic, not more unchanged network training.',
      stopping='One fixed roster and horizon; no outcome-tuned loss weights. If qualification fails, one implementation repair ID; if mechanism remains ambiguous, one changed-hypothesis diagnostic after all four directions initial investigation. No replication phase.',
      forecast=dict(qualification_gpu_seconds_each=300,fit_gpu_seconds_each=720,score_cpu_seconds_each=600,threads=4,score_threads=2,host_gib=12,new_disk_gib=.9,total_gpu_h_upper=3.25,total_cpu_h_upper=25)))
    for ds in DATASETS:
        out=ROOT/'reports'/f'{kind}-qualification-{ds}.json'
        j=spec(f'06-{kind}-qualify-{ds}',MODULE+'.students',['qualify',kind,ds],threads=4,memory=12,seconds=300,gpu=True,disk=.03,fit=True,outputs=[out],card='P2A' if kind=='teacher' else 'P3',experiment='BDS-R2-'+kind+'-students-v1',registration=reg,sources=[__file__,models.__file__,panels.__file__,scale_models.__file__,Path(__file__).with_name('substrate.py'),Path(__file__).with_name('common.py')])
        j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        deps=[dict(path=str(ROOT/'data'/ds/(('teachers' if kind=='teacher' else 'propagation')+'.json')),status='complete'),dict(path=str(ROOT/'data'/ds/'native.json'),status='complete')]
        enqueue(j,deps)

def load(kind,ds):
    import torch
    f=ROOT/'data'/ds;a=read(f/'audit.json');native=read(f/'native.json');x=normalized(np.load(checked(a['artifacts']['train_2m']['raw'])));mean=x.mean(0);std=np.maximum(x.std(0),1e-5);base=np.load(checked(native['maps']['train_2m']));radius=float(np.quantile(np.linalg.norm(base-np.median(base,axis=0),axis=1),.95));rel=np.load(f/'relations.npz')
    data=dict(x=torch.as_tensor((x-mean)/std,device='cuda'),base=torch.as_tensor(base,device='cuda'),near=torch.as_tensor(rel['fit_nearest'],device='cuda'),radius=radius,a=native['a'],b=native['b'])
    if kind=='teacher':
        teacher=read(f/'teachers.json');contexts=rel['fit_contexts'];targets=np.stack([np.load(checked(v))['aligned_teacher'] for v in teacher['contexts'][:512]])
        scales=np.sqrt(np.mean((base[contexts]-base[contexts].mean(1,keepdims=True))**2,axis=(1,2))).clip(1e-5)
        data.update(contexts=torch.as_tensor(contexts,device='cuda'),teacher=torch.as_tensor(targets,device='cuda'),context_scale=torch.as_tensor(scales,device='cuda'))
    else:
        p=np.load(checked(read(f/'propagation.json')['arrays']));data['pairs']=torch.as_tensor(rel['fit_pairs'],device='cuda').long()
        for tag in ['raw','cal']:
            for t in [1,16]:data[tag+str(t)]=torch.as_tensor(p['fit_'+tag+'_t'+str(t)],device='cuda')
    return data,mean,std

def build(data,kind,arm):
    m=models.Detail(data['x'].shape[1],data['radius']*.25,1 if kind=='teacher' else 2,bias=arm.endswith('_bias')).cuda();return m,models.optimizer(m)

def qualify(kind,ds):
    import torch
    from experiments.basemap_design_space_20261027.scale_models import save_checkpoint,restore
    started=time.monotonic();setup();data,mean,std=load(kind,ds);results={};folder=ROOT/'audits'/f'{kind}-qualification-{ds}';folder.mkdir(exist_ok=True)
    for arm in ARMS[kind]:
        m,o=build(data,kind,arm);initial=torch.get_rng_state();initialcuda=torch.cuda.get_rng_state_all()
        for i in range(8):models.trainstep(m,o,data,i,kind,arm,HORIZON)
        path=folder/(arm+'.pt');save_checkpoint(path,m,o,8)
        for i in range(8,16):models.trainstep(m,o,data,i,kind,arm,HORIZON)
        expected={k:v.detach().clone() for k,v in m.state_dict().items()};restore(path,m,o)
        for i in range(8,16):models.trainstep(m,o,data,i,kind,arm,HORIZON)
        assert all(torch.equal(v,m.state_dict()[k]) for k,v in expected.items());tick=time.monotonic()
        for i in range(16,272):models.trainstep(m,o,data,i,kind,arm,HORIZON)
        torch.cuda.synchronize();elapsed=time.monotonic()-tick;forecast=elapsed/256*HORIZON*2
        assert forecast<680,(kind,ds,arm,forecast)
        results[arm]=dict(exact_checkpoint_replay=True,forecast_fit_seconds_safety2=forecast,parameters=sum(p.numel() for p in m.parameters()),sample_delta_max=float(m(data['x'][:256],0).abs().max()),levels=m.levels)
    out=ROOT/'reports'/f'{kind}-qualification-{ds}.json';immutable(out,dict(status='complete',qualification_passed=True,experiment_id='BDS-R2-'+kind+'-students-v1',registration=bind(regpath(kind)),results=results,elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    admit(kind,ds)

def admit(kind,ds):
    from . import panels
    from experiments.basemap_design_space_20261027 import scale_models
    qual=ROOT/'reports'/f'{kind}-qualification-{ds}.json';q=read(qual);assert q['qualification_passed'];sources=[__file__,models.__file__,panels.__file__,scale_models.__file__,Path(__file__).with_name('substrate.py'),Path(__file__).with_name('common.py')]
    for arm in ARMS[kind]:
        folder=ROOT/'fits'/f'{kind}-{ds}-{arm}';out=folder/'fit.json';common=dict(card='P2A' if kind=='teacher' else 'P3',experiment='BDS-R2-'+kind+'-students-v1',registration=regpath(kind),sources=sources)
        j=spec(f'07-{kind}-fit-{ds}-{arm}',MODULE+'.students',['fit',kind,ds,arm],threads=4,memory=12,seconds=720,disk=.055,gpu=True,fit=True,outputs=[out],**common);j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(j,[dict(path=str(qual),status='complete')])
        enqueue(spec(f'08-{kind}-score-{ds}-{arm}',MODULE+'.student_scores',['run',kind,ds,arm],threads=2,memory=10,seconds=600,disk=.015,outputs=[ROOT/'scores'/f'{kind}-{ds}-{arm}.json'],**{**common,'sources':sources+[Path(__file__).with_name('student_scores.py')]}),[dict(path=str(out),status='complete'),dict(path=str(ROOT/'data'/ds/'panels.json'),status='complete')])

def fit(kind,ds,arm):
    import torch
    from experiments.basemap_design_space_20261027.scale_models import save_checkpoint,restore,forward_fixed
    started=time.monotonic();setup();data,mean,std=load(kind,ds);m,o=build(data,kind,arm);folder=ROOT/'fits'/f'{kind}-{ds}-{arm}';folder.mkdir(exist_ok=True);start=0
    if (folder/'latest.pt').exists():start=restore(folder/'latest.pt',m,o)
    trace=[];checkpoints={};block=[]
    for step in range(start,HORIZON):
        block.append(models.trainstep(m,o,data,step,kind,arm,HORIZON))
        if (step+1)%2048==0:
            trace.append(dict(step=step+1,mean=torch.stack(block).mean(0).cpu().tolist()));block=[];save_checkpoint(folder/'latest.pt',m,o,step+1);write(folder/'progress.json',dict(step=step+1,trace=trace,updated_utc=now()))
        if step+1 in [16384,32768]:
            path=folder/f'model-{step+1}.pt';torch.save(m.state_dict(),path);checkpoints[str(step+1)]=bind(path)
    maps={};a=read(ROOT/'data'/ds/'audit.json');n=read(ROOT/'data'/ds/'native.json')
    for role,entry in a['artifacts'].items():
        x=(normalized(np.load(checked(entry['raw'])))-mean)/std;base=np.load(checked(n['maps'][role]));maps[role]={}
        for level in range(m.levels):
            # Fixed batches avoid inference precision changing with query/reference roster.
            delta=np.empty((len(x),2),np.float32)
            with torch.inference_mode():
                for begin in range(0,len(x),8192):
                    part=x[begin:begin+8192];pad=part[np.minimum(np.arange(8192),len(part)-1)];delta[begin:begin+len(part)]=m(torch.as_tensor(pad,device='cuda'),level).cpu().numpy()[:len(part)]
            path=folder/f'{role}-level{level}.npy';np.save(path,base+delta);maps[role][str(level)]=bind(path)
    if kind=='propagation':
        pair_reports={};rel=np.load(ROOT/'data'/ds/'relations.npz');targets=np.load(checked(read(ROOT/'data'/ds/'propagation.json')['arrays']))
        from .propagation_targets import kl
        for role,tag in [('train_2m','fit'),('dev_queries','validation')]:
            pair=rel[tag+'_pairs'];pair_reports[tag]={}
            for level in range(2):
                z=np.load(maps[role][str(level)]['path']);d=((z[pair[:,0]]-z[pair[:,1]])**2).sum(1).clip(1e-12)
                from scipy.special import expit
                q=expit(-np.log(data['a'])-data['b']*np.log(d)+float(m.logit_bias[level].detach().cpu())).clip(1e-7,1-1e-7)
                t=16 if level==0 else 1;prefix='raw' if arm=='raw_distinct' else 'cal';p=targets[tag+'_'+prefix+'_t'+str(t)]
                if arm=='cal_average_bias':p=(targets[tag+'_cal_t1']+targets[tag+'_cal_t16'])*.5
                pt=targets['fit_'+prefix+'_t'+str(t)]
                if arm=='cal_average_bias':pt=(targets['fit_cal_t1']+targets['fit_cal_t16'])*.5
                pair_reports[tag][str(level)]=dict(kl=float(kl(p,q).mean()),constant_kl=float(kl(p,float(pt.mean())).mean()),q_mean=float(q.mean()),target_mean=float(p.mean()),bias=float(m.logit_bias[level].detach().cpu()))
    else:pair_reports={}
    np.savez(folder/'transform.npz',mean=mean,std=std)
    immutable(folder/'fit.json',dict(status='complete',experiment_id='BDS-R2-'+kind+'-students-v1',registration=bind(regpath(kind)),dataset=ds,arm=arm,successful_updates=HORIZON,pair_events=HORIZON*512,checkpoints=checkpoints,maps=maps,transform=bind(folder/'transform.npz'),levels=m.levels,bound=m.bound,overview_unchanged=True,trace=trace,pair_diagnostics=pair_reports,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
