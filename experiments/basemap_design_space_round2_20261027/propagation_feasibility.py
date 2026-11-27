"""Bounded feasibility diagnostic: useful target ordering versus movement restriction."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,setup,normalized
from . import panels
import numpy as np
import sys,time,math
REG=ROOT/'registrations/propagation-feasibility-v1.json'

def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-propagation-feasibility-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),evaluation=bind(panels.__file__),
      observed='Initial calibrated/bias students on exposed FineWeb/OpenAlex still exceed constant training-prevalenceKL. Matched-time insertion fixes a separate target-transfer problem without changing fittedlearnability.',
      question='Does the target contain source-neighbor ordering, and can free2D coordinates fit it when the pointwise network or movement bound is removed?',
      ordering='On the frozen524288 trainingpairs compute t1/t16 AUC distinguishing sampledsource-neighbor pairs from uniformpairs, and Spearman against sourcecosine. No newpairs,groupings,temperatureorcalibration. This is recipe-level targetinformation, not semantic truth.',
      admission='For eachdataset, after its firstsimultaneousgrowth result and originalcal_distinct_biasfit complete, admit exactlytwo feasibilityfits onlyif calibratedt16 neighbor-vs-uniformAUC>=.6 and eitheroriginalcal_distinct_biasfittedKL is aboveconstant. Otherwise recordexplicitreason nofreefit is needed. Threeexistingdatasets, nofit-seedreplication.',
      intervention='Two independent learned2D coordinate tables at t16/t1, one fixedfitseed2026102799. Bounded:delta=bound*tanh(rawdelta/bound), bound=.25nativeR95. Unbounded:delta=rawdelta. Both startatnativecoordinates, rawdelta0. CoordinateAdam.02, perlevelkernel-logitbiasAdam3e-4, noWD,cosine32768updates,512fixed-rosterpairs/update, alternatelevels. Same.001native movement penalty and512anchors. Matched initial derivative and sameeventdraws. This removes pointwise function constraints but does not isolate networkcapacity from optimizer; there is no out-of-sample projector.',
      qualification='Finitegradients and exact16-update versus8/checkpoint/reload/8 replay perarm. Retain8192/16384/32768 fittedKL checkpoints; finalsourcequality uses256fittedtrainingqueries againstall65,536trainingrefs. Noheldout pointwisepredictions invented. Overviewunchanged; detailmovementunboundedonlyinitsdeclaredarm.',
      decisions='Mechanism:>=10%fittedKL improvementoverconstant atfinalcheckpoint is usefulfeasibilityevidence, alongside sourceordering and source-quality/tail tradeoffs. No incumbentpromotion. Failure atthisfixedoptimizer/horizon remainsunresolved, not an impossibilityproof or familyrejection.',
      forecast=dict(ordering_cpu_seconds_each=300,fit_gpu_seconds_each=500,score_cpu_seconds_each=300,threads=4,score_threads=2,host_gib=10,new_disk_gib=.25,gpu_h_upper=.84,cpu_h_upper=7),stopping='One freecoordinatebounded/unbounded contrast pereligible dataset. Noalternateinitialization,lr,dimensionorhorizon sweep. Register nofurther continuationwithoutnewinformation-gain rationale.'))
    for ds in DATASETS:
        enqueue(spec('21-propagation-ordering-'+ds,MODULE+'.propagation_feasibility',['ordering',ds],threads=2,memory=8,seconds=300,disk=.005,outputs=[ROOT/'reports'/f'propagation-ordering-{ds}.json'],card='P3',experiment='BDS-R2-propagation-feasibility-v1',registration=REG,sources=[__file__,panels.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')]),[dict(path=str(ROOT/'fits'/f'propagation-{ds}-cal_distinct_bias'/'fit.json'),status='complete'),dict(path=str(ROOT/'scores'/f'growth-{ds}-simultaneous.json'),status='complete')])

def ordering(ds):
    from scipy.stats import rankdata,spearmanr
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');x=normalized(np.load(checked(a['artifacts']['train_2m']['raw'])));pair=np.load(folder/'relations.npz')['fit_pairs'];p=np.load(checked(read(folder/'propagation.json')['arrays']));distance=np.empty(len(pair),np.float32)
    with threadpool_limits(limits=2):
        for begin in range(0,len(pair),4096):
            part=pair[begin:begin+4096];distance[begin:begin+len(part)]=1-(x[part[:,0]]*x[part[:,1]]).sum(1)
        result={};positive=np.arange(len(pair))%2==0;np0=int(positive.sum());nn0=len(pair)-np0
        for t in [1,16]:
            v=p['fit_cal_t'+str(t)];rank=rankdata(v);auc=float((rank[positive].sum()-np0*(np0+1)/2)/(np0*nn0));result[str(t)]=dict(neighbor_vs_uniform_auc=auc,source_similarity_spearman=float(spearmanr(-distance,v).statistic),neighbor_mean=float(v[positive].mean()),uniform_mean=float(v[~positive].mean()))
    fitpath=ROOT/'fits'/f'propagation-{ds}-cal_distinct_bias'/'fit.json';fit0=read(fitpath);poor=any(v['kl']>v['constant_kl'] for v in fit0['pair_diagnostics']['fit'].values());eligible=result['16']['neighbor_vs_uniform_auc']>=.6 and poor
    out=ROOT/'reports'/f'propagation-ordering-{ds}.json';immutable(out,dict(status='complete',experiment_id='BDS-R2-propagation-feasibility-v1',registration=bind(REG),ordering=result,original_fit=bind(fitpath),admit_free_coordinates=eligible,disposition='two registeredfree-coordinate armsadmitted' if eligible else 'No freefit:targetorderingbelow.6 ororiginalfitnotaboveconstant; remains scoped tothis diagnostic.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    if eligible:
        for arm in ['bounded','unbounded']:
            fitout=ROOT/'fits'/f'freeprop-{ds}-{arm}'/'fit.json';common=dict(card='P3',experiment='BDS-R2-propagation-feasibility-v1',registration=REG,sources=[__file__,panels.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')])
            job=spec(f'22-freeprop-fit-{ds}-{arm}',MODULE+'.propagation_feasibility',['fit',ds,arm],threads=4,memory=10,seconds=500,disk=.035,gpu=True,fit=True,outputs=[fitout],**common);job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(job,[dict(path=str(out),status='complete')])
            enqueue(spec(f'23-freeprop-score-{ds}-{arm}',MODULE+'.propagation_feasibility',['score',ds,arm],threads=2,memory=8,seconds=300,disk=.005,outputs=[ROOT/'scores'/f'freeprop-{ds}-{arm}.json'],**common),[dict(path=str(fitout),status='complete')])

def fit(ds,arm):
    import torch,copy
    from torch.nn import functional as F
    from .propagation_targets import kl
    started=time.monotonic();setup();folder=ROOT/'data'/ds;n=read(folder/'native.json');base=torch.as_tensor(np.load(checked(n['maps']['train_2m'])),device='cuda');radius=float(np.quantile(np.linalg.norm(base.cpu().numpy()-np.median(base.cpu().numpy(),axis=0),axis=1),.95));bound=.25*radius;rel=np.load(folder/'relations.npz');pair=torch.as_tensor(rel['fit_pairs'],device='cuda').long();targets=np.load(checked(read(folder/'propagation.json')['arrays']));p=torch.stack([torch.as_tensor(targets['fit_cal_t16'],device='cuda'),torch.as_tensor(targets['fit_cal_t1'],device='cuda')]);dest=ROOT/'fits'/f'freeprop-{ds}-{arm}';dest.mkdir(exist_ok=True)
    raw=torch.nn.Parameter(torch.zeros((2,len(base),2),device='cuda'));bias=torch.nn.Parameter(torch.zeros(2,device='cuda'));opt=torch.optim.Adam([dict(params=[raw],lr=.02),dict(params=[bias],lr=3e-4)],foreach=False);torch.manual_seed(2026102799)
    def coords(level,ix):
        v=raw[level,ix];return base[ix]+(bound*torch.tanh(v/bound) if arm=='bounded' else v)
    def step(i):
        level=i%2;ix=torch.randint(len(pair),(512,),device='cuda');ends=pair[ix];z=coords(level,ends);dist=(z[:,0]-z[:,1]).square().sum(1).clamp_min(1e-12);q=torch.sigmoid(-math.log(n['a'])-n['b']*torch.log(dist)+bias[level]).clamp(1e-7,1-1e-7);sample=torch.randint(len(base),(512,),device='cuda');move=coords(level,sample)-base[sample];loss=F.binary_cross_entropy(q,p[level,ix])+.001*(move/radius).square().mean()
        for group,lr in zip(opt.param_groups,[.02,3e-4]):group['lr']=lr*.5*(1+math.cos(math.pi*i/32768))
        opt.zero_grad(set_to_none=True);loss.backward();assert torch.isfinite(raw.grad).all() and torch.isfinite(bias.grad).all();opt.step();return float(loss.detach().cpu())
    def state(i):return dict(raw=raw.detach().clone(),bias=bias.detach().clone(),optimizer=copy.deepcopy(opt.state_dict()),rng=torch.cuda.get_rng_state(),step=i)
    def restore(c):
        with torch.no_grad():raw.copy_(c['raw']);bias.copy_(c['bias'])
        opt.load_state_dict(c['optimizer']);torch.cuda.set_rng_state(c['rng'].cpu())
    initial=state(0)
    for i in range(8):step(i)
    c=state(8);test=dest/'replay.pt';torch.save(c,test)
    for i in range(8,16):step(i)
    expected=raw.detach().clone();eb=bias.detach().clone();restore(torch.load(test,map_location='cuda',weights_only=False))
    for i in range(8,16):step(i)
    assert torch.equal(raw,expected) and torch.equal(bias,eb);restore(initial);start=0;checkpoints={};trace=[]
    if (dest/'latest.pt').exists():c=torch.load(dest/'latest.pt',map_location='cuda',weights_only=False);restore(c);start=c['step'];trace=c.get('trace',[])
    for i in range(start,32768):
        loss=step(i)
        if (i+1)%2048==0:
            trace.append(dict(step=i+1,last_bce=loss));c=state(i+1);c['trace']=trace;torch.save(c,dest/'latest.tmp');os.replace(dest/'latest.tmp',dest/'latest.pt')
        if i+1 in [8192,16384,32768]:
            stats={}
            with torch.no_grad():
                for level in [0,1]:
                    z=coords(level,torch.arange(len(base),device='cuda'));zz=z[pair];d=(zz[:,0]-zz[:,1]).square().sum(1).clamp_min(1e-12);q=torch.sigmoid(-math.log(n['a'])-n['b']*torch.log(d)+bias[level]).clamp(1e-7,1-1e-7).cpu().numpy();target=p[level].cpu().numpy();stats[str(level)]=dict(kl=float(kl(target,q).mean()),constant_kl=float(kl(target,float(target.mean())).mean()),bias=float(bias[level].cpu()))
                    if i+1==32768:np.save(dest/f'level{level}.npy',z.cpu().numpy())
            checkpoints[str(i+1)]=stats
    immutable(dest/'fit.json',dict(status='complete',experiment_id='BDS-R2-propagation-feasibility-v1',registration=bind(REG),dataset=ds,arm=arm,updates=32768,checkpoint_replay_exact=True,checkpoints=checkpoints,maps={str(l):bind(dest/f'level{l}.npy') for l in [0,1]},bound=bound if arm=='bounded' else None,overview_unchanged=True,scope='Freefitted-coordinate feasibility; no learnedout-of-sample projector.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))

def score(ds,arm):
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');n=read(folder/'native.json');f=read(ROOT/'fits'/f'freeprop-{ds}-{arm}'/'fit.json');e,t=panels.load_panel(ds,'train_2m--train_2m');base=np.load(checked(n['maps']['train_2m']));raw=np.asarray(np.load(checked(a['artifacts']['train_2m']['raw'])),np.float32);dest=ROOT/'scores'/f'freeprop-{ds}-{arm}';dest.mkdir(exist_ok=True);profiles={}
    with threadpool_limits(limits=2):
        for level,b in f['maps'].items():
            z=np.load(checked(b));qp=t['query_positions'];profiles[level]=panels.profile(z[qp],z,t['query_ids'],t['reference_ids'],t,t['query_groups'],dest/(level+'.npz'),baseq=base[qp],baser=base,qraw=raw[qp],rraw=raw)
    immutable(ROOT/'scores'/f'freeprop-{ds}-{arm}.json',dict(status='complete',experiment_id='BDS-R2-propagation-feasibility-v1',registration=bind(REG),fit=bind(ROOT/'fits'/f'freeprop-{ds}-{arm}'/'fit.json'),profiles=profiles,scope='Fittedtrainingrows; no claimofunseenembeddinggeneralization. Query-rowbootstrap isnot full-familycertified.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
