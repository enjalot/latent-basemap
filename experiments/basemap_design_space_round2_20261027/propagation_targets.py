"""Full inherited-graph diffusion; selected signatures only are persisted."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
import sys,time
import numpy as np
REG=ROOT/'registrations/propagation-targets-v1.json'

def register():
    from experiments.basemap_design_space_20261027 import propagation_targets as pt
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-propagation-targets-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),operator=bind(pt.__file__),
        hypothesis='Prevalence and ordering change together under fixed-temperature diffusion affinities. Test whether training-only logit-offset calibration removes prevalence effects before changing architecture.',
        graph='Existing2M-training weighted fuzzy source graph, same role/order as native baseline. No new relationships. Lazy.5(I+D^-1W),128 stable-ID hashed groups, fixed seed2026102794, times1/16. Stable-ID grouping differs prospectively from phase1 family grouping; do not pool these as replication.',
        roles='Full training graph only. Retain65,536 selected training signatures. Public dev signatures are one-hop mean of their15 nearest selected training signatures, explicitly a source-aware insertion target. Target validity/fitted learnability and insertion generalization are separate claims.',
        calibration='p=exp(-JS/.05). Fit one scalar offset for logit(p) per time on the frozen524288 training pairs to mean.1; slope1 and ordering fixed. Report entropy; entropy is not forced equal. Validation uses frozen offsets. Compare uncalibrated/calibrated and t1/t16/mean targets; constant baseline always training mean.',
        qualification='Reuse4/512-node dense-power oracle. Require finite nonnegative signatures, mass error<2e-5. RetainFP32 selected signatures. Measure node degrees, graph components, fitted/validation target distribution and constant KL before fitting. No student outcome or model selection here.',
        forecast=dict(cpu_wall_each=2400,threads=4,memory_gib=24,new_disk_gib=.35),stopping='One temperature and one mean target, no sweep. Invalid target stops dependent student arms only. New decoder/coordinate hypothesis must be separately registered.'))
    for ds in DATASETS:
        j=spec('04-propagation-targets-'+ds,MODULE+'.propagation_targets',['run',ds],threads=4,memory=24,seconds=2400,disk=.12,outputs=[ROOT/'data'/ds/'propagation.json'],card='P3',experiment='BDS-R2-propagation-targets-v1',registration=REG,sources=[__file__,pt.__file__,Path(__file__).with_name('common.py')])
        enqueue(j,[dict(path=str(ROOT/'data'/ds/'relations.json'),status='complete')])

def kl(p,q):
    p=np.clip(p,1e-7,1-1e-7);q=np.clip(q,1e-7,1-1e-7);return p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q))

def run(ds):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.special import expit,logit
    from scipy.optimize import brentq
    from scipy.stats import spearmanr
    from experiments.basemap_design_space_20261027.propagation_targets import qualify,transition,groups,js_rows
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');relations=np.load(checked(read(folder/'relations.json')['arrays']));role=np.load(checked(a['artifacts']['train_2m']['roles']));s=read(checked(a['parent_spec']));n=len(np.load(s['roles']['train']['ids'],mmap_mode='r'));selected=role['positions']
    with threadpool_limits(limits=4):
        qualification=qualify()
        e=np.load(checked(a['full_edges']));print('edge keys',e.files,flush=True)
        # Both existing fuzzy exporters use sources/targets/weights.
        w=csr_matrix((e['weights'],(e['sources'],e['targets'])),shape=(n,n),dtype=np.float32);del e
        p,degree=transition(w);component_count,components=connected_components(w,directed=False);del w
        ids=np.load(s['roles']['train']['ids'],mmap_mode='r');sign=np.eye(128,dtype=np.float32)[groups(ids,2026102794)]
        saved={};mass={}
        for step in range(1,17):
            sign=(sign+p@sign)*np.float32(.5)
            if step in [1,16]:
                err=float(np.max(np.abs(sign.sum(1,dtype=np.float64)-1)));assert err<2e-5 and np.isfinite(sign).all() and sign.min()>=0
                sx=sign[selected];sq=sx[relations['dev_nearest']].mean(1);saved['fit_t'+str(step)]=sx;saved['validation_t'+str(step)]=sq;mass[str(step)]=err
        del sign,p
        diagnostics={};offsets={};targets={}
        for step in [1,16]:
            for role0 in ['fit','validation']:
                sig=saved[role0+'_t'+str(step)];pair=relations[role0+'_pairs'];distance=js_rows(sig[pair[:,0]],sig[pair[:,1]]);prob=np.clip(np.exp(-distance/.05),1e-7,1-1e-7)
                targets[role0+'_raw_t'+str(step)]=prob.astype(np.float32)
            fit=targets['fit_raw_t'+str(step)];off=float(brentq(lambda b:expit(logit(fit.astype(float))+b).mean()-.1,-40,40));offsets[str(step)]=off
            for role0 in ['fit','validation']:
                raw=targets[role0+'_raw_t'+str(step)];cal=expit(logit(raw.astype(float))+off).astype(np.float32);targets[role0+'_cal_t'+str(step)]=cal
                for name,value in [('raw',raw),('cal',cal)]:
                    mu=float(targets['fit_'+name+'_t'+str(step)].mean());diagnostics[role0+'_'+name+'_t'+str(step)]=dict(mean=float(value.mean()),quantiles=np.quantile(value,[0,.01,.1,.5,.9,.99,1]).tolist(),entropy=float((-value*np.log(np.clip(value,1e-7,1))-(1-value)*np.log(np.clip(1-value,1e-7,1))).mean()),constant_training_mean=mu,constant_kl=float(kl(value,mu).mean()))
                assert spearmanr(raw,cal).statistic>.999999 or np.std(raw)==0
        path=folder/'propagation-targets.npz';np.savez(path,**targets)
        sp=folder/'propagation-signatures.npz';np.savez(sp,**saved)
    immutable(folder/'propagation.json',dict(status='complete',experiment_id='BDS-R2-propagation-targets-v1',registration=bind(REG),arrays=bind(path),signatures=bind(sp),qualification=qualification,graph_rows=n,component_count=component_count,component_size_quantiles=np.quantile(np.bincount(components),[0,.5,.95,1]).tolist(),degree_quantiles=np.quantile(degree,[0,.01,.1,.5,.9,1]).tolist(),mass_error=mass,calibration_logit_offsets=offsets,diagnostics=diagnostics,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
