"""One prospective diagnostic: match propagation time for inserted queries."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
import numpy as np
import sys,time
REG=ROOT/'registrations/propagation-extension-v1.json'

def register():
    from . import propagation_targets
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-propagation-extension-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),target_core=bind(propagation_targets.__file__),
      observed='Training t1 calibration mean.10 becomes inserted dev.976-.983 in allthree domains. These are already exposeddevelopment target diagnostics, not newconfirmation.',
      hypothesis='Averaging trained t-step signatures is a different operator/time from applying t lazy steps to a new query. Much of the target prevalence shift may come from this insertion convention rather than dataset shift or student optimization.',
      intervention='Hold original2M graph,128 groups,seed, times1/16, devneighbors, querypairs, train calibration offsets and all student fits fixed. New query starts in its own stableID-hashed group. Each step:Q_next=.5Q+.5mean(S_old[15 fixed neighbors]); old S_next=.5(S_old+P S_old). No query-to-training backedges. Compare with original mean(S_t) insertion.',
      identifiability='Only insertion operator changes; selected65,536-support neighbors remain an explicit approximation to full2M neighbors. No claim this isolates neighborhood-support mismatch. A change in target prevalence/KL here does not change alreadymeasured source retrieval.',
      qualification='Exact augmented6-node dense-power oracle, maxerror2e-6. Trainingtarget signature recomputation must equal inheritedselected signatures maxerror2e-6. Use original training-only logit offsets, never recalibrate on dev.',
      evaluation='Report paired target difference, prevalence/entropy, source-neighbor-versus-random pair discrimination and fixed-model devKL under both targets. Constant predictor remains original training target mean. This diagnostic does not refit a network or alter original gates.',
      forecast=dict(cpu_wall_each=1800,threads=4,memory_gib=24,new_disk_gib=.03,gpu_h=0),stopping='One fixed operator extension. If it fails to explain mismatch, remaining support/graph differences stay unresolved. No additional target sweep admitted here.'))
    for ds in DATASETS:
        enqueue(spec('16-propagation-extension-'+ds,MODULE+'.propagation_extension',['run',ds],threads=4,memory=24,seconds=1800,disk=.01,outputs=[ROOT/'reports'/f'propagation-extension-{ds}.json'],card='P3',experiment='BDS-R2-propagation-extension-v1',registration=REG,sources=[__file__,propagation_targets.__file__,Path(__file__).with_name('common.py')]),[dict(path=str(ROOT/'data'/ds/'propagation.json'),status='complete')])

def run(ds):
    from scipy.sparse import csr_matrix
    from scipy.special import expit,logit
    from experiments.basemap_design_space_20261027.propagation_targets import transition,groups,js_rows
    from .propagation_targets import kl
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');old=read(folder/'propagation.json');signs=np.load(checked(old['signatures']));rel=np.load(folder/'relations.npz');spec0=read(checked(a['parent_spec']));ids=np.load(spec0['roles']['train']['ids']);roles=np.load(checked(a['artifacts']['train_2m']['roles']));qi=np.load(checked(a['artifacts']['dev_queries']['roles']))['ids'];qnear=roles['positions'][rel['dev_nearest']]
    with threadpool_limits(limits=4):
        # Explicit block oracle with no backedges.
        p0=np.array([[0,1,0,0],[.5,0,.5,0],[0,.5,0,.5],[0,0,1,0]],np.float64);wq=np.array([[.5,.5,0,0],[0,0,.5,.5]]);block=np.zeros((6,6));block[:4,:4]=.5*(np.eye(4)+p0);block[4:,:4]=.5*wq;block[4:,4:]=np.eye(2)*.5;c=np.eye(6);s=c[:4].copy();q=c[4:].copy();error=0
        for step in range(1,17):q=.5*q+.5*wq@s;s=.5*(s+p0@s);error=max(error,float(np.max(np.abs(np.r_[s,q]-np.linalg.matrix_power(block,step)@c))))
        assert error<2e-6
        e=np.load(checked(a['full_edges']));w=csr_matrix((e['weights'],(e['sources'],e['targets'])),shape=(len(ids),len(ids)),dtype=np.float32);p,_=transition(w);del e,w
        s=np.eye(128,dtype=np.float32)[groups(ids,2026102794)];q=np.eye(128,dtype=np.float32)[groups(qi,2026102794)];targets={};diagnostics={};parity={}
        for step in range(1,17):
            q=(q+s[qnear].mean(1))*np.float32(.5);s=(s+p@s)*np.float32(.5)
            if step not in [1,16]:continue
            er=float(np.max(np.abs(s[roles['positions']]-signs['fit_t'+str(step)])));assert er<2e-6;parity[str(step)]=er
            pair=rel['validation_pairs'];raw=np.clip(np.exp(-js_rows(q[pair[:,0]],q[pair[:,1]])/.05),1e-7,1-1e-7);cal=expit(logit(raw)+old['calibration_logit_offsets'][str(step)]);targets['raw_t'+str(step)]=raw.astype(np.float32);targets['cal_t'+str(step)]=cal.astype(np.float32)
            for name,v in [('raw',raw),('cal',cal)]:
                prior=old['diagnostics']['validation_'+name+'_t'+str(step)];mu=old['diagnostics']['fit_'+name+'_t'+str(step)]['mean'];diagnostics[name+'_t'+str(step)]=dict(mean=float(v.mean()),prior_mean=prior['mean'],constant_kl=float(kl(v,mu).mean()),prior_constant_kl=prior['constant_kl'],entropy=float((-v*np.log(np.clip(v,1e-7,1))-(1-v)*np.log(np.clip(1-v,1e-7,1))).mean()),source_near_pair_mean=float(v[::2].mean()),random_pair_mean=float(v[1::2].mean()))
    path=folder/'propagation-extension-targets.npz';np.savez(path,**targets);immutable(ROOT/'reports'/f'propagation-extension-{ds}.json',dict(status='complete',experiment_id='BDS-R2-propagation-extension-v1',registration=bind(REG),arrays=bind(path),qualification=dict(augmented_oracle_error=error,training_signature_parity=parity),diagnostics=diagnostics,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
