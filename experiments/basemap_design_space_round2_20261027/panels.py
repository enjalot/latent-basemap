"""Qualified exact public source panels and full geometric profiles."""
from .common import *
from .jobs import enqueue,spec
from .substrate import DATASETS,setup
import numpy as np
import sys,time
REG=ROOT/'registrations/shared-panels-v1.json'

def register():
    from experiments.benchmark_20261019 import truth_gpu,truth,metrics
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-shared-panels-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),source_truth=bind(truth_gpu.__file__),metric=bind(metrics.__file__),
        roster='Reuse exactly frozen1024 exposed dev queries; add256 training-query positions linspace0..65535. Cross each query role with65536 training and65536 heldout references. Training queries are historical fitting evaluations, never validation. Self excluded by stableID, all other references eligible, fractional complete source/map cutoff ties.',
        truth='Qualified inherited CUDA FP32 exhaustive source cosine, TF32off,4 complete-reference scalarFP64 witnesses per panel. Report declared arithmetic; no ANN truth. All originalFP16 source rows decodedFP32.',
        uncertainty='10000 paired family bootstrap draws conditional on fixed models/rosters; primary contrasts jointly corrected within each question. No seed replication, confirmation, promotion, or unqualified dataset-wide extrapolation.',
        profile='All six actual budgets B15/B250/B2000 and fractions. Zero/tail and inverse recovery, coverage, source excess, source-density quartiles, radius Spearman, native-frame motion, collisions. Local panels explicitly scoped; saturated budgets not global evidence.',
        forecast=dict(gpu_wall_each=600,cpu_threads=4,host_gib=12,new_disk_gib=.1),stopping='Stop interpretation on identity, scalar witness or excluded role failure.'))
    sources=[__file__,truth_gpu.__file__,truth.__file__,metrics.__file__,Path(__file__).with_name('substrate.py'),Path(__file__).with_name('common.py')]
    for ds in DATASETS:
        out=ROOT/'data'/ds/'panels.json';job=spec('02-panels-'+ds,MODULE+'.panels',['prepare',ds],threads=4,memory=12,seconds=600,disk=.03,gpu=True,outputs=[out],card='shared',experiment='BDS-R2-shared-panels-v1',registration=REG,sources=sources)
        job['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(job,[dict(path=str(ROOT/'data'/ds/'native.json'),status='complete')])

def prepare(ds):
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    started=time.monotonic();setup();folder=ROOT/'data'/ds;a=read(folder/'audit.json');records={}
    for qrole in ['dev_queries','train_2m']:
        qentry=a['artifacts'][qrole];qp=np.arange(1024) if qrole=='dev_queries' else np.linspace(0,65535,256,dtype=int)
        qraw=np.asarray(np.load(checked(qentry['raw']),mmap_mode='r')[qp],np.float32);roles=np.load(checked(qentry['roles']));qi=roles['ids'][qp];groups=roles['components'][qp]
        for rrole in ['train_2m','ref_heldout']:
            entry=a['artifacts'][rrole];raw=np.asarray(np.load(checked(entry['raw'])),np.float32);ri=np.load(checked(entry['roles']))['ids']
            t=build_truth_gpu(qraw,raw,qi,ri,'cosine',query_batch=32,reference_chunk_rows=65536,global_audit_query_count=4)
            name=qrole+'--'+rrole;path=folder/(name+'-truth.npz');np.savez(path,**{k:v for k,v in t.items() if isinstance(v,np.ndarray)},query_positions=qp,query_ids=qi,reference_ids=ri,query_groups=groups)
            meta={k:v for k,v in t.items() if not isinstance(v,np.ndarray)}
            records[name]=dict(arrays=bind(path),meta=meta,query_role=qrole,reference_role=rrole)
    immutable(folder/'panels.json',dict(status='complete',experiment_id='BDS-R2-shared-panels-v1',registration=bind(REG),panels=records,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

def load_panel(ds,name):
    e=read(ROOT/'data'/ds/'panels.json')['panels'][name];a=dict(np.load(checked(e['arrays'])));return e,{**e['meta'],**a}

def profile(q,r,qi,ri,t,groups,path,baseq=None,baser=None,qraw=None,rraw=None,alpha=.05):
    from scipy.stats import spearmanr
    from experiments.benchmark_20261019 import metrics
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    from experiments.openalex_scale48_20261024 import recall_budget_core
    result=metrics.score_exact(q,r,qi,ri,t,scaled_fractions=metrics.SCALED_FRACTIONS,query_source=qraw,reference_source=rraw,source_metric='cosine' if qraw is not None else None)
    inv=recall_budget_core.inverse(result);np.savez(path,**{k:v for k,v in result.items() if isinstance(v,np.ndarray)},**{'inverse-'+k:v for k,v in inv.items() if isinstance(v,np.ndarray)})
    radius=np.sqrt(result['map_top15_distance_squared'][:,-1]);rho=float(spearmanr(t['cutoff'],radius).statistic);density=np.digitize(t['cutoff'],np.quantile(t['cutoff'],[.25,.5,.75]))
    info=dict(arrays=bind(path),means=result['recall'].mean(0).tolist(),interval=interval(result['recall'],groups,alpha),zero_interval=interval((result['recall']==0).astype(float),groups,alpha),zero_fraction=(result['recall']==0).mean(0).tolist(),
       recall_quantiles=np.quantile(result['recall'],[0,.05,.25,.5,.75,.95,1],axis=0).tolist(),coverage_mean=float(result['coverage'].mean()),actual_budgets=np.unique(result['actual_budget'],axis=0).tolist(),inverse=recall_budget_core.describe(inv),
       density=dict(radius_spearman=rho if np.isfinite(rho) else None,radius_quantiles=np.quantile(radius,[0,.05,.5,.95,1]).tolist(),collisions=len(r)-len(np.unique(r,axis=0))),
       source_density={str(k):dict(rows=int((density==k).sum()),means=result['recall'][density==k].mean(0).tolist(),zero_fraction=(result['recall'][density==k]==0).mean(0).tolist()) for k in np.unique(density)},
       native_movement={tag:np.quantile(np.linalg.norm(v-b,axis=1),[0,.5,.95,.99,1]).tolist() for tag,v,b in [('query',q,baseq),('reference',r,baser)] if b is not None})
    if 'top15_source_distance_excess' in result:info['source_excess']=metrics._distance_excess_summary(result['top15_source_distance_excess'])
    return info

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
