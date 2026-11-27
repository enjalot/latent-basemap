"""Full-reference fitted-map profiles for family-closed arrival experiments."""
from .common import *
import numpy as np
import sys,time

def run(ds,arm):
    from . import panels
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019 import metrics
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;g=read(folder/'growth.json');a=read(checked(g['audit']));f=read(ROOT/'fits'/f'growth-{ds}-{arm}'/'fit.json');roles=np.load(checked(a['roles']));t={**g['truth_metadata'],**dict(np.load(checked(g['truth'])))};old=np.load(checked(a['old_native']));base=np.concatenate((old,np.load(checked(g['new_native']))));coords=np.concatenate((old,np.load(checked(f['new_coordinates']))));qp=roles['query_positions'];dest=ROOT/'scores'/f'growth-{ds}-{arm}';dest.mkdir(exist_ok=True);source=Source(ds);refrows=source.arrays('train_4m')[0][roles['full_reference_positions']];query=source.vectors('train_4m',roles['full_reference_positions'][qp]);report={};recalls={}
    with threadpool_limits(limits=2):
        for key,z in [('frozen',base),('candidate',coords)]:
            path=dest/(key+'.npz');profile=panels.profile(z[qp],z,roles['query_ids'],roles['reference_ids'],t,roles['query_components'],path,baseq=base[qp],baser=base,alpha=.05/6)
            scored=dict(np.load(path));excess,receipt=metrics._top15_source_excess(source.store,refrows,query,scored,t['cutoff'],'cosine');profile['source_excess']=metrics._distance_excess_summary(excess);profile['source_read']=receipt;recalls[key]=scored['recall'];report[key]=profile
        delta=recalls['candidate']-recalls['frozen'];cohorts={};orders=np.load(checked(g['arrival_orders']));order=np.arange(65536) if arm=='simultaneous' else orders['random_order' if arm=='random_batches' else 'coherent_order'];batch=np.empty(65536,int);batch[order]=np.arange(65536)//16384;degree=np.load(checked(a['new_degree']))
        for name,ix in [('old',np.arange(512)),('new',np.arange(512,1536))]+[('new_batch'+str(k),512+np.flatnonzero(batch[roles['new_query_positions']]==k)) for k in range(4)]+[('new_isolate',512+np.flatnonzero(degree[roles['new_query_positions']]==0)),('new_bottom_degree',512+np.flatnonzero(degree[roles['new_query_positions']]<=np.quantile(degree,.1)))]:
            if not len(ix):cohorts[name]=dict(rows=0);continue
            groups=roles['query_components'][ix];cohorts[name]=dict(rows=len(ix),candidate_means=recalls['candidate'][ix].mean(0).tolist(),frozen_means=recalls['frozen'][ix].mean(0).tolist(),delta=interval(delta[ix],groups,.05/6),candidate_zero=(recalls['candidate'][ix]==0).mean(0).tolist(),frozen_zero=(recalls['frozen'][ix]==0).mean(0).tolist(),zero_delta=interval((recalls['candidate'][ix]==0).astype(float)-(recalls['frozen'][ix]==0).astype(float),groups,.05/6))
    source.close();assert np.array_equal(coords[:2000000],old)
    immutable(ROOT/'scores'/f'growth-{ds}-{arm}.json',dict(status='complete',experiment_id='BDS-R2-growth-v1',registration=f['registration'],fit=bind(ROOT/'fits'/f'growth-{ds}-{arm}'/'fit.json'),profiles=report,cohorts=cohorts,old_rows=2000000,new_rows=65536,old_exactly_unchanged=True,scope='Fitted-coordinate old/new families, not pointwise generalization; one source-driven arrival order per rule.',elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
