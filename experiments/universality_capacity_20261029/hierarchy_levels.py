"""Which source-hierarchy levels exclude neighbors, and at what payload?"""
from .common import *
from .jobs import spec,enqueue
from . import hierarchy_atlas as atlas
from experiments.universality_capacity_20261028 import observed_training,profiles
import numpy as np
import sys
import time

REG=ROOT/'registrations/hierarchy-level-ceilings-v1.json'


def register():
    inputs=[__file__,atlas.__file__,observed_training.__file__,profiles.__file__]
    evidence=atlas.directory('monet')/'graphs.json'
    assert read(evidence)['status']=='complete'
    immutable(REG,dict(status='registered',experiment_id='UC-B2-H2-source-level-ceilings-v1',created_utc=now(),
        campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(atlas.REG),sources=[bind(p) for p in inputs],
        motivating_evidence=bind(evidence),
        question='The MONET training graph crosses16leaf owners for50.66% of source15 edges. Does excluded mass concentrate at the last sibling split or accumulate at earlier ancestors, and how does that change for unseen references?',
        hypotheses='If the final split dominates, a sibling-overlap/intermediate chart could recover much of the exclusion. If early ancestors contribute heavily, a sibling-only repair cannot cover the failure; broader overlap or another partition deserves consideration. This is a ceiling diagnostic, not achieved ranking.',
        method='Use the existing frozen source tree at depths0,1,2,3,4. Training graph: every exact-source15 edge among65536support rows, descriptive fixed-support fractions. Unseen:4096dev queries against65536and262144clean references with fresh full-source fractional-tie truth. Coverage is source15mass in the ancestor window divided by15; payload is its full reference count. No coordinates or graphs are refit.',
        controls='Same owners, source truth, reference identities and full denominator at every depth. Ancestor IDs are the leaf ID shifted right by4-depth. Require root coverage1 and monotone nonincreasing coverage/payload toward finer levels. Internal chart layouts are not fitted by this diagnostic.',
        uncertainty='2000 paired family bootstrap on unseen coverage/cost means; quantiles and boundary cohorts retained. Training support is a deterministic descriptive graph scope, not independent edge or unseen uncertainty. This follows exposed training graph evidence, and remains exploratory.',
        resources=dict(gpu_stage_hours=0,cpu_core_hours_bound=.2,summed_stage_disk_gib=.01,each_seconds=180,each_threads=2,each_memory_gib=2),
        stopping='Two bounded CPU cells; no extra partition-depth tuning or new truth. Failed/unfinished cells remain unresolved. No new useful-effect or promotion threshold.'))
    for ds in ['openalex','monet']:
        folder=atlas.directory(ds)
        j=spec('18-hierarchy-levels-'+ds,MODULE+'.hierarchy_levels',['run',ds],threads=2,memory=2,
               seconds=180,disk=.005,outputs=[folder/'level-ceilings-v1.json'],card='U7',
               experiment='UC-B2-H2-source-level-ceilings-v1',registration=REG,sources=inputs)
        enqueue(j,[dict(path=str(folder/'projection.json'),status='complete'),dict(path=str(folder/'graphs.json'),status='complete')])


def coverage_by_level(qowner,rowner,reference_ids,tr):
    order=np.argsort(reference_ids,kind='stable');ordered=reference_ids[order]
    pos=np.searchsorted(ordered,tr['ids']);assert (pos<len(ordered)).all()
    assert np.array_equal(ordered[pos],tr['ids'])
    truth_owners=rowner[order[pos]]
    qflat=np.repeat(np.arange(len(qowner)),np.diff(tr['offsets']))
    coverage=[];payload=[]
    for depth in range(5):
        shift=4-depth;q=qowner>>shift;r=rowner>>shift
        covered=(q[qflat]==(truth_owners>>shift))
        cov=np.bincount(qflat,weights=tr['weights']*covered,minlength=len(q))/15
        mass=np.bincount(qflat,weights=tr['weights'],minlength=len(q))
        assert np.allclose(mass,15,rtol=0,atol=1e-10)
        coverage.append(cov);payload.append(np.bincount(r,minlength=2**depth)[q])
    coverage=np.stack(coverage,axis=1);payload=np.stack(payload,axis=1)
    assert np.allclose(coverage[:,0],1,rtol=0,atol=1e-12)
    assert np.all(np.diff(coverage,axis=1)<=1e-12) and np.all(np.diff(payload,axis=1)<=0)
    return coverage,payload


def run(ds):
    start=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    folder=atlas.directory(ds);pre=read(folder/'prepare.json');router=np.load(checked(pre['router']))
    gr=read(folder/'graphs.json');graph=np.load(checked(gr['graphs']));owner=router['training_owner']
    neighbors=owner[graph['global_indices']];train=np.stack([((owner[:,None]>>(4-d))==(neighbors>>(4-d))).mean(1) for d in range(5)],axis=1)
    assert abs(float(1-train[:,-1].mean())-gr['global_graph_cross_leaf_fraction'])<1e-12
    projection=read(folder/'projection.json');a=np.load(checked(projection['arrays']))
    tiers={};arrays={};families=a['query_families'][:4096];boundary=a['query_boundary_margin'][:4096]<.1
    for tier in atlas.TIERS:
        tr=observed_training.load_truth(folder/f'truth-clean-{tier}')
        # Projection truth stores4096dev then1024calibration. Keep exactdev CSR prefix.
        last=int(tr['offsets'][4096]);small=dict(tr,offsets=tr['offsets'][:4097],ids=tr['ids'][:last],weights=tr['weights'][:last])
        cov,load=coverage_by_level(a['query_owner'][:4096],a['reference_owner'][:tier],a['reference_ids'][:tier],small)
        arrays[f'coverage_{tier}']=cov;arrays[f'payload_{tier}']=load
        groups={}
        for label,ix in [('all',np.arange(4096)),('boundary',np.flatnonzero(boundary)),('interior',np.flatnonzero(~boundary))]:
            if len(ix)<30:continue
            groups[label]=dict(queries=len(ix),coverage_and_payload_mean_intervals=profiles.mean_intervals(np.c_[cov[ix],load[ix]],families[ix]),
                coverage_quantiles=np.quantile(cov[ix],[0,.1,.5,.9,.95,.99,1],axis=0).T.tolist(),
                payload_quantiles=np.quantile(load[ix],[0,.1,.5,.9,.95,.99,1],axis=0).T.tolist(),
                zero_coverage_fraction=(cov[ix]==0).mean(0).tolist(),
                source_mass_lost_at_each_split_mean=(-np.diff(cov[ix],axis=1)).mean(0).tolist())
        tiers[str(tier)]=dict(references=tier,groups=groups,truth=projection['truths'][str(tier)]['manifest'])
    target=folder/'level-ceilings-v1.npz';np.savez_compressed(target,query_ids=a['query_ids'][:4096],families=families,boundary=boundary,**arrays)
    immutable(folder/'level-ceilings-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,
        projection=bind(folder/'projection.json'),training_graph=bind(folder/'graphs.json'),per_query=bind(target),
        depths=list(range(5)),window_counts=[1,2,4,8,16],feature_order=['coverage_depth'+str(d) for d in range(5)]+['payload_depth'+str(d) for d in range(5)],
        training=dict(rows=len(owner),mean_edge_coverage=train.mean(0).tolist(),source_mass_lost_at_each_split_mean=(-np.diff(train,axis=1)).mean(0).tolist(),
                      scope='All65536frozen support graph rows; descriptive edge fractions, not an unseen-query result.'),tiers=tiers,
        validity='Exact full-source cutoff weights and ID joins; root mass and level monotonicity checks passed.',
        mechanism='Window exclusion due to each existing tree level; coordinate geometry is unchanged and internal layouts are absent.',
        utility='Coverage/payload ceilings guide overlap and hierarchy investments; they are not ranking accuracy or latency.',promotion='Not assessed',
        completed_utc=now(),elapsed_seconds=time.monotonic()-start))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
