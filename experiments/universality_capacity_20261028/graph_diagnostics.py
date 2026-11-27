"""Paired-anchor source-target changes when training support grows."""
from .common import *
from .jobs import spec,enqueue
from . import main_fits
import numpy as np
import sys,time

REG=ROOT/'registrations/U3-support-locality-v1.json'


def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U3-support-locality-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        question='Does increasing support also change the graph targets and their locality on identical anchors?',
        construction='Compare all first1M A anchors in the separately qualified1M and4M graphs. Verify the ordered ID prefix. Record paired15th-neighbor radius changes,15-neighbor set overlap and fraction of4M neighbors drawn from the original1M. Audit directed k15 reciprocity on the complete support at each size, plus inherited fuzzy degree/components.',
        interpretation='Descriptive statistics of these fixed approximate graphs/supports, with their independent exhaustive256-query recall audits. They isolate anchor identity but not new independent support draws. Radius violations can reflect graph approximation; no monotonicity gate is retrospectively invented.',
        forecast=dict(each_cpu_core_hours_bound=2.5,host_gib=6,disk_gib=.03)))
    for ds in ['openalex','monet']:
        enqueue(spec('08-locality-'+ds,MODULE+'.graph_diagnostics',['run',ds],threads=4,memory=6,seconds=1800,disk=.03,
            outputs=[ROOT/'reports'/f'graph-locality-{ds}-v1.json'],card='U3',experiment='UC-U3-support-locality-v1',
            registration=REG,sources=[__file__,main_fits.__file__]),
            [dict(path=str(main_fits.graph_dir(ds,n)/'fuzzy.json'),status='complete') for n in [1000000,4000000]])


def run(ds):
    t=time.monotonic();r=read(REG);checked(r['source']);roles=read(ROOT/'data'/ds/'roles.json')
    a=np.load(checked(roles['records']['train_A_1000000']['ids']));b=np.load(checked(roles['records']['train_A_4000000']['ids']))
    assert np.array_equal(a,b[:len(a)])
    data={};records={}
    for n in [1000000,4000000]:
        folder=main_fits.graph_dir(ds,n);g=read(folder/'graph.json');f=read(folder/'fuzzy.json')
        ids=np.load(checked(g['graph_ids']),mmap_mode='r');d=np.load(checked(g['graph_distances']),mmap_mode='r')
        keys=np.repeat(np.arange(n,dtype=np.uint64),15)*np.uint64(n)+ids.reshape(-1).astype(np.uint64);keys.sort()
        reciprocal=np.empty(n,np.uint8)
        for begin in range(0,n,20000):
            end=min(begin+20000,n);rev=ids[begin:end].astype(np.uint64)*np.uint64(n)+np.arange(begin,end,dtype=np.uint64)[:,None]
            pos=np.searchsorted(keys,rev);valid=pos<len(keys);reciprocal[begin:end]=np.sum(valid&(keys[np.minimum(pos,len(keys)-1)]==rev),axis=1)
        records[str(n)]=dict(graph=bind(folder/'graph.json'),fuzzy=bind(folder/'fuzzy.json'),
            qualified_recall=g['qualification'],mean_radius=float(d[:,-1].mean()),mean_directed_reciprocity=float(reciprocal.mean()/15),
            reciprocal_neighbor_count_quantiles=np.quantile(reciprocal,[0,.1,.5,.9,.99,1]).tolist(),
            fuzzy_degree_quantiles=f['degree_quantiles'],components=f['connected_components'])
        data[n]=(ids,d);del keys,reciprocal
    old,od=data[1000000];new,nd=data[4000000];overlap=np.empty(1000000,np.float32)
    for begin in range(0,len(old),10000):
        end=min(begin+10000,len(old));overlap[begin:end]=(old[begin:end,:,None]==new[begin:end,None,:]).any(axis=2).sum(axis=1)/15
    ro=np.asarray(od[:,-1]);rn=np.asarray(nd[:1000000,-1]);delta=rn-ro;ratio=rn/np.maximum(ro,1e-12)
    own=(new[:1000000]<1000000).mean(1)
    p=ROOT/'data'/ds/'paired-graph-locality-v1.npz';np.savez_compressed(p,radius_1m=ro,radius_4m=rn,neighbor_overlap=overlap,old_support_neighbor_fraction=own.astype(np.float32))
    immutable(ROOT/'reports'/f'graph-locality-{ds}-v1.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,
        supports=records,paired_anchors=1000000,per_anchor=bind(p),mean_paired_radius_1m=float(ro.mean()),mean_paired_radius_4m=float(rn.mean()),
        mean_radius_delta=float(delta.mean()),radius_ratio_quantiles=np.quantile(ratio,[0,.1,.5,.9,.99,1]).tolist(),
        radius_increase_fraction=float(np.mean(delta>2e-6)),mean_neighbor_overlap=float(overlap.mean()),mean_old_support_neighbor_fraction=float(own.mean()),
        validity='Same ordered anchors; separately qualified approximate graphs. Audit scope is256 exhaustively checked queries per support.',
        mechanism='Growing n changes supervised neighborhoods as well as example count. Fixed relational panels and controlled negative refresh clocks are needed to separate these effects.',
        utility='No trained-map outcome in this diagnostic.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
