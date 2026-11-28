"""Calibration-defined source regions and actual support coverage, CPU only."""
from .common import *
from .jobs import spec,enqueue
from . import sources
import numpy as np
import sys,time

REG=ROOT/'registrations/U5-source-regions-v1.json'


def register():
    import sklearn
    immutable(REG,dict(status='registered',experiment_id='UC-U5-source-regions-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),reader=bind(sources.__file__),
        question='How does actual training coverage vary across fixed source-defined regions, and do low-coverage regions later have different quality or exposure?',
        construction='64 Euclidean k-means regions fitted only on the full 16384 normalized calibration vectors. KMeans, k-means++ initialization, n_init=1, max_iter=100, tol=1e-4, seed271028. No quality outcomes or semantic labels choose the regions. Assign A/4M, its A/1M prefix and all evaluation queries to nearest centers.',
        interpretation='These are geometric strata in the existing encoder space, not validated semantic categories. Report natural row counts, family counts, dev region-balanced estimates and size distributions; do not call an empty calibration region proof of an absent semantic group.',
        sklearn_version=sklearn.__version__,forecast=dict(each_cpu_core_hours_bound=15,host_gib=10,new_disk_gib=.02),
        stopping='A failed region fit limits cohort analysis only; it does not block architecture, mean-quality or dimension comparisons. No new labels/data and no tuning k against dev outcomes.'))
    for ds in ['openalex','monet']:
        enqueue(spec('08-source-regions-'+ds,MODULE+'.source_cohorts',['run',ds],threads=4,memory=10,seconds=10800,disk=.02,
            outputs=[ROOT/'data'/ds/'source-regions-v1/complete.json'],card='U5',experiment='UC-U5-source-regions-v1',
            registration=REG,sources=[__file__,sources.__file__]),
            [dict(path=str(ROOT/'data'/ds/'evaluation-v1/complete.json'),status='complete')])


def run(ds):
    t=time.monotonic();r=read(REG);checked(r['source']);checked(r['reader']);s=sources.Source(ds)
    import sklearn
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    assert sklearn.__version__==r['sklearn_version']
    out=ROOT/'data'/ds/'source-regions-v1';out.mkdir(exist_ok=True)
    calibration=s.role('calibration').materialize()
    with threadpool_limits(limits=4):
        km=KMeans(n_clusters=64,init='k-means++',n_init=1,max_iter=100,tol=1e-4,random_state=271028).fit(calibration)
        role=s.role('train_A_4000000');labels=np.empty(len(role),np.uint8);distance=np.empty(len(role),np.float32)
        order=np.argsort(role.rows,kind='stable')
        for begin in range(0,len(role),20000):
            pos=order[begin:begin+20000];x=role[pos];lab=km.predict(x)
            labels[pos]=lab;distance[pos]=np.sum((x-km.cluster_centers_[lab])**2,axis=1)
        er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']))
        qlab=km.predict(q['vectors']);qdist=np.sum((q['vectors']-km.cluster_centers_[qlab])**2,axis=1)
    components=np.load(ROOT/'data'/ds/'components.u32.npy',mmap_mode='r');families=components[role.rows]
    counts={}
    for n in [1000000,4000000]:
        counts[str(n)]=dict(records=np.bincount(labels[:n],minlength=64).tolist(),
            families=[int(len(np.unique(families[:n][labels[:n]==k]))) for k in range(64)])
    np.savez_compressed(out/'regions.npz',centers=km.cluster_centers_,training_labels=labels,training_squared_distance=distance,
        query_labels=qlab,query_squared_distance=qdist,calibration_labels=km.labels_)
    immutable(out/'complete.json',dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),dataset=ds,
        roles=bind(s.role_path),evaluation=bind(ROOT/'data'/ds/'evaluation-v1/complete.json'),artifacts=bind(out/'regions.npz'),
        source_region_counts=counts,calibration_counts=np.bincount(km.labels_,minlength=64).tolist(),
        iterations=int(km.n_iter_),inertia=float(km.inertia_),elapsed_seconds=time.monotonic()-t,completed_utc=now()))
    s.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
