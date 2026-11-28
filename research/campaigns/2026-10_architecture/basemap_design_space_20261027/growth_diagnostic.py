"""P6 initial identifiability and affected-set cost diagnostic."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/growth-affected-sets-v1.json'
OUT=ROOT/'reports/growth-affected-sets-v1.json'


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-P6-affected-sets-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),portfolio=bind(ROOT/'registrations/portfolio-v1.json'),
        source=bind(__file__),roles=bind(ROOT/'reports/data-roles-v1.json'),
        substrate=bind(ROOT/'reports/pilot-substrate-v1.json'),
        hypothesis='The locality of an arrival determines whether a selective update can save work; a uniformly dispersed half-support arrival may touch nearly every chart before any optimizer is chosen.',
        identifiability='The inherited2M parent already saw all pilot arrival rows. It cannot be an old-only pretrained baseline. This initial diagnostic uses only old-row source features to fit prototypes and makes no new-record generalization or map-fidelity claim.',
        prototypes=dict(count=16,fit_rows='65536 evenly spaced old-role positions',algorithm='MiniBatchKMeans',
            seed=2026102761,n_init=1,batch_size=2048,max_iter=40,normalization='unit input and unit fitted centers'),
        arrival_orders=['registered uniform family-closed role order','same IDs sorted by frozen old-prototype chart, then original order'],
        arrival_batch_sizes=[128,1024,8192,'all'],
        measures=['hard/top2 chart loads','old/new source-edge support and isolates',
            'one/two-hop affected old records','charts touched by arrivals','edge work within affected set and boundary constraints retained'],
        stopping='Fixed source audit only. If selectivity degenerates, preserve that cost finding and forecast an old-only coordinate study; do not call incremental geometry rejected.',
        forecast=dict(cpu_core_hours=.2,gpu_hours=0,hard_wall_seconds=900,threads=4,memory_gib=8,storage_gib=.05)))
    enqueue(spec('growth-affected-sets-v1',MODULE+'.growth_diagnostic',['run'],threads=4,memory=8,
        seconds=900,disk=.05,outputs=[OUT],card='P6',experiment='BDS-P6-affected-sets-v1',
        registration=REG,sources=[__file__,Path(__file__).with_name('common.py')]))


def run():
    from sklearn.cluster import MiniBatchKMeans
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(REG);checked(r['source'])
    roles=read(checked(r['roles']));p=read(checked(r['substrate']))
    fit=np.load(checked(roles['arrays']['fit.parent_positions']));old=np.load(checked(roles['arrays']['old.parent_positions']))
    oldmask=np.isin(fit,old);new=np.flatnonzero(~oldmask);oldpos=np.flatnonzero(oldmask)
    x=np.load(checked(p['arrays']['fit.vectors.f32']),mmap_mode='r')
    with threadpool_limits(limits=4):
        sample=oldpos[np.linspace(0,len(oldpos)-1,65536,dtype=np.int64)]
        k=MiniBatchKMeans(n_clusters=16,random_state=r['prototypes']['seed'],n_init=1,
            batch_size=2048,max_iter=40).fit(np.asarray(x[sample]))
        centers=k.cluster_centers_;centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        routes=np.empty((len(x),2),np.int32)
        for begin in range(0,len(x),8192):
            score=np.asarray(x[begin:begin+8192])@centers.T
            routes[begin:begin+len(score)]=np.argsort(-score,axis=1,kind='stable')[:,:2]
        with np.load(checked(p['arrays']['fuzzy_edges'])) as e:
            src=e['sources'];dst=e['targets'];weight=e['weights']
        oldedges=oldmask[src]&oldmask[dst];newedges=~oldmask[src]&~oldmask[dst]
        degree=np.bincount(src,minlength=len(x));olddegree=np.bincount(src[oldedges],minlength=len(x))
        summary=[]
        localized=new[np.argsort(routes[new,0],kind='stable')]
        for order,arrival in [('uniform_role_order',new),('same_ids_chart_order',localized)]:
            for number in [128,1024,8192,len(new)]:
                touched=np.zeros(len(x),bool);touched[arrival[:number]]=True
                available=oldmask|touched
                chart=np.unique(routes[touched,0]);top2=np.unique(routes[touched])
                stages=[]
                for hop in [0,1,2]:
                    if hop:
                        endpoint=touched[src]&available[dst]
                        expand=dst[endpoint];touched[expand]=True
                    internal=touched[src]&touched[dst]
                    boundary=(touched[src]^touched[dst])&available[src]&available[dst]
                    stages.append(dict(hops=hop,old_rows=int(np.sum(touched&oldmask)),
                        old_fraction=float(np.mean(touched[oldmask])),total_rows=int(touched.sum()),
                        internal_edges=int(internal.sum()),boundary_edges=int(boundary.sum()),
                        edge_fraction_with_boundary=float(np.mean(internal|boundary)),
                        retained_boundary_weight=float(weight[boundary].sum(dtype=np.float64))))
                summary.append(dict(order=order,arrival_rows=number,hard_charts_touched=len(chart),
                    top2_charts_touched=len(top2),stages=stages))
        folder=ROOT/'data/growth-diagnostic-v1';folder.mkdir(exist_ok=False)
        np.savez(folder/'prototypes-and-routes.npz',prototypes=centers,routes=routes,
            old_pilot_positions=oldpos,new_pilot_positions=new,localized_new_order=localized)
        immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
            artifacts=bind(folder/'prototypes-and-routes.npz'),old_rows=len(oldpos),new_rows=len(new),
            prototype_fit_rows=len(sample),hard_chart_loads={key:np.bincount(routes[mask,0],minlength=16).tolist()
                for key,mask in [('old',oldmask),('new',~oldmask)]},
            graph=dict(edges=len(src),old_old_edges=int(oldedges.sum()),new_new_edges=int(newedges.sum()),
                cross_old_new_edges=int(np.sum(~oldedges&~newedges)),old_only_isolated=int(np.sum(olddegree[oldmask]==0)),
                full_pilot_isolated=int(np.sum(degree==0))),affected_sets=summary,
            decisions=dict(validity='Training-only old prototype fit; same arrival identities under both fixed orders; complete old/fit family nesting.',
                mechanism='Measures how incoming support propagates update requirements through fixed source edges and charts.',
                utility='Selective-work opportunity only. No coordinate update, old/new map quality or movement outcome yet.',promotion='not_assessed'),
            next_distinguishing_observation='An old-only PCA/native coordinate baseline followed by frozen insertion, global replay and hard/soft anchors can test geometry. Preserve this source-support sparsity and compare identical arrival IDs.',
            elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print(json.dumps(dict(status='complete',old=len(oldpos),new=len(new),affected_sets=summary)),flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
