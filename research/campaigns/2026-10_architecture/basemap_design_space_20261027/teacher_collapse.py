"""One bounded diagnostic: dense affinity versus initialization in small teachers."""
from .common import *
from .jobs import enqueue,spec
from .local_teachers import TEACHER_PYTHON
import sys
import time
import numpy as np

REG=ROOT/'registrations/teacher-collapse-diagnostic-v1.json'
OUT=ROOT/'reports/teacher-collapse-diagnostic-v1.json'
FOLDER=ROOT/'targets/teacher-collapse-v1'


def register():
    from experiments.openalex_scale48_20261024 import reference_core
    from experiments.benchmark_20261019 import truth,metrics
    original=ROOT/'reports/local-teacher-quality-v1.json';d=read(original)
    population=[a for a in d['records'] if a['role']=='fit' and a['size']==32 and a['view']==0]
    selected={label:sorted([a for a in population if (a['summaries']['teacher']['exact_coordinate_collisions']==30)==collapsed],key=lambda a:a['index'])[:8]
        for label,collapsed in [('collapsed',True),('noncollapsed',False)]}
    immutable(REG,dict(status='registered',experiment_id='BDS-P2A-teacher-collapse-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),teacher=bind(original),
        substrate=bind(ROOT/'reports/pilot-substrate-v1.json'),reference_core=bind(reference_core.__file__),
        truth=bind(truth.__file__),metrics=bind(metrics.__file__),
        roster={label:[dict(index=a['index'],arrays=a['arrays']) for a in v] for label,v in selected.items()},
        observation='78 of1533 retained teacher contexts have one unique coordinate, all at size32. Fit-view0 has12 of128. No student fit result informed this diagnostic.',
        question='Does reducing binary neighbor density rescue collapsed31-reference layouts, or does changing the initialization suffice?',
        factorial=dict(neighbors=[15,5],initialization=['retained_parent','fixed_Gaussian'],
            teacher='Same1000 steps, dof.7, theta.5, early exaggeration12, seed42, one CPU thread per layout. Initial coordinates centered and first-axis std1e-4 in both cases.',
            Gaussian='default_rng(2026102775+original_context_index).normal(size=(31,2)); no search.'),
        evaluation='Retain every selected context. Verify originalk15/parent coordinates reproduce within1e-6. Score all31 fitted rows plus separate source-IDW15 anchor against original within-context cosine top15 truth, exact ties, six budgets, inverse tails/source excess/collisions. Bootstrap unit is selected context,95% descriptive; not an independent population claim.',
        distinguishing='A k5 rescue across both initializations supports excessive affinity density as a cause within these contexts; random-init-only rescue supports initialization dependence. Neither observation validates a globally useful student or all teachers.',
        stopping='Exactly16 contexts x4 fixed conditions, no tuning or replacement of original targets/gates. P1B continues on original targets including collapse. At most600s wall,4threads,0GPU,0.03GiB.'))
    enqueue(spec('teacher-collapse-diagnostic-v1',MODULE+'.teacher_collapse',['run'],threads=4,memory=4,
        seconds=600,disk=.03,outputs=[OUT],python=TEACHER_PYTHON,card='P2A',experiment='BDS-P2A-teacher-collapse-v1',
        registration=REG,sources=[__file__,reference_core.__file__,truth.__file__,metrics.__file__,Path(__file__).with_name('common.py')],category='screen_diagnostic'))


def worker(task):
    label,record,r=task
    from scipy.sparse import csr_matrix
    from openTSNE import TSNEEmbedding,affinity
    from threadpoolctl import threadpool_limits
    from experiments.benchmark_20261019 import truth,metrics
    from .local_teachers import inverse_budgets
    p=read(checked(r['substrate']));pr=read(checked(p['registration']))
    raw=np.load(pr['gathered_vectors']['path'],mmap_mode='r');parent=np.load(pr['parent_train_coordinates']['path'],mmap_mode='r')
    with np.load(checked(record['arrays'])) as a:rows=a['rows'];ids=a['ids'];original=a['teacher_reference_coordinates']
    x=np.asarray(raw[rows],np.float32);x/=np.linalg.norm(x,axis=1,keepdims=True);base=np.asarray(parent[rows],np.float64)
    ri=ids[1:];qi=np.r_[ri,ids[0]];xx=np.vstack((x[1:],x[:1]));n=len(ri);results=[]
    with threadpool_limits(limits=1):
        dist=np.stack([truth.source_distances(v,x[1:],'cosine') for v in x[1:]]);np.fill_diagonal(dist,np.inf)
        order=np.stack([np.lexsort((ri,d)) for d in dist]);t=truth.build_truth(xx,x[1:],qi,ri,'cosine')
        anchor_distance=truth.source_distances(x[0],x[1:],'cosine');near=np.lexsort((ri,anchor_distance))[:15]
        iw=1/np.maximum(anchor_distance[near].astype(np.float64),1e-6)
        for k in [15,5]:
            ii=np.repeat(np.arange(n),k);adj=csr_matrix((np.ones(len(ii)),(ii,order[:,:k].ravel())),shape=(n,n))
            aff=affinity.PrecomputedAffinities(adj+adj.T,normalize=True)
            for init in ['retained_parent','fixed_Gaussian']:
                world=base[1:].copy() if init=='retained_parent' else np.random.default_rng(2026102775+record['index']).normal(size=(n,2))
                z=world-world.mean(0);initial=z/max(z[:,0].std(),1e-8)*1e-4
                tick=time.monotonic();m=TSNEEmbedding(initial,aff,n_jobs=1,random_state=42,dof=.7,negative_gradient_method='bh',theta=.5)
                m=m.optimize(250,exaggeration=12,momentum=.5);z=np.asarray(m.optimize(750,momentum=.8),np.float32)
                elapsed=time.monotonic()-tick;assert np.isfinite(z).all()
                replay=float(np.max(np.abs(z-original))) if k==15 and init=='retained_parent' else None
                if replay is not None:assert replay<=1e-6
                anchor=(z[near].astype(np.float64)*iw[:,None]).sum(0)/iw.sum();qm=np.vstack((z,anchor)).astype(np.float32)
                score=metrics.score_exact(qm,z,qi,ri,t,query_source=xx,reference_source=x[1:],source_metric='cosine',scaled_fractions=(.0001,.001,.01))
                inv=inverse_budgets(score);key=f'{record["index"]}-{k}-{init}'
                np.savez(FOLDER/(key+'.npz'),coordinates=z,anchor=anchor,**{name:v for name,v in score.items() if isinstance(v,np.ndarray)},inverse_budget=inv)
                results.append(dict(context=record['index'],selected_group=label,k=k,initialization=init,
                    reference_rows=n,affinity_directed_nonzero_fraction=float((adj+adj.T).nnz/(n*(n-1))),
                    unique_coordinates=len(np.unique(z,axis=0)),original_replay_max_abs=replay,
                    fitted_recall=score['recall'][:n].mean(0).tolist(),anchor_recall=score['recall'][n].tolist(),
                    fitted_zero=float(np.mean(score['recall'][:n,0]==0)),anchor_zero=bool(score['recall'][n,0]==0),
                    fitted_inverse_mean=inv[:n].mean(0).tolist(),source_excess=metrics._distance_excess_summary(score['top15_source_distance_excess']),
                    seconds=elapsed,arrays=bind(FOLDER/(key+'.npz'))))
    return results


def run():
    from concurrent.futures import ProcessPoolExecutor
    from .local_teachers import paired_interval
    started=time.monotonic();r=read(REG)
    for key in ['source','reference_core','truth','metrics']:checked(r[key])
    FOLDER.mkdir(parents=True,exist_ok=False);tasks=[(label,a,r) for label,records in r['roster'].items() for a in records]
    with ProcessPoolExecutor(max_workers=4) as pool:records=[a for batch in pool.map(worker,tasks) for a in batch]
    summary=[]
    for label in r['roster']:
        base=[a for a in records if a['selected_group']==label and a['k']==15 and a['initialization']=='retained_parent']
        for k in [15,5]:
            for init in ['retained_parent','fixed_Gaussian']:
                chosen=[a for a in records if a['selected_group']==label and a['k']==k and a['initialization']==init]
                assert [a['context'] for a in base]==[a['context'] for a in chosen]
                delta=np.array([a['fitted_recall'][0]-b['fitted_recall'][0] for a,b in zip(chosen,base)])
                summary.append(dict(group=label,k=k,initialization=init,contexts=len(chosen),collapsed=sum(a['unique_coordinates']==1 for a in chosen),
                    fitted_mean=np.mean([a['fitted_recall'] for a in chosen],axis=0).tolist(),
                    anchor_mean=np.mean([a['anchor_recall'] for a in chosen],axis=0).tolist(),
                    fitted_B15_delta_vs_original=paired_interval(delta)))
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),records=records,summary=summary,
        decisions=dict(validity='Fixed selected training contexts; original replay checked; no query-dependent teacher selection.',
            mechanism='Affinity-density and initialization interventions separated in a2x2 diagnostic.',
            utility='Within-context fitted and source-aware insertion only; no external student conclusion.',promotion='not_assessed'),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
