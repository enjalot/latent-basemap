"""P2A: source-context teacher quality, separately from held-out insertion."""
from .common import *
from .jobs import enqueue, spec
import sys
import time
import numpy as np

REG = ROOT/'registrations/local-teacher-quality-v1.json'
OUT = ROOT/'reports/local-teacher-quality-v1.json'
FOLDER = ROOT/'targets/local-teachers-v1'
TEACHER_PYTHON = '/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'


def register():
    from experiments.openalex_scale48_20261024 import reference_core
    from experiments.benchmark_20261019 import truth, metrics
    substrate = ROOT/'reports/pilot-substrate-v1.json'
    assert read(substrate)['status'] == 'complete'
    immutable(REG, dict(status='registered', experiment_id='BDS-P2A-teacher-quality-v1',
        created_utc=now(), campaign=bind(ROOT/'campaign.json'),
        portfolio=bind(ROOT/'registrations/portfolio-v1.json'), source=bind(__file__),
        substrate=bind(substrate), teacher_source=bind(reference_core.__file__),
        truth_source=bind(truth.__file__), metric_source=bind(metrics.__file__),
        question='Do cold local teachers contain useful relationships on fitted context rows, and how much of that survives a separately declared held-out insertion rule?',
        population='All511 complete registered source-context sets,128 fitting anchors and127/128 validation anchors at sizes32/256, three fixed context views each. Bounded source neighborhoods; no claim of exact-global top256 or1M-reference utility.',
        exposure='Remove anchor before every local fit. All other internal-validation rows were excluded at context construction. Parent has historical exposure to internal-validation rows; these are validation for new residuals, not fully unseen baseline data.',
        teacher=dict(recipe='Retained cold1000 binary-symmetric15-neighbor openTSNE recipe',
            graph='Exact cosine distances by benchmark FP32 explicit-sum arithmetic within each reference context; self first then15 closest with stable-ID ties.',
            seed=42, initialization='Same parent coordinates centered and first-axis-standardized to1e-4',
            reference_rows=[31,255], optimization_steps=1000, dof=.7, theta=.5),
        insertion=dict(name='source-IDW15', formula='Inverse max(cosine distance,1e-6) barycenter of nearest15 fitted teacher references; stable-ID ties.',
            limitation='A diagnostic source-aware insertion rule, not a pointwise deployable student or teacher quality ceiling.'),
        evaluation=dict(fitted_queries='16 evenly spaced positions in each fitted reference context',
            heldout_queries='The single context anchor, scored separately',
            source_truth='Exact within-context cosine top15, all FP32 cutoff ties retained fractionally',
            map_truth='Exhaustive FP64 squared Euclidean ranks with fractional exact map ties',
            budgets=[15,250,2000], fractions=[.0001,.001,.01],
            caveat='Report actual clipped budgets. Broad budgets saturate small contexts; they cannot establish global utility.',
            primary='Teacher-minus-parent B15, separately by fitted/insertion, fit/validation anchor role, and context size.',
            practical_margin=.005, student_followup_priority_margin=.05,
            uncertainty='10000 paired anchor-family bootstrap draws;95% descriptive intervals conditional on fixed graph, context construction and optimizer seed. No promotion or family-wide superiority claim.',
            other=['zero-recovery rate','inverse recovery budgets','source-distance excess','source-vs-map k15-radius Spearman','collisions','teacher construction/insertion costs']),
        stopping='One fixed teacher recipe and insertion rule, all registered contexts. Hard3600s safety stop; completed contexts resumable, incomplete roster unresolved. Diagnose insertion failure independently from fitted teacher quality.',
        forecast=dict(gpu_hours=0,cpu_core_hours=2.0,hard_wall_seconds=3600,threads=4,peak_ram_gib=16,storage_gib=.15)))
    enqueue(spec('local-teacher-quality-v1', MODULE+'.local_teachers', ['run'],
        threads=4, memory=16, seconds=3600, disk=.15, python=TEACHER_PYTHON,
        outputs=[OUT], card='P2A', experiment='BDS-P2A-teacher-quality-v1',
        registration=REG, sources=[__file__,reference_core.__file__,truth.__file__,metrics.__file__,
            REPO/'experiments/openalex_windows_20261024/joint_bh_core.py',
            Path(__file__).with_name('prepare_pilot.py'),Path(__file__).with_name('common.py')]))


def inverse_budgets(score):
    off=score['truth_offsets'];w=score['truth_weights']
    rank=score['rank_strictly_closer'];ties=score['rank_tie_count']
    result=[]
    for a,b in zip(off[:-1],off[1:]):
        r=rank[a:b];t=ties[a:b];mass=w[a:b]
        # Fractional tie credit is piecewise linear; integer budgets retain it.
        budgets=np.arange(1,int(score['eligible_reference_count'][len(result)])+1)
        credit=(np.minimum(np.maximum(budgets[:,None]-r[None,:],0),t[None,:])/t[None,:])@mass/15
        result.append([int(budgets[np.flatnonzero(credit>=v-1e-12)[0]]) for v in [.5,.9,1.]])
    return np.asarray(result,np.int64)


def worker(task):
    index, meta, rows, paths = task
    dest=FOLDER/f'{index:04d}.npz';receipt=FOLDER/f'{index:04d}.json'
    if receipt.exists():
        r=read(receipt);checked(r['arrays']);return r
    from threadpoolctl import threadpool_limits
    from scipy.stats import spearmanr
    from experiments.benchmark_20261019 import truth, metrics
    from experiments.openalex_scale48_20261024.reference_core import cold_layout
    from .prepare_pilot import normalized
    started=time.monotonic()
    with threadpool_limits(limits=1):
        cache=np.load(paths['vectors'],mmap_mode='r')
        parent=np.load(paths['coordinates'],mmap_mode='r')
        ids=np.load(paths['ids'],mmap_mode='r')[rows].astype(np.int64)
        x=normalized(cache[rows]);base=np.asarray(parent[rows],np.float32)
        xr=x[1:];ri=ids[1:];n=len(xr)
        dist=np.stack([truth.source_distances(v,xr,'cosine') for v in xr])
        np.fill_diagonal(dist,np.inf)
        near=np.stack([np.lexsort((ri,d))[:15] for d in dist])
        graph=np.column_stack((np.arange(n),near))
        tick=time.monotonic();z=cold_layout(base[1:],graph,42)
        fit_seconds=time.monotonic()-tick
        tick=time.monotonic();ad=truth.source_distances(x[0],xr,'cosine')
        apos=np.lexsort((ri,ad))[:15];weight=1/np.maximum(ad[apos].astype(np.float64),1e-6)
        anchor=np.sum(z[apos].astype(np.float64)*weight[:,None],axis=0)/weight.sum()
        insertion_seconds=time.monotonic()-tick
        fitted_positions=np.linspace(0,n-1,16,dtype=np.int64)
        query_x=np.vstack((xr[fitted_positions],x[0]))
        query_ids=np.r_[ri[fitted_positions],ids[0]]
        query_parent=np.vstack((base[1:][fitted_positions],base[0]))
        query_teacher=np.vstack((z[fitted_positions],anchor)).astype(np.float32)
        t=truth.build_truth(query_x,xr,query_ids,ri,'cosine')
        saved=dict(rows=rows,ids=ids,teacher_reference_coordinates=z,
            teacher_anchor_coordinate=anchor.astype(np.float32),query_ids=query_ids,
            query_fitted_positions=fitted_positions,source_cutoff=t['cutoff'])
        summary={}
        for arm,qm,rm in [('parent',query_parent,base[1:]),('teacher',query_teacher,z)]:
            s=metrics.score_exact(qm,rm,query_ids,ri,t,query_source=query_x,
                reference_source=xr,source_metric='cosine',scaled_fractions=(.0001,.001,.01))
            for key in ['recall','coverage','excluded_mass','eligible_but_missed','actual_budget',
                'requested_budget','map_top15_reference_positions','rank_strictly_closer',
                'rank_tie_count','truth_offsets','truth_ids','truth_weights','eligible_reference_count',
                'top15_source_distance_excess']:
                if key in s:saved[arm+'.'+key]=s[key]
            saved[arm+'.inverse_budget']=inverse_budgets(s)
            dm=((np.asarray(rm,np.float64)[:,None]-np.asarray(rm,np.float64)[None,:])**2).sum(-1)
            np.fill_diagonal(dm,np.inf)
            radii=np.sqrt(np.partition(dm,14,axis=1)[:,14])
            source_r=np.partition(dist,14,axis=1)[:,14]
            rho=float(spearmanr(source_r,radii).statistic)
            summary[arm]=dict(radius_spearman=rho if np.isfinite(rho) else None,
                exact_coordinate_collisions=n-len(np.unique(rm,axis=0)),
                radius_quantiles=np.quantile(radii,[0,.1,.5,.9,1]).tolist())
        # All original per-query evidence stays available; aggregation is separate.
        np.savez(dest,**saved)
        result=dict(index=index,role=meta['role'],anchor=meta['anchor'],size=meta['size'],
            view=int(meta['context_indices'].index(index)),arrays=bind(dest),status='complete',
            summaries=summary,fit_seconds=fit_seconds,insertion_seconds=insertion_seconds,
            elapsed_seconds=time.monotonic()-started,reference_rows=n,completed_utc=now())
        immutable(receipt,result);return result


def paired_interval(values,seed=2026102703):
    values=np.asarray(values,np.float64)
    rng=np.random.default_rng(seed)
    boot=np.mean(values[rng.integers(0,len(values),size=(10000,len(values)))],axis=1)
    return dict(mean=float(np.mean(values)),ci95=np.quantile(boot,[.025,.975]).tolist(),
        units=len(values),unit='context anchor; three views averaged within anchor')


def aggregate(records):
    report=[]
    for role in ['fit','validation']:
        for size in [32,256]:
            selected=[r for r in records if r['role']==role and r['size']==size]
            for panel,sl in [('fitted',slice(0,16)),('insertion',slice(16,17))]:
                byanchor={};arm_values={arm:[] for arm in ['parent','teacher']}
                for record in selected:
                    with np.load(record['arrays']['path']) as a:
                        delta=a['teacher.recall'][sl].mean(0)-a['parent.recall'][sl].mean(0)
                        byanchor.setdefault(record['anchor'],[]).append(delta)
                        for arm in arm_values:
                            rec=a[arm+'.recall'][sl]
                            entry=dict(recall=rec.mean(0).tolist(),zero=float(np.mean(rec[:,0]==0)),
                                inverse=a[arm+'.inverse_budget'][sl].mean(0).tolist())
                            key=arm+'.top15_source_distance_excess'
                            if key in a:entry['excess']=float(np.mean(a[key][sl]))
                            arm_values[arm].append(entry)
                delta=np.stack([np.mean(v,axis=0) for v in byanchor.values()])
                report.append(dict(role=role,size=size,panel=panel,contexts=len(selected),
                    deltas=[paired_interval(delta[:,i]) for i in range(6)],
                    arms={arm:{k:np.mean([v[k] for v in vals],axis=0).tolist() for k in vals[0]}
                        for arm,vals in arm_values.items()},
                    practical_margin=.005,student_followup_priority_margin=.05,
                    qualifies_for_student_investigation=bool(np.mean(delta[:,0])>=.05)))
    return report


def run():
    from concurrent.futures import ProcessPoolExecutor
    started=time.monotonic();r=read(REG)
    for key in ['source','teacher_source','truth_source','metric_source']:checked(r[key])
    p=read(checked(r['substrate']));pr=read(checked(p['registration']));b=read(checked(pr['base']))
    paths=dict(vectors=str(checked(pr['gathered_vectors'])),coordinates=str(checked(pr['parent_train_coordinates'])),
        ids=b['roles']['train']['ids'])
    meta=read(checked(p['arrays']['contexts_metadata']))
    offsets=np.load(checked(p['arrays']['contexts.offsets']))
    rows=np.load(checked(p['arrays']['contexts.parent_positions']))
    tasks=[]
    for m in meta:
        if m['status']!='complete':continue
        for i in m['context_indices']:
            tasks.append((i,m,rows[offsets[i]:offsets[i+1]],paths))
    FOLDER.mkdir(parents=True,exist_ok=True)
    records=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for record in pool.map(worker,tasks,chunksize=1):
            records.append(record)
            if len(records)%100==0:print(json.dumps(dict(completed=len(records),total=len(tasks))),flush=True)
    summary=aggregate(records)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        population=r['population'],records=records,summary=summary,
        total_fit_cpu_seconds=sum(v['fit_seconds'] for v in records),
        total_insertion_cpu_seconds=sum(v['insertion_seconds'] for v in records),
        decisions=dict(validity='Complete frozen source contexts; held-out anchors omitted from teacher fitting.',
            mechanism='Compare fitted and inserted rows separately; context disagreement is analyzed under independent P2B identity.',
            utility='Only within bounded contexts; full global student utility remains untested.',
            promotion='not_assessed'),
        predecessor_confirmation_opened=False,elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print(json.dumps(dict(status='complete',summary=summary)),flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
