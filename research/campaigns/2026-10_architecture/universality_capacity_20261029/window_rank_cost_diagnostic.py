"""Bounded calibration-only attribution of H14 exact-rank cost failures."""
from .common import *
from . import window_population_four_million as study, capacity_dimension
from . import window_population_four_million_evaluate as evaluation
from .hierarchy_score_ids_v3 import canonical_subtruth
from .jobs import spec, enqueue
from experiments.universality_capacity_20261028 import observed_training
import cProfile, pstats, time, sys, math, shutil
import numpy as np

REG=ROOT/'registrations/hierarchy-window-rank-cost-diagnostic-v1.json'
ENROLLED=ROOT/'audits/hierarchy-window-rank-cost-diagnostic-enrollment-v1.json'
EXPERIMENT='UC-B2-H14D-reference-validation-cost-v1'
def directory(ds):return ROOT/'hierarchy'/ds/'window-rank-cost-diagnostic-v1'


def run(ds):
    start=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    _,pre,roles,_,_=evaluation.role_metadata(ds)
    pr=read(study.directory(ds)/'projection-d2.json');a=np.load(checked(pr['arrays']))
    qi=np.asarray(roles['query_ids'],np.int64);ri=np.asarray(roles['reference_ids'],np.int64)
    qm,rm=a['queries_global'],a['reference_global'];qo,ro=a['query_owner'],a['reference_owner']
    tr=observed_training.load_truth(checked(pre['current_truth']).parent)
    cal=np.arange(4096,4352);labels=np.unique(qo[cal]);assert len(labels)==16
    witness=np.asarray([cal[np.flatnonzero(qo[cal]==label)[0]] for label in labels])
    out=directory(ds);out.mkdir(parents=True,exist_ok=True);observations=[]
    for name,ix in [('one_per_owner',witness),('full_calibration',cal)]:
        profiler=cProfile.Profile();tick=time.monotonic();profiler.enable()
        value=evaluation.measured_score(qm[ix],rm,qi[ix],ri,canonical_subtruth(tr,ix,qi[ix]),qo[ix],ro,True)
        profiler.disable();elapsed=time.monotonic()-tick
        path=out/(name+'.pstats');profiler.dump_stats(str(path));stats=pstats.Stats(profiler)
        top=[]
        for (filename,line,function),(cc,nc,tt,ct,callers) in sorted(stats.stats.items(),key=lambda kv:kv[1][3],reverse=True)[:35]:
            top.append(dict(file=filename,line=line,function=function,primitive_calls=cc,total_calls=nc,self_seconds=tt,cumulative_seconds=ct))
        observations.append(dict(name=name,query_count=len(ix),owners=labels.tolist(),elapsed_seconds=elapsed,
            profile=bind(path),top_cumulative=top,calibration_query_ids_sha256=study.atlas.sha_bytes(qi[ix]),
            rank_checksum=study.atlas.sha_bytes(value['rank_strictly_closer'])))
        write(out/'live.json',dict(status='running',observations=observations,updated_utc=now()))
    immutable(out/'complete.json',dict(status='complete',registration=bind(REG),dataset=ds,
        observations=observations,projection=bind(study.directory(ds)/'projection-d2.json'),
        source_truth=pre['current_truth'],elapsed_seconds=time.monotonic()-start,completed_utc=now(),
        scope='Calibration-only execution attribution. Both sizes contain all16owners; no quality result, gate change or follow-up execution is authorized. Ordered shared-host timings and profiling overhead prevent a causal speedup claim. Original failures and costs remain.'))


def register():
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    assert not REG.exists();parent=study.registry();failures=[]
    for p in sorted((ROOT/'jobs').glob('42-window4m-score-*/receipt.json')):
        if read(p)['status']=='failed':failures.append(bind(p))
    assert failures
    paths=list(dict.fromkeys([__file__,*[v['path'] for v in parent['sources']]]))
    jobs=[dict(id='45-window-rank-cost-'+ds,dataset=ds,seconds=600,threads=2,memory=16,disk=.004,gpu=False) for ds in ('openalex','monet')]
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        peak=actual+sum(j['disk_gib'] for j in pending)+.008+.02+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        scores=[j for j in pending if j['id'].startswith('42-window4m-score-')]
        assert all(j['threads']==2 and j['memory_gib']==12 and not j['gpu'] for j in scores)
        schedule=sum(j['seconds']+20 for j in [*jobs,*[j for j in pending if j not in scores]])+math.ceil(len(scores)/4)*1820
        assert datetime.now(timezone.utc).timestamp()+schedule<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            parent=bind(study.REG),sources=[bind(p) for p in paths],known_failed_attempts=failures,
            hypothesis='Repeated global reference validation/sorting inside16owner-specific tree and metric calls may dominate calibration cost. A fixed16owner calibration roster at16and256queries distinguishes a substantial fixed component from query-proportional rank work.',
            roles='Existing first256 calibration queries only; one-per-owner subset is the first calibration query in each owner. Both datasets, unchanged overview_window/current4M control, no selection by timings or quality. No confirmation/reserve.',
            recipe='One instrumented call per roster using the exact frozen scorer. Persist function attribution, elapsed time and checksums; no quality summaries. The original1800s score bound/gates remain frozen. Changed execution needs a separately qualified and registered identity.',
            stopping='600wall seconds per dataset, one attempt; no repeated unchanged retries. Incomplete diagnostics remain unresolved.',
            forecasts=dict(**bounds,actual_storage_gib=actual,prospective_storage_with_all_reservations_and_closeout_gib=peak,
                all_non_score_serial_plus_four_score_worker_waves_seconds=schedule,new_retained_gib_bound=.03),stages=jobs))
        for d in jobs:
            j=spec(d['id'],MODULE+'.window_rank_cost_diagnostic',['run',d['dataset']],threads=2,memory=16,seconds=600,disk=.004,
                outputs=[directory(d['dataset'])/'complete.json'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup'
            enqueue(j,[dict(path=str(ENROLLED),status='complete'),dict(path=str(study.directory(d['dataset'])/'projection-d2.json'),status='complete')])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[d['id'] for d in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
