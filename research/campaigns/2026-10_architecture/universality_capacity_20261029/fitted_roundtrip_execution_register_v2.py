"""Prospective H32 ID adapter repair with the original science frozen."""
from .common import *
from . import fitted_roundtrip_execution_v2 as study,fitted_roundtrip_evaluate_v2 as evaluation
from . import chart_capacity_work_register as budgets
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock
import sys,resource


def draft():
    original=study.science.registry();reuse={}
    for ds in original['inputs']:
        out=study.original_directory(ds);p=read(out/'projection.json')
        reuse[ds]=dict(prepare=bind(out/'prepare.json'),projection=bind(out/'projection.json'),roster=p['roster'],arrays=p['arrays'],truth=p['truth_manifest'],
            score_failure=bind(ROOT/'jobs'/f'68-fitted-roundtrip-02-score-{ds}'/'receipt.json'),
            failed_log=bind(ROOT/'jobs'/f'68-fitted-roundtrip-02-score-{ds}'/'stdout.log'))
        assert read(checked(reuse[ds]['score_failure']))['status']=='failed'
        assert not list(out.glob('d[23]_*.json'))
    paths=list(dict.fromkeys([__file__,study.__file__,evaluation.__file__,*[b['path'] for b in original['sources']]]))
    jobs=[]
    def add(step,action,ds='shared',seconds=60,disk=.002,outputs=(),deps=()):
        jid=f'69-fitted-roundtrip-v2-{step:02d}-{action}-{ds}'
        jobs.append(dict(id=jid,action=action,dataset=ds,seconds=seconds,threads=2,memory=8 if action=='score' else 4,
            disk=disk,gpu=False,fit=False,outputs=list(map(str,outputs)),dependencies=list(deps)))
        return dict(path=str(ROOT/'jobs'/jid/'receipt.json'))
    qual=add(0,'qualify',outputs=[study.QUAL])
    for ds in original['inputs']:
        out=study.directory(ds)
        score=add(1,'score',ds,seconds=900,disk=.006,outputs=[out/'score-attempt.json'],deps=[qual])
        add(2,'compare',ds,seconds=300,disk=.002,outputs=[out/'contrasts.json'],deps=[score])
    return original,reuse,paths,jobs


def register():
    start=resource.getrusage(resource.RUSAGE_SELF);assert not study.REG.exists();original,reuse,paths,jobs=draft()
    receipts=[]
    for d in original['stages']:
        p=ROOT/'jobs'/d['id']/'receipt.json';v=read(p)
        assert v['status']==('failed' if d['action']=='score' else 'complete');receipts.append(bind(p))
    review=ROOT/'audits/fitted-roundtrip-evaluation-prospective-review-v2.json'
    assert read(review)['status']=='passed' and read(review)['sources']==[bind(p) for p in paths]
    with admission_lock(ROOT):
        f=budgets.forecast(jobs);assert not budgets.failures(f),budgets.failures(f)
        immutable(study.REG,dict(status='registered',experiment_id=study.EXPERIMENT,created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),scientific_registration=bind(study.science.REG),
            sources=[bind(p) for p in paths],reuse_inputs=reuse,original_terminal_receipts=receipts,prospective_review=bind(review),stages=jobs,forecasts=f,
            diagnosis='Both original CPU scorers stopped before any profile/cost outcome: saved role IDs are uint32, while the existing target builder canonicalizes to int64 before identity hashing. Integer values/order are identical; dtype-sensitive hashes correctly rejected the unc canonicalized adapter.',
            change='Losslessly cast query/reference stable IDs to int64 in the separately named evaluator before hashing/ranking; qualification requires exact round-trip integer values/order and both target identity hashes. Redirect new score/contrast outputs to their explicit v2 directory; all projection/roster/target references remain bound to original valid artifacts.',
            unchanged='Original hypotheses, both datasets/dimensions/methods, frozen training roles, target numerical arithmetic/ties, query coordinates, fitted references, scorer/oracle formulas, profiles, contrasts, uncertainty and original900/300s score/compare bounds. No target, projection or fit repeated; no tolerance relaxed or assertion bypassed.',
            scope='One bounded implementation repair after ID representation diagnosis, not scientific seed/draw replication. Original failed charges and partial/unresolved comparisons preserved. The original scientific registration remains authoritative for the training-only estimand.',
            qualification='Before new scoring, verify all actual uint32 role IDs cast to int64 and back without value/order changes, matching target query/reference/set hashes in both datasets. Existing valid source/solver/self-exclusion/rank qualifications remain bound.',
            stopping='All5 CPU stages admitted together under full reservations, physical floors and existing numerical cutoff. A new failure remains unresolved; no automatic repeated unchanged attempt.',promotion='Not assessed'))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])
            j=spec(d['id'],MODULE+'.fitted_roundtrip_execution_v2',args,threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],
                outputs=d['outputs'],card='U4',experiment=study.EXPERIMENT,registration=study.REG,sources=paths,category='diagnostic')
            j['research_phase']='larger_followup';enqueue(j,[dict(path=str(study.ENROLLED),status='complete'),*d['dependencies']])
        immutable(study.ENROLLED,dict(status='complete',registration=bind(study.REG),jobs=[d['id'] for d in jobs],forecasts=f,created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF)
    immutable(ROOT/'accounting/fitted-roundtrip-evaluation-preparation-v2.json',dict(card='U4',category='preparation',
        cpu_seconds=max(20.,u.ru_utime+u.ru_stime-start.ru_utime-start.ru_stime+1),gpu_stage_seconds=0.,scope='ID failure diagnosis, exact source-difference review and bounded repair registration.',created_utc=now()))
    print(json.dumps(dict(registration=bind(study.REG),forecasts=f),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
