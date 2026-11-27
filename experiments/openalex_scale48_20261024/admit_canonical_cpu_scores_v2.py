"""Admit qualified CPU canonical scores without changing fitted maps or truth."""
from .common import *
from . import canonical_cpu_scores as adapter
from .density_dino4m_runtime_admission import process
from .stage_benchmarks import job
from . import canonical_cpu_score_review as reviewer
from .scheduler_phase_v3 import validate as validate_job
import signal
import time

PROOF=ROOT/'reports/canonical-cpu-scores-admission-v1.json'


def run():
    q=adapter.validate();assert not adapter.REG.exists() and not PROOF.exists()
    rows=q['jobs'];assert len(rows)==36
    activation=read(ROOT/'reports/queue-v20-activation-v1.json')
    pid=activation['new_queue_pid'];controller=process(pid)
    assert controller['argv'].strip()==PYTHON+' -m '+MODULE+'.queue_phase_v20 run'
    assert controller['start_ticks']==activation['new_controller']['start_ticks']
    stopped=False;tick=time.monotonic()
    try:
        os.kill(pid,signal.SIGSTOP);stopped=True
        for _ in range(100):
            if process(pid)['state']=='T':break
            time.sleep(.001)
        assert process(pid)['state']=='T'
        for row in rows:
            assert bind(row['queue']['path'])==row['queue'] and bind(row['original_job']['path'])==row['original_job']
            folder=ROOT/'jobs'/row['id']
            assert not (folder/'state.json').exists() and not (folder/'receipt.json').exists()
            assert not (ROOT/'queue-cancelled'/(row['id']+'.json')).exists()
            assert not any(Path(p).exists() for p in row['revised_spec']['expected_outputs'])
        replacements={str(ROOT/'jobs'/r['id']/'receipt.json'):str(ROOT/'jobs'/r['revised_spec']['id']/'receipt.json') for r in rows}
        old_receipts=set(replacements);reviews=[]
        routine,structural=reviewer.build()
        for qp in (ROOT/'queue').glob('*.json'):
            if (ROOT/'queue-cancelled'/qp.name).exists():continue
            queued=read(qp)
            if not old_receipts.intersection(queued['dependencies']):continue
            sp=read(queued['job']['path'])
            assert sp['argv'][2]==MODULE+'.benchmark_score_review' and len(set(queued['dependencies']).intersection(old_receipts))==6
            assert not (ROOT/'jobs'/sp['id']/'state.json').exists()
            assert not any(Path(p).exists() for p in sp['expected_outputs'])
            revised=dict(sp,id=sp['id']+'-cpu-v3',argv=[PYTHON,'-m',MODULE+'.canonical_cpu_score_review',*sp['argv'][3:]])
            validate_job(revised,read(ROOT/'campaign.json'))
            reviews.append(dict(original_queue=bind(qp),original_job=queued['job'],revised_spec=revised,
                dependencies=[replacements.get(dep,dep) for dep in queued['dependencies']],priority=queued['priority']))
        assert len(reviews)==6
        old_review_receipts={str(ROOT/'jobs'/read(r['original_job']['path'])['id']/'receipt.json') for r in reviews}
        review_ids={read(r['original_job']['path'])['id'] for r in reviews}
        for p in (ROOT/'queue').glob('*.json'):
            if (ROOT/'queue-cancelled'/p.name).exists():continue
            queued=read(p)
            assert not old_review_receipts.intersection(queued['dependencies'])
            if queued['id'] not in review_ids:assert not old_receipts.intersection(queued['dependencies'])
        immutable(reviewer.QUAL,dict(status='passed',source=bind(reviewer.__file__),original=bind(reviewer.original.__file__),
            structural_proof=structural,all36_receipt_replacements=replacements,six_review_specs_valid=True,
            old_review_receipts_have_no_dependents=True,numerical_assertions_unchanged=True,
            execution_scope='Static receipt-routing qualification; every original six-panel review executes on completed CPU outcomes before publication.',
            completed_utc=now()))
        entries=[]
        for row in rows:
            queued=read(row['queue']['path']);revised=row['revised_spec']
            priority={'ref-heldout':26,'ref-train-4m':27,'3x-train-4m':28}[revised['argv'][-1]]
            immutable(ROOT/'queue-cancelled'/(row['id']+'.json'),dict(
                reason='Unstarted map score moved to qualified CPU ranks; frozen maps, exact public source truth, stable IDs, budgets, six scalar full-reference witnesses and output paths retained.',
                successor=revised['id'],admission=str(adapter.REG),cancelled_utc=now()))
            job(revised['id'],revised['argv'],gpu=False,fit=False,seconds=revised['seconds'],threads=revised['threads'],
                memory=revised['memory_gib'],disk=revised['disk_gib'],outputs=revised['expected_outputs'],
                dependencies=[*queued['dependencies'],adapter.REG,PROOF],priority=priority,env=revised['env'])
            sp=ROOT/'specs'/(revised['id']+'.job.json');assert read(sp)==revised
            entries.append(dict(arguments=revised['argv'][3:],original_queue=row['queue'],original_job=row['original_job'],job=bind(sp),priority=priority))
        review_entries=[]
        for row in reviews:
            old=read(row['original_job']['path']);revised=row['revised_spec']
            immutable(ROOT/'queue-cancelled'/(old['id']+'.json'),dict(reason='Review receipt routing follows admitted CPU score successors; all numerical and source-snapshot assertions retained.',successor=revised['id'],admission=str(adapter.REG),cancelled_utc=now()))
            job(revised['id'],revised['argv'],gpu=False,fit=False,seconds=revised['seconds'],threads=revised['threads'],memory=revised['memory_gib'],disk=revised['disk_gib'],outputs=revised['expected_outputs'],dependencies=[*row['dependencies'],adapter.REG,PROOF,reviewer.QUAL],priority=row['priority'],env=revised['env'])
            sp=ROOT/'specs'/(revised['id']+'.job.json');assert read(sp)==revised
            review_entries.append(dict(original_queue=row['original_queue'],original_job=row['original_job'],job=bind(sp)))
        immutable(adapter.REG,dict(status='admitted',source=bind(adapter.__file__),admission_source=bind(__file__),
            qualification=bind(adapter.QUAL),jobs=entries,review_jobs=review_entries,review_qualification=bind(reviewer.QUAL),registered_utc=now(),
            reason='Reserve remaining GPU hours for exact source truth; complete fixed-heldout comparisons first, then fitted and enlarged reference panels.',
            numerical_scope='Only exact map-rank execution backend changes. Original score producer validation, source-neighbor truth, FP64 map arithmetic, ties, budgets, source-distance excess and six full-reference scalar witnesses remain unchanged.',
            time_scope='CPU durations are resource bounds, not completion forecasts; failed or deadline-limited panels remain explicit.',
            same_output_paths_and_downstream_dependencies=True,only_unstarted_nonfit_jobs_replaced=True,
            no_existing_outcomes_removed=True,all_campaign_caps_unchanged=True))
        immutable(PROOF,dict(status='passed',source=bind(__file__),registration=bind(adapter.REG),qualification=bind(adapter.QUAL),
            controller=controller,no_running_worker_preempted=True,all36_original_queue_and_spec_bindings_retained=True,
            all36_receipt_dependencies_translated=True,six_reviews_replaced_without_dropping_assertions=True,completed_utc=now()))
    finally:
        if stopped:
            assert process(pid)['start_ticks']==controller['start_ticks'];os.kill(pid,signal.SIGCONT)
    print('Thirty-six CPU score successors admitted; queue-only pause',time.monotonic()-tick,flush=True)


if __name__=='__main__':run()
