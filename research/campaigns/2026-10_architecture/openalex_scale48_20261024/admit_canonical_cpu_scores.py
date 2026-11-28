"""Admit qualified CPU canonical scores without changing fitted maps or truth."""
from .common import *
from . import canonical_cpu_scores as adapter
from .density_dino4m_runtime_admission import process
from .stage_benchmarks import job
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
        old_receipts={str(ROOT/'jobs'/r['id']/'receipt.json') for r in rows}
        for p in (ROOT/'queue').glob('*.json'):
            if (ROOT/'queue-cancelled'/p.name).exists():continue
            assert not old_receipts.intersection(read(p)['dependencies'])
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
        immutable(adapter.REG,dict(status='admitted',source=bind(adapter.__file__),admission_source=bind(__file__),
            qualification=bind(adapter.QUAL),jobs=entries,registered_utc=now(),
            reason='Reserve remaining GPU hours for exact source truth; complete fixed-heldout comparisons first, then fitted and enlarged reference panels.',
            numerical_scope='Only exact map-rank execution backend changes. Original score producer validation, source-neighbor truth, FP64 map arithmetic, ties, budgets, source-distance excess and six full-reference scalar witnesses remain unchanged.',
            time_scope='CPU durations are resource bounds, not completion forecasts; failed or deadline-limited panels remain explicit.',
            same_output_paths_and_downstream_dependencies=True,only_unstarted_nonfit_jobs_replaced=True,
            no_existing_outcomes_removed=True,all_campaign_caps_unchanged=True))
        immutable(PROOF,dict(status='passed',source=bind(__file__),registration=bind(adapter.REG),qualification=bind(adapter.QUAL),
            controller=controller,no_running_worker_preempted=True,all36_original_queue_and_spec_bindings_retained=True,
            no_old_receipt_dependencies=True,completed_utc=now()))
    finally:
        if stopped:
            assert process(pid)['start_ticks']==controller['start_ticks'];os.kill(pid,signal.SIGCONT)
    print('Thirty-six CPU score successors admitted; queue-only pause',time.monotonic()-tick,flush=True)


if __name__=='__main__':run()
