"""Replace only never-started source-region GPU jobs with qualified CPU jobs."""
from .common import *
from . import region_purity_cpu as adapter
from .density_dino4m_runtime_admission import process
from .stage_benchmarks import job
import signal
import time

PROOF=ROOT/'reports/region-purity-cpu-admission-v1.json'


def run():
    q=adapter.validate();assert not adapter.REG.exists() and not PROOF.exists();rows=q['jobs'];assert len(rows)==15
    activation=read(ROOT/'reports/queue-v19-activation-v1.json');pid=activation['new_queue_pid'];controller=process(pid)
    assert controller['argv'].strip()==PYTHON+' -m '+MODULE+'.queue_phase_v19 run'
    stopped=False;tick=time.monotonic()
    try:
        os.kill(pid,signal.SIGSTOP);stopped=True
        for _ in range(100):
            if process(pid)['state']=='T':break
            time.sleep(.001)
        assert process(pid)['state']=='T'
        for row in rows:
            assert bind(row['queue']['path'])==row['queue'] and bind(row['original_job']['path'])==row['original_job']
            folder=ROOT/'jobs'/row['id'];assert not (folder/'state.json').exists() and not (folder/'receipt.json').exists()
            assert not (ROOT/'queue-cancelled'/(row['id']+'.json')).exists()
            assert not any(Path(p).exists() for p in row['revised_spec']['expected_outputs'])
        old_receipts={str(ROOT/'jobs'/r['id']/'receipt.json') for r in rows}
        for p in (ROOT/'queue').glob('*.json'):
            if (ROOT/'queue-cancelled'/p.name).exists():continue
            assert not old_receipts.intersection(read(p)['dependencies'])
        entries=[]
        for row in rows:
            original=read(row['original_job']['path']);queued=read(row['queue']['path']);revised=row['revised_spec']
            immutable(ROOT/'queue-cancelled'/(row['id']+'.json'),dict(reason='Unstarted source-region evaluation moved to qualified CPU execution; same frozen codebooks, source roles, budgets, full-reference component witnesses and output locations.',
                successor=revised['id'],admission=str(adapter.REG),cancelled_utc=now()))
            job(revised['id'],revised['argv'],gpu=False,fit=False,seconds=revised['seconds'],threads=revised['threads'],memory=revised['memory_gib'],disk=revised['disk_gib'],
                outputs=revised['expected_outputs'],dependencies=[*queued['dependencies'],adapter.REG,PROOF],priority=queued['priority'],env=revised['env'])
            sp=ROOT/'specs'/(revised['id']+'.job.json');assert read(sp)==revised
            entries.append(dict(dataset=row['dataset'],role=row['role'],original_queue=row['queue'],original_job=row['original_job'],job=bind(sp)))
        immutable(adapter.REG,dict(status='admitted',adapter=bind(adapter.__file__),source=bind(__file__),qualification=bind(adapter.QUAL),jobs=entries,
            reason='Preserve scarce GPU budget for canonical truth and scoring while completing the existing source-region metric on CPUs.',
            numerical_scope='Original source-universe function and FP64/component-distance metric, frozen codebooks, source-role populations, stable IDs, fractional ties and full-reference witnesses retained. CPU matrix arithmetic is independently qualified; execution backend is explicit in every completed source artifact.',
            same_output_paths_and_downstream_dependencies=True,only_unstarted_nonfit_jobs_replaced=True,no_existing_outcomes_removed=True,
            cpu_seconds_bound=7200,threads_per_job=4,memory_gib_per_job=12,all_campaign_caps_unchanged=True,registered_utc=now()))
        immutable(PROOF,dict(status='passed',source=bind(__file__),registration=bind(adapter.REG),qualification=bind(adapter.QUAL),controller=controller,
            no_running_worker_preempted=True,all15_original_queue_and_spec_bindings_retained=True,no_old_receipt_dependencies=True,completed_utc=now()))
    finally:
        if stopped:
            assert process(pid)['start_ticks']==controller['start_ticks'];os.kill(pid,signal.SIGCONT)
    print('Fifteen source-region CPU successors admitted; queue-only pause',time.monotonic()-tick,flush=True)


if __name__=='__main__':run()
