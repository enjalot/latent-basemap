"""Replace unstarted CPU score jobs with the completely replayed box counter."""
from .common import *
from . import canonical_cpu_scores as previous, canonical_cpu_scores_v2 as adapter
from . import canonical_cpu_score_review_v2 as reviewer
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
from .density_dino4m_runtime_admission import process
from experiments.benchmark_20261019 import metrics
import signal
import time

PROOF=ROOT/'reports/canonical-cpu-scores-admission-v2.json'
BOX=ROOT/'reports/cpu-box-rank-qualification-v1.json'
FULL=ROOT/'reports/cpu-box-rank-full-qualification-v1.json'


def run():
    oldq=previous.validate();prior=read(previous.REG);b=read(BOX);f=read(FULL)
    assert b['status']==f['status']=='passed' and b['core']==f['core']==bind(adapter.rank_core.__file__)
    assert f['qualification']==bind(BOX) and f['queries']==4096 and f['references']==12000000
    assert f['all_rank_counts_ties_top15_positions_FP64_distances_and_six_budgets_exact']
    assert not adapter.REG.exists() and not adapter.QUAL.exists() and not PROOF.exists()
    routine,changes=adapter.build();review_routine,structural=reviewer.build()
    assert changes==oldq['four_adapter_statement_changes'] and structural['original_assertions']==structural['retained_assertions']==17
    activation=read(ROOT/'reports/queue-v20-activation-v1.json');pid=activation['new_queue_pid'];controller=process(pid)
    assert controller['argv'].strip()==PYTHON+' -m '+MODULE+'.queue_phase_v20 run'
    assert controller['start_ticks']==activation['new_controller']['start_ticks'];stopped=False;start=time.monotonic()
    try:
        os.kill(pid,signal.SIGSTOP);stopped=True
        for _ in range(100):
            if process(pid)['state']=='T':break
            time.sleep(.001)
        assert process(pid)['state']=='T'
        plans=[];retained=[]
        for entry in prior['jobs']:
            assert bind(entry['job']['path'])==entry['job'];old=read(entry['job']['path']);folder=ROOT/'jobs'/old['id']
            if (folder/'state.json').exists() or (folder/'receipt.json').exists():retained.append(entry);continue
            assert not any(Path(p).exists() for p in old['expected_outputs'])
            assert not (ROOT/'queue-cancelled'/(old['id']+'.json')).exists()
            queue_path=ROOT/'queue'/(old['id']+'.json');queue=read(queue_path)
            seconds={'ref-heldout':300,'ref-train-4m':600,'3x-train-4m':900}[entry['arguments'][-1]]
            revised=dict(old,id=old['id'].replace('-cpu-v2','-cpu-v3'),argv=[PYTHON,'-m',MODULE+'.canonical_cpu_scores_v2',*entry['arguments']],seconds=seconds)
            validate_job(revised,read(ROOT/'campaign.json'))
            plans.append(dict(prior_entry=entry,original_cpu_queue=bind(queue_path),original_cpu_spec=entry['job'],revised_spec=revised,priority=queue['priority']))
        assert plans and len(plans)+len(retained)==36
        replacements={str(ROOT/'jobs'/read(r['original_cpu_spec']['path'])['id']/'receipt.json'):str(ROOT/'jobs'/r['revised_spec']['id']/'receipt.json') for r in plans}
        review_plans=[]
        for old_entry in prior['review_jobs']:
            old=read(old_entry['job']['path']);folder=ROOT/'jobs'/old['id'];assert not (folder/'state.json').exists()
            qp=ROOT/'queue'/(old['id']+'.json');queue=read(qp)
            revised=dict(old,id=old['id'].replace('-cpu-v3','-cpu-v4'),argv=[PYTHON,'-m',MODULE+'.canonical_cpu_score_review_v2',*old['argv'][3:]])
            validate_job(revised,read(ROOT/'campaign.json'))
            review_plans.append(dict(original_job=old_entry['job'],original_queue=bind(qp),revised_spec=revised,
                dependencies=[replacements.get(x,x) for x in queue['dependencies']],priority=queue['priority']))
        review_ids={read(v['original_job']['path'])['id'] for v in review_plans}
        old_review_receipts={str(ROOT/'jobs'/v/'receipt.json') for v in review_ids}
        for qp in (ROOT/'queue').glob('*.json'):
            if (ROOT/'queue-cancelled'/qp.name).exists():continue
            item=read(qp);assert not old_review_receipts.intersection(item['dependencies'])
            if set(replacements).intersection(item['dependencies']):assert item['id'] in review_ids
        immutable(adapter.QUAL,dict(status='passed',source=bind(__file__),adapter=bind(adapter.__file__),core=bind(adapter.rank_core.__file__),
            original_numerical_producer=bind(adapter.original.__file__),original_gpu_core=oldq['original_gpu_core'],original_gpu_qualification=oldq['original_gpu_qualification'],scorer=bind(metrics.__file__),
            previous_adapter_qualification=bind(previous.QUAL),box_rank_qualification=bind(BOX),complete4096by12M_replay=bind(FULL),
            four_adapter_statement_changes=changes,all_original_scoring_validation_and_six_full_reference_witnesses_retained=True,
            plans=plans,retained_started_or_complete_jobs=retained,no_running_worker_replaced=True,completed_utc=now()))
        immutable(reviewer.QUAL,dict(status='passed',source=bind(reviewer.__file__),original=bind(reviewer.original.__file__),structural_proof=structural,
            mixed_qualified_CPU_backends_explicit=True,all_receipt_dependencies_routed_to_actual_jobs=True,completed_utc=now()))
        entries=list(retained)
        for plan in plans:
            old=read(plan['original_cpu_spec']['path']);revised=plan['revised_spec'];queue=read(plan['original_cpu_queue']['path'])
            immutable(ROOT/'queue-cancelled'/(old['id']+'.json'),dict(reason='Unstarted CPU map score uses fully replayed conservative-box rank counter; all numerical score definitions and scalar checks unchanged.',successor=revised['id'],admission=str(adapter.REG),cancelled_utc=now()))
            job(revised['id'],revised['argv'],gpu=False,fit=False,seconds=revised['seconds'],threads=revised['threads'],memory=revised['memory_gib'],disk=revised['disk_gib'],outputs=revised['expected_outputs'],dependencies=[*queue['dependencies'],adapter.REG,PROOF,FULL],priority=plan['priority'],env=revised['env'])
            sp=ROOT/'specs'/(revised['id']+'.job.json');assert read(sp)==revised
            entries.append(dict(plan['prior_entry'],job=bind(sp),prior_cpu_job=plan['original_cpu_spec'],prior_cpu_queue=plan['original_cpu_queue']))
        review_entries=[]
        for plan in review_plans:
            old=read(plan['original_job']['path']);revised=plan['revised_spec']
            immutable(ROOT/'queue-cancelled'/(old['id']+'.json'),dict(reason='Review follows actual qualified CPU backend receipts; all original numerical and source-snapshot assertions remain.',successor=revised['id'],admission=str(adapter.REG),cancelled_utc=now()))
            job(revised['id'],revised['argv'],seconds=revised['seconds'],threads=revised['threads'],memory=revised['memory_gib'],disk=revised['disk_gib'],outputs=revised['expected_outputs'],dependencies=[*plan['dependencies'],adapter.REG,PROOF,reviewer.QUAL],priority=plan['priority'],env=revised['env'])
            sp=ROOT/'specs'/(revised['id']+'.job.json');assert read(sp)==revised
            review_entries.append(dict(original_job=plan['original_job'],original_queue=plan['original_queue'],job=bind(sp)))
        immutable(adapter.REG,dict(status='admitted',source=bind(adapter.__file__),admission_source=bind(__file__),qualification=bind(adapter.QUAL),
            jobs=entries,review_jobs=review_entries,prior_admission=bind(previous.REG),review_qualification=bind(reviewer.QUAL),
            replacements=len(plans),retained_started_or_complete=len(retained),all_campaign_caps_and_deadlines_unchanged=True,registered_utc=now()))
        immutable(PROOF,dict(status='passed',source=bind(__file__),registration=bind(adapter.REG),qualification=bind(adapter.QUAL),controller=controller,
            numerical_workers_not_signalled=True,replacements=len(plans),retained_started_or_complete=len(retained),completed_utc=now()))
    finally:
        if stopped:
            assert process(pid)['start_ticks']==controller['start_ticks'];os.kill(pid,signal.SIGCONT)
    print('CPU box scores admitted',len(plans),'new;',len(retained),'retained; queue pause',time.monotonic()-start,flush=True)


if __name__=='__main__':run()
