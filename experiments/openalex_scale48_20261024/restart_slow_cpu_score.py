"""Preserve and charge a slow unpublished CPU score; restart its exact task."""
from .common import *
from . import canonical_cpu_scores_v2 as scorer, canonical_slow_score_review as reviewer
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
from .density_dino4m_runtime_admission import process
import signal
import time

INTENT=ROOT/'registrations/canonical-slow-score-restart-intent-v1.json'
PROOF=ROOT/'reports/canonical-slow-score-restart-admission-v1.json'
OLD='bench4m-monet-dino-full-U2-n60-score-dev_queries-3x-train-4m-cpu-v2'
ARGS=['monet-dino-full','U2-n60','dev_queries','3x-train-4m']


def run():
    scorer.validate();full=ROOT/'reports/cpu-box-rank-full-qualification-v1.json';f=read(full)
    assert f['status']=='passed' and f['core']==bind(scorer.rank_core.__file__)
    reg=read(scorer.REG);entry=next(x for x in reg['jobs'] if x['arguments']==ARGS);old=read(entry['job']['path'])
    assert old['id']==OLD and not old['gpu'] and not old['is_fit']
    qp=ROOT/'queue'/(OLD+'.json');queue=read(qp);state=read(ROOT/'jobs'/OLD/'state.json')
    assert state['status']=='running' and state['elapsed_seconds']>=1800
    child=process(state['child']['pid']);assert child['start_ticks']==state['child']['start_ticks']
    assert os.getpgid(child['pid'])==child['pid'] and MODULE+'.canonical_cpu_scores ' in child['argv']
    output=Path(old['expected_outputs'][0]);assert not output.parent.exists()
    review_entry=next(x for x in reg['review_jobs'] if read(x['job']['path'])['argv'][3:]==['monet-dino-full','U2-n60'])
    old_review=read(review_entry['job']['path']);oldrq=ROOT/'queue'/(old_review['id']+'.json');rq=read(oldrq)
    assert not (ROOT/'jobs'/old_review['id']/'state.json').exists()
    new=dict(old,id=OLD+'-box-retry-v1',argv=[PYTHON,'-m',MODULE+'.canonical_cpu_scores_v2',*ARGS],seconds=900)
    validate_job(new,read(ROOT/'campaign.json'));routine,structural=reviewer.original.build();assert structural['retained_assertions']==17
    activation=read(ROOT/'reports/queue-v20-activation-v1.json');pid=activation['new_queue_pid'];controller=process(pid)
    assert controller['argv'].strip()==PYTHON+' -m '+MODULE+'.queue_phase_v20 run' and controller['start_ticks']==activation['new_controller']['start_ticks']
    immutable(INTENT,dict(status='registered',source=bind(__file__),old_job=entry['job'],old_queue=bind(qp),observed_running_state=state,
        target_child=child,new_spec=new,qualified_rank_producer=bind(scorer.__file__),full_rank_qualification=bind(full),
        reason='The sole remaining old dense-scan score exceeds30minutes. A complete4096-query12M replay passes on the faster exact counter in53.7seconds. Restart this unpublished deterministic score,retain its controller receipt and all charged work; no fit or source truth changes.',registered_utc=now()))
    stopped=False;child_stopped=False
    try:
        os.kill(pid,signal.SIGSTOP);stopped=True
        for _ in range(100):
            if process(pid)['state']=='T':break
            time.sleep(.001)
        assert process(pid)['state']=='T'
        assert process(child['pid'])['start_ticks']==child['start_ticks']
        os.killpg(child['pid'],signal.SIGSTOP);child_stopped=True
        assert not output.parent.exists() and not (ROOT/'jobs'/OLD/'receipt.json').exists()
        assert not (ROOT/'jobs'/old_review['id']/'state.json').exists()
        old_receipt=str(ROOT/'jobs'/OLD/'receipt.json');old_review_receipt=str(ROOT/'jobs'/old_review['id']/'receipt.json')
        for p in (ROOT/'queue').glob('*.json'):
            if (ROOT/'queue-cancelled'/p.name).exists():continue
            item=read(p);assert old_review_receipt not in item['dependencies']
            if old_receipt in item['dependencies']:assert item['id']==old_review['id']
        os.killpg(child['pid'],signal.SIGTERM);os.killpg(child['pid'],signal.SIGCONT);child_stopped=False
        receipt=ROOT/'jobs'/OLD/'receipt.json'
        for _ in range(100):
            if receipt.exists():break
            time.sleep(.1)
        interrupted=read(receipt);assert interrupted['status']=='failed' and interrupted['returncode']!=0
        assert not output.parent.exists()
        immutable(ROOT/'queue-cancelled'/(OLD+'.json'),dict(reason='Explicit unpublished score restart on qualified exact box counter; interruption and all CPU cost retained.',successor=new['id'],admission=str(reviewer.REG),failed_execution=bind(receipt),cancelled_utc=now()))
        job(new['id'],new['argv'],seconds=new['seconds'],threads=new['threads'],memory=new['memory_gib'],disk=new['disk_gib'],outputs=new['expected_outputs'],dependencies=[*queue['dependencies'],reviewer.REG,PROOF,full],priority=28,env=new['env'])
        sp=ROOT/'specs'/(new['id']+'.job.json');assert read(sp)==new
        review_id=old_review['id']+'-box-retry-v1'
        immutable(ROOT/'queue-cancelled'/(old_review['id']+'.json'),dict(reason='Review the actual replacement score receipt with all17 original assertions.',successor=review_id,admission=str(reviewer.REG),cancelled_utc=now()))
        dependencies=[str(ROOT/'jobs'/new['id']/'receipt.json') if p==old_receipt else p for p in rq['dependencies']]
        job(review_id,[PYTHON,'-m',MODULE+'.canonical_slow_score_review'],seconds=old_review['seconds'],threads=old_review['threads'],memory=old_review['memory_gib'],disk=old_review['disk_gib'],outputs=old_review['expected_outputs'],dependencies=[*dependencies,reviewer.REG,PROOF],priority=rq['priority'],env=old_review['env'])
        immutable(reviewer.REG,dict(status='admitted',source=bind(__file__),intent=bind(INTENT),arguments=ARGS,prior_registration=bind(scorer.REG),
            old_job=entry['job'],interrupted_execution=bind(receipt),replacement_job=bind(sp),qualified_rank_producer=bind(scorer.__file__),
            full_rank_qualification=bind(full),review_adapter=bind(reviewer.__file__),review_structural_proof=structural,
            original_review_job=review_entry['job'],replacement_review_job=bind(ROOT/'specs'/(review_id+'.job.json')),
            coordinates_truth_budgets_scalar_checks_and_caps_unchanged=True,registered_utc=now()))
        immutable(PROOF,dict(status='passed',source=bind(__file__),registration=bind(reviewer.REG),interrupted_execution=bind(receipt),
            interrupted_wall_seconds=interrupted['wall_seconds'],charged_cpu_seconds=interrupted['charged_cpu_seconds'],
            signalled_numerical_group_only=child,queue_controller=controller,no_GPU_or_fit_signalled=True,no_partial_published_artifacts=True,completed_utc=now()))
    finally:
        if child_stopped:
            try:os.killpg(child['pid'],signal.SIGCONT)
            except ProcessLookupError:pass
        if stopped:
            assert process(pid)['start_ticks']==controller['start_ticks'];os.kill(pid,signal.SIGCONT)
    print('One unpublished CPU score restarted;',interrupted['wall_seconds'],'wall seconds retained and charged',flush=True)


if __name__=='__main__':run()
