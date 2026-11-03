"""Use a completed matching 4M dev workload to bound the remaining truth role."""
from .common import *
from . import truth_tail_runtime as previous
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .density_dino4m_runtime_admission import process
import math
import signal
import sys
import time


def paths(dataset):
    assert dataset in ['monet-dino-full','monet-dino-pca768']
    return (ROOT/'registrations'/f'{dataset}-truth-tail-completion-v1.json',
        ROOT/'reports'/f'{dataset}-truth-tail-completion-qualification-v1.json',
        ROOT/'reports'/f'{dataset}-truth-tail-completion-admission-v1.json')


def qualify(dataset):
    reg,qual,proof=paths(dataset);assert not reg.exists() and not qual.exists()
    earlier=read(previous.REG);row=next(r for r in earlier['revisions'] if r['record']['dataset']==dataset and r['record']['query_role']=='train_512k')
    witness=next(r for r in earlier['revisions'] if r['record']['dataset']==dataset and r['record']['query_role']=='dev_queries')
    execution=ROOT/'jobs'/witness['new']/'receipt.json';receipt=read(execution)
    assert receipt['status']=='complete' and receipt['returncode']==0
    review_path=ROOT/'reports/truth-reviews'/dataset/'dev_queries.json';review_result=read(review_path)
    assert review_result['status']=='passed' and not review_result['failures']
    old=row['new'];queue_path=ROOT/'queue'/(old+'.json');queue=read(queue_path);spec=read(queue['job']['path'])
    assert not (ROOT/'jobs'/old/'state.json').exists()
    seconds=max(600,math.ceil(receipt['wall_seconds']*1.35/60)*60)
    assert seconds<spec['seconds'];revised=dict(spec,id=old.replace('-runtime-v3','-runtime-v4'),seconds=seconds)
    validate(revised,read(ROOT/'campaign.json'))
    assert {k:v for k,v in revised.items() if k not in ['id','seconds']}=={k:v for k,v in spec.items() if k not in ['id','seconds']}
    immutable(qual,dict(status='passed',source=bind(__file__),previous_admission=bind(previous.REG),previous_qualification=bind(previous.QUAL),
        row=row,original_queue=bind(queue_path),original_spec=queue['job'],revised_spec=revised,
        completed_matching_dev_execution=bind(execution),completed_matching_dev_review=bind(review_path),
        observed_seconds=receipt['wall_seconds'],bound_seconds=seconds,bound_rule='ceil(1.35 * matching completed 4M dev wall seconds / 60) * 60; minimum600seconds',
        scientific_arguments_resources_outputs_and_numerical_sources_unchanged=True,engineering_bound_not_completion_guarantee=True,
        numerical_sources=read(previous.QUAL)['numerical_sources'],completed_utc=now()))
    print(dataset,'truth bound qualified',seconds,'seconds from',receipt['wall_seconds'],flush=True)


def stage(dataset):
    reg,qual,proof=paths(dataset);q=read(qual);assert q['status']=='passed' and q['source']==bind(__file__)
    for binding in q['numerical_sources']:assert bind(binding['path'])==binding
    assert not reg.exists() and not proof.exists();row=q['row'];old=row['new'];oldreview=row['new_review'];revised=q['revised_spec']
    activation=read(ROOT/'reports/queue-v20-activation-v1.json');pid=activation['new_queue_pid'];controller=process(pid)
    assert controller['argv'].strip()==PYTHON+' -m '+MODULE+'.queue_phase_v20 run' and controller['start_ticks']==activation['new_controller']['start_ticks']
    stopped=False
    try:
        os.kill(pid,signal.SIGSTOP);stopped=True
        for _ in range(100):
            if process(pid)['state']=='T':break
            time.sleep(.001)
        assert process(pid)['state']=='T'
        for identifier in [old,oldreview]:
            assert not (ROOT/'jobs'/identifier/'state.json').exists() and not (ROOT/'queue-cancelled'/(identifier+'.json')).exists()
        assert bind(q['original_queue']['path'])==q['original_queue'] and bind(q['original_spec']['path'])==q['original_spec']
        queue=read(q['original_queue']['path']);rq_path=ROOT/'queue'/(oldreview+'.json');rq=read(rq_path);rs=read(rq['job']['path'])
        assert not any(Path(p).exists() for p in revised['expected_outputs'])
        old_receipt=str(ROOT/'jobs'/old/'receipt.json');old_review_receipt=str(ROOT/'jobs'/oldreview/'receipt.json')
        for path in (ROOT/'queue').glob('*.json'):
            if (ROOT/'queue-cancelled'/path.name).exists():continue
            item=read(path);assert old_review_receipt not in item['dependencies']
            if old_receipt in item['dependencies']:assert item['id']==oldreview
        newreview=oldreview.replace('-runtime-v3','-runtime-v4')
        for before,after in [(old,revised['id']),(oldreview,newreview)]:
            immutable(ROOT/'queue-cancelled'/(before+'.json'),dict(reason='Matching completed4M dev execution supports a shorter hard bound; all scientific inputs, numerical arguments and independent review preserved.',successor=after,admission=str(reg),cancelled_utc=now()))
        job(revised['id'],revised['argv'],gpu=True,fit=False,seconds=revised['seconds'],threads=revised['threads'],memory=revised['memory_gib'],disk=revised['disk_gib'],outputs=revised['expected_outputs'],dependencies=[*queue['dependencies'],reg,proof],priority=queue['priority'],env=revised['env'])
        sp=ROOT/'specs'/(revised['id']+'.job.json');assert read(sp)==revised
        job(newreview,[PYTHON,'-m',MODULE+'.truth_tail_completion','review',dataset],seconds=rs['seconds'],threads=rs['threads'],memory=rs['memory_gib'],disk=rs['disk_gib'],outputs=rs['expected_outputs'],dependencies=[reg,proof,ROOT/'jobs'/revised['id']/'receipt.json',*revised['expected_outputs']],priority=rq['priority'],env=rs['env'])
        entry=dict(row['record'],job=bind(sp))
        immutable(reg,dict(status='admitted',failures=[],source=bind(__file__),qualification=bind(qual),jobs=[entry],
            original_queue=q['original_queue'],original_spec=q['original_spec'],original_review_queue=bind(rq_path),original_review_spec=rq['job'],
            review_successor=bind(ROOT/'specs'/(newreview+'.job.json')),all_campaign_caps_and_deadlines_unchanged=True,registered_utc=now()))
        immutable(proof,dict(status='passed',source=bind(__file__),registration=bind(reg),qualification=bind(qual),controller=controller,
            only_unstarted_truth_and_review_replaced=True,no_numerical_workers_signalled=True,completed_utc=now()))
    finally:
        if stopped:
            assert process(pid)['start_ticks']==controller['start_ticks'];os.kill(pid,signal.SIGCONT)
    print(dataset,'truth completion successor admitted',flush=True)


def review(dataset):
    reg,qual,proof=paths(dataset);a=read(reg);q=read(qual)
    assert a['source']==q['source']==bind(__file__) and a['qualification']==bind(qual)
    for binding in q['numerical_sources']:assert bind(binding['path'])==binding
    entry=a['jobs'][0];spec=Path(entry['job']['path']);s=read(spec);assert bind(spec)==entry['job']
    request=ROOT/'reports/truth-reviews'/dataset/'train_512k.runtime-v4.request.json'
    previous.request(reg,entry,spec,ROOT/'jobs'/s['id']/'receipt.json',Path(s['expected_outputs'][0]),request,request.with_name('train_512k.json'))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
