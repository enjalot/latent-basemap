"""Shorter hard bounds for six unstarted exact public-truth executions."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .density_dino4m_runtime_admission import process
from experiments.benchmark_20261019.review_public_truth_execution_v4 import review as independent_review
import signal
import sys
import tempfile
import time

REG=ROOT/'registrations/public-truth-tail-runtime-v1.json'
QUAL=ROOT/'reports/public-truth-tail-runtime-qualification-v1.json'
PROOF=ROOT/'reports/public-truth-tail-runtime-admission-v1.json'
BOUNDS={'monet-clip':2100,'monet-dino-pca768':2100,'monet-dino-full':3000}
SOURCE_FILES=[REPO/'experiments/benchmark_20261019'/name for name in ['truth_roles.py','truth_gpu.py','truth.py','source_store.py','review_public_truth_execution_v4.py']]


def plans():
    original=read(ROOT/'registrations/public-truth-admission-v1.json');rows=[]
    for dataset,seconds in BOUNDS.items():
        for role in ['dev_queries','train_512k']:
            base=f'bench4m-{dataset}-truth-{role}';suffix='' if dataset=='monet-dino-full' else '-memory-v2'
            old=base+suffix;review=base+'-review'+suffix;new=old+'-runtime-v3';newreview=review+'-runtime-v3'
            qp=ROOT/'queue'/(old+'.json');rq=ROOT/'queue'/(review+'.json');queue=read(qp);review_queue=read(rq)
            spec=read(queue['job']['path']);review_spec=read(review_queue['job']['path'])
            assert bind(queue['job']['path'])==queue['job'] and bind(review_queue['job']['path'])==review_queue['job']
            assert spec['gpu'] and not spec['is_fit'] and spec['seconds']==5400 and spec['threads']==4
            assert spec['argv'][:3]==[PYTHON,'-m','experiments.benchmark_20261019.truth_roles']
            assert not review_spec['gpu'] and not review_spec['is_fit'] and review_queue['priority']==15
            revised=dict(spec,id=new,seconds=seconds);validate(revised,read(ROOT/'campaign.json'))
            entry=next(v for v in original['jobs'] if v['dataset']==dataset and v['query_role']==role)
            rows.append(dict(old=old,new=new,old_review=review,new_review=newreview,original_queue=bind(qp),original_review_queue=bind(rq),
                original_spec=queue['job'],original_review_spec=review_queue['job'],revised_spec=revised,record=entry))
    return rows


def request(admission,entry,spec,execution,truth,path,output):
    immutable(path,dict(jobs=[dict(admission=bind(admission),job_spec=bind(spec),job_receipt=bind(execution),truth_receipt=bind(truth))]))
    return independent_review(ROOT,path,output)


def qualify():
    assert not QUAL.exists() and not REG.exists();rows=plans();assert len(rows)==6
    for row in rows:
        before=read(row['original_spec']['path']);after=row['revised_spec']
        assert {k:v for k,v in before.items() if k not in ['id','seconds']}=={k:v for k,v in after.items() if k not in ['id','seconds']}
        assert after['seconds']<before['seconds']
    # Replay the unchanged independent review on an already completed public truth.
    identifier='bench4m-minilm-mix-truth-dev_queries-memory-v2';spec=ROOT/'specs'/(identifier+'.job.json')
    admission=ROOT/'registrations/public-truth-memory-admission-v2.json';a=read(admission);entry=next(v for v in a['jobs'] if v['job']==bind(spec))
    execution=ROOT/'jobs'/identifier/'receipt.json';truth=Path(read(spec)['expected_outputs'][0])
    with tempfile.TemporaryDirectory(prefix='truth-tail-review-',dir=ROOT/'data') as temp:
        folder=Path(temp);result=request(admission,entry,spec,execution,truth,folder/'request.json',folder/'review.json')
        assert result['status']=='passed' and not result['failures'] and len(result['jobs'][0]['panels'])==3
    evidence=[ROOT/'jobs'/name/'receipt.json' for name in ['bench4m-jina-fineweb-en-truth-dev_queries-memory-v2-priority-v3',
        'bench4m-jina-multilingual-truth-dev_queries-memory-v2','bench4m-minilm-mix-truth-dev_queries-memory-v2','bench4m-minilm-mix-truth-train_512k-memory-v2']]
    assert all(read(p)['status']=='complete' and read(p)['wall_seconds']<1000 for p in evidence)
    immutable(QUAL,dict(status='passed',source=bind(__file__),plans=rows,numerical_sources=[bind(p) for p in SOURCE_FILES],
        all_six_specs_identical_except_id_and_shorter_seconds=True,unchanged_independent_review_replayed_on_three_known_public_panels=True,
        observed_completed_truth_receipts=[bind(p) for p in evidence],observed_wall_seconds=[read(p)['wall_seconds'] for p in evidence],
        new_bounds_seconds=BOUNDS,engineering_reservations_not_completion_guarantees=True,no_queue_written=True,completed_utc=now()))
    print('Six truth runtime successors qualified; unchanged exact three-panel review passed.',flush=True)


def stage():
    q=read(QUAL);assert q['source']==bind(__file__) and q['status']=='passed';rows=plans();assert rows==q['plans']
    for b in q['numerical_sources']:assert bind(b['path'])==b
    assert not REG.exists() and not PROOF.exists();activation=read(ROOT/'reports/queue-v19-activation-v1.json');pid=activation['new_queue_pid'];controller=process(pid)
    assert controller['argv'].strip()==PYTHON+' -m '+MODULE+'.queue_phase_v19 run'
    stopped=False;tick=time.monotonic()
    try:
        os.kill(pid,signal.SIGSTOP);stopped=True
        for _ in range(100):
            if process(pid)['state']=='T':break
            time.sleep(.001)
        assert process(pid)['state']=='T'
        for row in rows:
            for identifier in [row['old'],row['old_review']]:
                folder=ROOT/'jobs'/identifier;assert not (folder/'state.json').exists() and not (folder/'receipt.json').exists()
                assert not (ROOT/'queue-cancelled'/(identifier+'.json')).exists()
            assert not any(Path(p).exists() for p in row['revised_spec']['expected_outputs'])
        old_receipts={str(ROOT/'jobs'/r['old']/'receipt.json'):r['old_review'] for r in rows}
        for path in (ROOT/'queue').glob('*.json'):
            if (ROOT/'queue-cancelled'/path.name).exists():continue
            queued=read(path)
            for dep in queued['dependencies']:
                if dep in old_receipts:assert queued['id']==old_receipts[dep]
        entries=[];revisions=[]
        for row in rows:
            before=read(row['original_spec']['path']);queue=read(row['original_queue']['path']);oldreview=read(row['original_review_spec']['path']);rq=read(row['original_review_queue']['path'])
            for old,new in [(row['old'],row['new']),(row['old_review'],row['new_review'])]:
                immutable(ROOT/'queue-cancelled'/(old+'.json'),dict(reason='Unstarted exact public truth receives a shorter hard wall bound; original numerical producer and independent reviewer preserved.',successor=new,admission=str(REG),cancelled_utc=now()))
            job(row['new'],before['argv'],gpu=True,fit=False,seconds=row['revised_spec']['seconds'],threads=before['threads'],memory=before['memory_gib'],disk=before['disk_gib'],
                outputs=before['expected_outputs'],dependencies=[*queue['dependencies'],REG,PROOF],priority=queue['priority'],env=before['env'])
            sp=ROOT/'specs'/(row['new']+'.job.json');assert read(sp)==row['revised_spec']
            job(row['new_review'],[PYTHON,'-m',MODULE+'.truth_tail_runtime','review',row['record']['dataset'],row['record']['query_role'],row['new']],
                seconds=oldreview['seconds'],threads=oldreview['threads'],memory=oldreview['memory_gib'],disk=oldreview['disk_gib'],outputs=oldreview['expected_outputs'],
                dependencies=[REG,PROOF,ROOT/'jobs'/row['new']/'receipt.json',*before['expected_outputs']],priority=rq['priority'],env=oldreview['env'])
            entries.append(dict(row['record'],job=bind(sp)));revisions.append(dict(row,successor=bind(sp),review_successor=bind(ROOT/'specs'/(row['new_review']+'.job.json'))))
        immutable(REG,dict(status='admitted',failures=[],jobs=entries,revisions=revisions,qualification=bind(QUAL),source=bind(__file__),
            reason='Observed completed three-panel public truth jobs require334–983seconds; untouched90minute reservations would leave usable40hour budget stranded. CLIP/PCA768 receive35minute hard bounds and full-widthDINO50minutes. These are bounded execution choices, not guaranteed runtimes. If a bound fails, retain the failed attempt and all cost; no partial result passes review.',
            scientific_inputs_numerical_producers_and_review_unchanged=True,all_caps_and_deadlines_unchanged=True,
            original_specs_queues_and_dependencies_retained=True,only_unstarted_jobs_replaced=True,registered_utc=now()))
        immutable(PROOF,dict(status='passed',admission=bind(REG),qualification=bind(QUAL),source=bind(__file__),controller=controller,
            six_truth_and_six_review_successors_staged=True,no_running_worker_preempted=True,original_receipt_dependencies_resolved=True,completed_utc=now()))
    finally:
        if stopped:
            assert process(pid)['start_ticks']==controller['start_ticks'];os.kill(pid,signal.SIGCONT)
    print('Six truth runtime successors admitted; queue-only suspension',time.monotonic()-tick,flush=True)


def review(dataset,role,identifier):
    q=read(QUAL);a=read(REG);assert q['source']==a['source']==bind(__file__) and a['qualification']==bind(QUAL)
    for b in q['numerical_sources']:assert bind(b['path'])==b
    spec=ROOT/'specs'/(identifier+'.job.json');entry=next(v for v in a['jobs'] if v['job']==bind(spec));assert (entry['dataset'],entry['query_role'])==(dataset,role)
    path=ROOT/'reports/truth-reviews'/dataset/(role+'.runtime-v3.request.json')
    request(REG,entry,spec,ROOT/'jobs'/identifier/'receipt.json',Path(read(spec)['expected_outputs'][0]),path,path.with_name(role+'.json'))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
