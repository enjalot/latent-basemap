"""Resource-only truth successors; keep numerical producers andreview unchanged."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .public_source import Source
import sys


ADMISSION=ROOT/'registrations/public-truth-memory-admission-v2.json'


def stage():
    old=ROOT/'registrations/public-truth-admission-v1.json';original=read(old)
    assert original['status']=='admitted' and not original['failures']
    entries=[];revisions=[];envelopes=[]
    for record in original['jobs']:
        op=Path(record['job']['path']);s=read(op);identifier=s['id']
        if s['memory_gib']!=44:continue
        assert not (ROOT/'jobs'/identifier/'state.json').exists()
        source=Source(record['dataset']);d=source.store.shape[1];size=source.store.dtype.itemsize
        # Native-dtype12M staging is the dominant allocation. Allow simultaneous
        # previous1M staging,three converted FP32tiles andsix fullint64 selectors.
        envelope=(13000000*d*size+3*262144*d*4+6*12000000*8)/2**30
        assert envelope<28
        envelopes.append(dict(dataset=record['dataset'],dimension=d,dtype=str(source.store.dtype),
            explicit_array_envelope_gib=envelope,new_cap_gib=32,headroom_gib=32-envelope))
        source.close();new=identifier+'-memory-v2';q=read(ROOT/'queue'/(identifier+'.json'))
        immutable(ROOT/'queue-cancelled'/(identifier+'.json'),dict(reason='Source-dtype hoststaging andboundedFP32tiles permit32GiB. Numericalarguments andtruth quality gates unchanged.',successor=new,cancelled_utc=now()))
        job(new,s['argv'],gpu=s['gpu'],fit=s['is_fit'],seconds=s['seconds'],threads=s['threads'],memory=32,disk=s['disk_gib'],
            outputs=s['expected_outputs'],dependencies=[*q['dependencies'],ADMISSION],priority=q['priority'],env=s['env'])
        npth=ROOT/'specs'/(new+'.job.json');ns=read(npth)
        assert {k:v for k,v in s.items() if k not in ['id','memory_gib']}=={k:v for k,v in ns.items() if k not in ['id','memory_gib']}
        entries.append(dict(record,job=bind(npth)))
        oldreview=identifier+'-review';rq=read(ROOT/'queue'/(oldreview+'.json'));rs=read(rq['job']['path'])
        assert not (ROOT/'jobs'/oldreview/'state.json').exists();newreview=oldreview+'-memory-v2'
        immutable(ROOT/'queue-cancelled'/(oldreview+'.json'),dict(reason='Bind unchanged independenttruth review to resource-only successor.',successor=newreview,cancelled_utc=now()))
        job(newreview,[PYTHON,'-m',MODULE+'.truth_memory_admission','review',record['dataset'],record['query_role'],new],
            seconds=rs['seconds'],threads=rs['threads'],memory=rs['memory_gib'],disk=rs['disk_gib'],outputs=rs['expected_outputs'],
            dependencies=[ADMISSION,ROOT/'jobs'/new/'receipt.json',*s['expected_outputs']],priority=rq['priority'])
        for jid in [new,newreview]:validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
        revisions.append(dict(original=record['job'],successor=bind(npth),review_successor=newreview))
    assert len(entries)==10
    immutable(ADMISSION,dict(status='admitted',failures=[],jobs=entries,predecessor=bind(old),revisions=revisions,
        array_envelopes=envelopes,numerical_producers_unchanged=True,reference_populations_and_roles_unchanged=True,
        caveat='Array accounting includes native staging,previous1Mstage,threeFP32reference tiles andsixfullint64selectors.32GiB retains at least4GiB forPython,framework state andsmallerbuffers. Existing actualRSS enforcement and20GiB hostfloor stayactive.',
        source_dtype_staging_core=bind(REPO/'experiments/benchmark_20261019/truth_roles.py'),
        exhaustive_truth_core=bind(REPO/'experiments/benchmark_20261019/truth_gpu.py'),
        independent_review_core=bind(REPO/'experiments/benchmark_20261019/review_public_truth_execution_v4.py'),
        source=bind(Path(__file__)),admitted_utc=now()))
    print('Ten full-panel truth successors admitted at32GiB withunchanged exactreview',flush=True)


def review(dataset,qrole,identifier):
    from experiments.benchmark_20261019.review_public_truth_execution_v4 import review as audit
    spec=ROOT/'specs'/(identifier+'.job.json');a=read(ADMISSION)
    record=next(x for x in a['jobs'] if x['job']==bind(spec))
    assert record['dataset']==dataset and record['query_role']==qrole
    rp=ROOT/'reports/truth-reviews'/dataset/(qrole+'.memory-v2.request.json')
    tp=ROOT/'truth'/dataset/qrole/dataset/'density_truth_receipt.json'
    immutable(rp,dict(jobs=[dict(admission=bind(ADMISSION),job_spec=bind(spec),
        job_receipt=bind(ROOT/'jobs'/identifier/'receipt.json'),truth_receipt=bind(tp))]))
    audit(ROOT,rp,rp.with_name(qrole+'.json'))


if __name__=='__main__':
    {'stage':stage,'review':review}[sys.argv[1]](*sys.argv[2:])
