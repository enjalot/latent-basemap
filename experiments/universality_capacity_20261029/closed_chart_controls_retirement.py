"""Retire completed H37/H39 continuation states and H39 repeatable references."""
from .common import *
from . import closed_student_state_retirement as prior,chart_capacity_work_register as budgets
from .reference_identity_cache import clone
from .scheduler_v3 import admission_lock,alive
from .jobs import spec,enqueue
import sys

REG=ROOT/'registrations/operations-closed-chart-controls-v1.json'
FOLDER=ROOT/'retentions/closed-chart-controls-v1'
OUTPUT=FOLDER/'complete.json'
ENROLLED=ROOT/'audits/closed-chart-controls-enrollment-v1.json'
JOB='04-retire-closed-chart-controls-v1'


def consumers():
    terminal=[]
    for p in sorted((ROOT/'queue').glob('*.json')):
        j=read(checked(read(p)['spec']))
        if j['id']==JOB:continue
        rp=ROOT/'jobs'/j['id']/'receipt.json';assert rp.exists(),'Unknown unfinished consumer '+j['id']
        r=read(rp);assert r['status'] in ('complete','failed')
        state=rp.parent/'state.json'
        if state.exists():
            v=read(state);assert not alive(v.get('child',{})) and not alive(v.get('controller',{}))
        terminal.append(bind(rp))
    return dict(terminal_receipts=terminal,independent_unfinished=[],
        future_consumers='H41proposed directobjective startsfromH25initialrule andusesH25labels/finalbaselineweights; noH37/H39optimizer/reference input. H40populationstudy hasclosed andretainsallfull/prefix/queryhashes andperqueryprofiles. Futurecontinuation/reconstruction needsnewadmission.')


def collect():
    items=[];evidence=[]
    for ds in ('openalex','monet'):
        for sub in ('chart-resolution-depth-v1/resolution','chart-resolution-depth-v1/depth','chart-piecewise-v1/piecewise'):
            folder=ROOT/'hierarchy'/ds/sub;fp=folder/'fit-d3.json';fit=read(fp);attempt=read(folder/'fit-attempt.json')
            original=attempt['optimizer_checkpoint'];p=checked(original);name=ds+'-'+sub.replace('/','-')
            assert fit['status']=='complete' and fit['successful_updates']==16384
            items.append(dict(name=name+'-optimizer',kind='completed_student_optimizer_state',original=original,bytes=p.stat().st_size,
                allocated_bytes=p.stat().st_blocks*512,fit=bind(fp),weights=fit['weights'],retained_path=str(FOLDER/(name+'-rng.npz'))))
            evidence.extend([bind(fp),bind(folder/'fit-attempt.json'),fit['weights'],fit['normalization'],fit['targets'],bind(folder/'d3-profile.json'),bind(folder/'movement.json')])
        folder=ROOT/'hierarchy'/ds/'chart-piecewise-v1/piecewise';manifest=folder/'projection.json';original=read(manifest)['arrays'];p=checked(original)
        items.append(dict(name=ds+'-piecewise-references',kind='completed_student_reference_cache',original=original,bytes=p.stat().st_size,
            allocated_bytes=p.stat().st_blocks*512,manifest=bind(manifest),retained_path=str(FOLDER/(ds+'-piecewise-queries.npz'))))
        for sub in ('chart-resolution-depth-v1','chart-piecewise-v1','chart-population-v1'):
            out=ROOT/'hierarchy'/ds/sub;evidence.append(bind(out/'contrasts.json'))
        evidence.extend([bind(ROOT/'hierarchy'/ds/'chart-population-v1/projection.json'),bind(ROOT/'hierarchy'/ds/'chart-population-v1/queries.npz')])
    for name in ('hierarchy-chart-resolution-depth-v1-completed-review-v1.json','hierarchy-chart-piecewise-v1-completed-review-v1.json','hierarchy-chart-population-v1-completed-review-v1.json'):
        p=ROOT/'audits'/name;assert read(p)['status']=='passed';evidence.append(bind(p))
    for b in evidence:checked(b)
    return items,evidence


def register():
    assert not REG.exists();items,evidence=collect();proof=consumers()
    old=read(ROOT/'registrations/operations-closed-student-state-v1.json')
    paths=list(dict.fromkeys([__file__,prior.__file__,budgets.__file__,*[b['path'] for b in old['sources']]]))
    with admission_lock(ROOT):
        f=budgets.forecast([dict(seconds=300,threads=2,disk=.006,gpu=False,action='retire')]);assert not budgets.failures(f),budgets.failures(f)
        immutable(REG,dict(status='registered',created_utc=now(),operation='Completed H37/H39 continuation-state retirement andH39referencecache retirement',
            campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],items=items,retained_evidence=evidence,consumer_proof=proof,forecast=f,
            authorization='Owner requested removal ofrepeatable assets notdirectlyneeded bythiscampaign; autonomousreversible researchscope permits bounded cleanup after exactretention andconsumer proof.',
            scientific_scope='Six16384-updateoptimizercontainers andtwo1MreferenceNPZcontainers only. Everyfinal inferenceweight/normalization/teacherlabel/profile/curve/cost remains. SaveRNG/modeloptimizer tensorhashes; exactallnonreferenceNPZmembers beforeunlink. Immediateoptimizercontinuation isrelinquished; fullserializedbytes notpromised reproducible.',
            safety='Requirealloldqueuedstages terminal andno live child/controller/openfile. Loadfinalcheckpoint onCPU, verifyfinalweights exactly andstep/horizon16384. Fsyncdurableintent/retainedfiles beforeunlink. Unknownconsumer orfailedidentity stopsbeforedeletion. No optimisticspacecredit orautomatic transactionreplay.',
            future='H41onlyneedsH25finalweights/labels andstartsnewinitialization; H40closed. Regenerationoroptimizerreplay requiresseparatechargedregistration.',
            stopping='One300sCPU2stage,4GiBRAM,.006GiBretention/transient bound; noGPU. Reuse reviewed originalretention bytecode inprivate namespace withnewexplicitroster/consumerproof.'))
        j=spec(JOB,MODULE+'.closed_chart_controls_retirement',['run'],threads=2,memory=4,seconds=300,disk=.006,outputs=[OUTPUT],card='shared',experiment='UC-B2-closed-chart-controls-v1',registration=REG,sources=paths,category='preparation')
        enqueue(j,[dict(path=str(ENROLLED),status='complete')])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),created_utc=now()))
    immutable(ROOT/'accounting/closed-chart-controls-preparation-v1.json',dict(card='shared',category='preparation',cpu_seconds=60.,gpu_stage_seconds=0.,created_utc=now(),scope='Eightclosedartifacts, completeconsumerproof, finalmodel retention andnewboundedoperation review.'))
    print(json.dumps(dict(registration=bind(REG),gross_gib=sum(x['allocated_bytes'] for x in items)/GIB,forecast=f),indent=2))


def run():
    clone(prior.run,REG=REG,FOLDER=FOLDER,OUTPUT=OUTPUT,consumers=consumers)()


if __name__=='__main__':globals()[sys.argv[1]]()
