"""Retire closed H41 replay state while preserving both sampling RNGs."""
from .common import *
from . import closed_student_state_retirement as prior,chart_capacity_work_register as budgets
from .reference_identity_cache import clone
from .scheduler_v3 import admission_lock,alive
from .jobs import spec,enqueue
import numpy as np
import sys

REG=ROOT/'registrations/operations-closed-neighbor-state-v1.json'
FOLDER=ROOT/'retentions/closed-neighbor-state-v1'
OUTPUT=FOLDER/'complete.json'
ENROLLED=ROOT/'audits/closed-neighbor-state-enrollment-v1.json'
JOB='04-retire-closed-neighbor-state-v1'


def consumers():
    terminal=[]
    for p in sorted((ROOT/'queue').glob('*.json')):
        j=read(checked(read(p)['spec']))
        if j['id']==JOB:continue
        rp=ROOT/'jobs'/j['id']/'receipt.json';assert rp.exists(),'Unknown unfinished consumer '+j['id']
        assert read(rp)['status'] in ('complete','failed')
        state=rp.parent/'state.json'
        if state.exists():
            v=read(state);assert not alive(v.get('child',{})) and not alive(v.get('controller',{}))
        terminal.append(bind(rp))
    return dict(terminal_receipts=terminal,independent_unfinished=[],future_consumers='Proposedscaled-lossfit reusesretained H41pairbanks andH25labels/initialrule; no H41optimizer orreferencecache. H42hasclosed; queryevidence retained. Futureoptimizerreplay/reconstruction needsnewadmission.')


def register():
    assert not REG.exists();items=[];evidence=[];proof=consumers()
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'chart-neighbor-objective-v1';folder=out/'neighborhood';fp=folder/'fit-d3.json';f=read(fp);a=read(folder/'fit-attempt.json')
        original=a['optimizer_checkpoint'];p=checked(original);assert f['successful_updates']==16384
        items.append(dict(name=ds+'-neighbor-optimizer',kind='completed_student_optimizer_state',original=original,bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512,
            fit=bind(fp),weights=f['weights'],retained_path=str(FOLDER/(ds+'-query-rng.npz')),retained_pair_rng_path=str(FOLDER/(ds+'-pair-rng.npz'))))
        manifest=folder/'projection.json';original=read(manifest)['arrays'];p=checked(original)
        items.append(dict(name=ds+'-neighbor-references',kind='completed_student_reference_cache',original=original,bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512,
            manifest=bind(manifest),retained_path=str(FOLDER/(ds+'-queries.npz'))))
        evidence.extend([bind(fp),f['weights'],f['normalization'],f['targets'],f['pair_targets'],read(checked(f['pair_targets']))['arrays'],bind(folder/'d3-profile.json'),bind(folder/'movement.json'),bind(out/'contrasts.json'),bind(out/'performance.json'),bind(ROOT/'hierarchy'/ds/'chart-objective-scale-v1/diagnostic.json')])
    for name in ('hierarchy-chart-neighbor-objective-v1-completed-review-v1.json','hierarchy-chart-objective-scale-v1-completed-review-v1.json'):
        p=ROOT/'audits'/name;assert read(p)['status']=='passed';evidence.append(bind(p))
    for b in evidence:checked(b)
    old=read(ROOT/'registrations/operations-closed-student-state-v1.json');paths=list(dict.fromkeys([__file__,prior.__file__,budgets.__file__,*[b['path'] for b in old['sources']]]))
    with admission_lock(ROOT):
        f=budgets.forecast([dict(seconds=300,threads=2,disk=.006,gpu=False,action='retire')]);assert not budgets.failures(f),budgets.failures(f)
        immutable(REG,dict(status='registered',created_utc=now(),operation='ClosedH41 optimizer/referencecache retirement withboth RNGstates retained',campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],items=items,retained_evidence=evidence,consumer_proof=proof,forecast=f,
            authorization='Ownerauthorizedcleanup ofrepeatable researchassets notneeded forcurrentplanned work; originalH41andH42consumers allclosed. No inferenceweight,targetbank orscientificresult deletion.',
            retention='Preservefinalmodel/norm/allteacherlabels/twopairbanks/profiles/curves/cost. Beforegenericretirement, saveandverifyPAIRrng independently. Genericretirement preservesQUERYrng/modelAdamhashes andexactallnonreferencequerymembers. BothRNGbindings includedindurableintent/completeledger andbytesaccounting.',
            safety='No unknownunfinishedconsumer/openhandle; verifycheckpointstep=horizon=16384 andexactfinalweights. FsyncbothRNGs/retainedqueries andintentbeforeunlink. Stoponidentitymismatch; noautomatictransactionretry orspacecredit beforecompletion.',
            scope='Original optimizercontainers/immediatecontinuation unavailable afterretirement; modelweights remainexact. Futureoptimizerreplay/reference reconstruction requiresnewidentityandcost. Serializedbytes/historicaltiming notpromised reproducible.',
            stopping='One300sCPU2stage,4GiBRAM,.006GiBnewretention; noGPU.'))
        j=spec(JOB,MODULE+'.closed_neighbor_state_retirement',['run'],threads=2,memory=4,seconds=300,disk=.006,outputs=[OUTPUT],card='shared',experiment='UC-B2-closed-neighbor-state-v1',registration=REG,sources=paths,category='preparation')
        enqueue(j,[dict(path=str(ENROLLED),status='complete')]);immutable(ENROLLED,dict(status='complete',registration=bind(REG),created_utc=now()))
    immutable(ROOT/'accounting/closed-neighbor-state-preparation-v1.json',dict(card='shared',category='preparation',cpu_seconds=60.,gpu_stage_seconds=0.,created_utc=now(),scope='FourclosedH41artifacts andtwo-RNGretention extension, consumers/finalmodel/bank preservation review.'))
    print(json.dumps(dict(registration=bind(REG),gross_gib=sum(i['allocated_bytes'] for i in items)/GIB,forecast=f),indent=2))


def run():
    r=read(REG)
    for b in r['sources']:checked(b)
    consumers();FOLDER.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(2);pairs={}
    for item in r['items']:
        if item['kind']!='completed_student_optimizer_state':continue
        p=checked(item['original']);c=torch.load(p,map_location='cpu',weights_only=False);rng=c['pair_rng'].detach().cpu().numpy()
        dest=Path(item['retained_pair_rng_path']);np.savez_compressed(dest,pair_rng=rng)
        with np.load(dest) as a:assert a['pair_rng'].dtype==rng.dtype and np.array_equal(a['pair_rng'],rng)
        prior.sync(dest);pairs[str(p)]=bind(dest)
    extra_bytes=sum(Path(b['path']).stat().st_blocks*512 for b in pairs.values());assert extra_bytes<.001*GIB
    def record(path,value):
        if Path(path) in (FOLDER/'intent.json',OUTPUT):
            value=dict(value,verified_retained_evidence=[*value['verified_retained_evidence'],*pairs.values()],both_query_and_pair_rng_retained=True)
            key='items' if Path(path).name=='intent.json' else 'retired_artifacts'
            value[key]=[dict(i,retained_pair_rng=pairs[i['original']['path']]) if i['original']['path'] in pairs else i for i in value[key]]
            if Path(path)==OUTPUT:
                value['retained_allocated_bytes']+=extra_bytes;value['net_allocated_bytes_reclaimed']-=extra_bytes
        immutable(path,value)
    clone(prior.run,REG=REG,FOLDER=FOLDER,OUTPUT=OUTPUT,consumers=consumers,immutable=record)()


if __name__=='__main__':globals()[sys.argv[1]]()
