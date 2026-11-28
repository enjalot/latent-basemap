"""Retire consumed H24 full caches after H27, retaining exact1M/query members."""
from .common import *
from . import closed_chart_retirement as parent,capacity_dimension,reference_identity_cache
from .reference_identity_cache import clone
from .completed_state_retirement import open_consumers
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import sys,shutil

REG=ROOT/'registrations/operations-closed-finer-support-v1.json'
FOLDER=ROOT/'retentions/closed-finer-support-v1'
OUTPUT=FOLDER/'complete.json'
ENROLLED=ROOT/'audits/closed-finer-support-enrolled-v1.json'
JOB='04-retire-closed-finer-support-v1'
OPS=ROOT/'registrations/operations-chart-supervision-followup-v1.json'


def consumer_proof(own):
    terminal=[];independent=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']));rp=ROOT/'jobs'/j['id']/'receipt.json'
        if rp.exists():terminal.append(bind(rp));continue
        if j['id']==own:continue
        if j['id'] in ('08-chart-supervision-01-retire-admit-v1','08-chart-supervision-02-science-admit-v1'):
            assert j['registration']==bind(OPS) and j['argv'][2]==MODULE+'.chart_supervision_followup' and j['argv'][3] in ('retire','admit_science')
            independent.append(dict(spec=read(p)['spec'],reason='Source-bound metadata/resource admission. H25usesH20retained1Mqueries, H21targets andH23student; no H24fullprojection reads.'));continue
        assert j['id'].startswith('61-window-mechanism-'),f'Unreviewed unfinished consumer {j["id"]}'
        assert j['registration']==bind(ROOT/'registrations/hierarchy-window-mechanism-v1.json') and j['argv'][2]==MODULE+'.window_mechanism' and j['argv'][3] in ('qualify','project','attempt','compare')
        independent.append(dict(spec=read(p)['spec'],reason='Reviewed H26runtime reads H24state/roles, H20retained1Mcoordinates, coarsefit, H14root andstoredH24per-queryprofiles. Itneverloads H24fullprojection payload. Fits/state/profiles are retained.'))
    return dict(terminal_receipts=terminal,independent_unfinished=independent,future_consumer_review='EveryH27fullpopulation/bridge/compare consumer mustbe terminal. H26andprospectiveH25 have explicitly reviewed retainedinputs and remainindependent ofthiscache retirement.')


def register():
    assert not REG.exists();items=[];proof=[]
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'finer-support-v1';projection=out/'projection.json';v=read(projection);assert v['status']=='complete';original=v['arrays'];p=checked(original);assert p.stat().st_nlink==1 and not p.is_symlink()
        items.append(dict(name=ds+'-d3',original=original,projection=bind(projection),retained_path=str(FOLDER/f'{ds}-d3-clean1m-and-queries.npz')))
        # Retain every other closed H24 artifact, including fits/graphs/roles/profiles.
        for p in out.rglob('*'):
            if p.is_file() and str(p)!=original['path']:proof.append(bind(p))
        for p in (ROOT/'hierarchy'/ds/'finer-full-population-v1').rglob('*'):
            if p.is_file():proof.append(bind(p))
        h27=read(ROOT/'registrations/hierarchy-finer-full-population-v1.json')['inputs'][ds]
        for key in ('root_projection','cohort_projection'):
            b=h27[key];proof.extend([b,read(checked(b))['arrays']])
    proof=list({(b['path'],b['sha256']):b for b in proof}.values());targets={x['original']['path'] for x in items};assert not targets.intersection(b['path'] for b in proof)
    for b in proof:checked(b)
    assert not open_consumers(targets)
    paths=[__file__,parent.__file__,capacity_dimension.__file__,reference_identity_cache.__file__,str(RUNTIME/'common.py'),str(RUNTIME/'completed_state_retirement.py')];draft=dict(id=JOB,threads=2,gpu=False,seconds=600)
    with admission_lock(ROOT):
        consumers=consumer_proof(JOB);f=capacity_dimension.forecast([draft]);actual=campaign_disk_used(ROOT)/GIB;pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists()];peak=actual+sum(j['disk_gib'] for j in pending)+.060+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+620<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id='UC-B2-closed-finer-support-v1',created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],items=items,retained_evidence=proof,consumer_proof=consumers,
            authorization='Owner requested cleanupofrepeatableresearchassets notdirectlyneeded. H24full4M cachesretired onlyaftereveryH27consumercloses; H26/H25specificcode/inputreview establishesindependence. No qualitygate selectsdeletion orfollow-up.',
            controls='Reuse qualified H14/H18/H20 retentiontransaction bytecode inprivate namespace. Fullfile/arrayhashes and one-linkcheck, exactfirst1Mreferenceprefix andallnonreference/query/alignmentmembers beforedurableintent/unlink. No openFD/maps. Preserve everyotherH24artifact andallH27outputs, oldroot/cohortpayloads. Sources/roles/fits/graphs/profiles remainavailable.',
            consequence='Not a lossless full4M archive. Exact1M/queryprefix retained. Anyfullreconstruction needsnewidentity/budget and allwholearrayhash checks; no replayauthorized. Changedavailability addedtofinalauditretirementledger.',
            forecasts=dict(**f,actual_storage_gib=actual,new_retained_gib_bound=.060,prospective_storage_with_all_reservations_and_closeout_gib=peak),stopping='One600s CPU2attempt. Unknownunfinishedconsumer, changedidentity, openFD orprefixmismatch stopsbeforeunlink. Noautomaticpartialtransactionreplay.'))
        j=spec(JOB,MODULE+'.closed_finer_support_retirement',['run'],threads=2,memory=6,seconds=600,disk=.060,outputs=[OUTPUT],card='shared',experiment='UC-B2-closed-finer-support-v1',registration=REG,sources=paths,category='preparation');enqueue(j,[dict(path=str(ENROLLED),status='complete')]);immutable(ENROLLED,dict(status='complete',registration=bind(REG),created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


def run():
    r=read(REG)
    for b in r['sources']:checked(b)
    clone(parent.run,regpath=lambda phase:REG,folder=lambda phase:FOLDER,output=lambda phase:OUTPUT,consumer_proof=consumer_proof,jobid=lambda phase:JOB)('finer-support')


if __name__=='__main__':globals()[sys.argv[1]]()
