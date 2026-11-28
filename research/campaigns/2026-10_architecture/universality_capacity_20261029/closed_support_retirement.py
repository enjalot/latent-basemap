"""Draft: retire consumed H20 full caches only after all current consumers close."""
from .common import *
from . import closed_chart_retirement as parent,capacity_dimension,reference_identity_cache
from .reference_identity_cache import clone
from .completed_state_retirement import open_consumers
from .jobs import spec,enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import sys,shutil

REG=ROOT/'registrations/operations-closed-support-charts-v1.json'
FOLDER=ROOT/'retentions/closed-support-charts-v1'
OUTPUT=FOLDER/'complete.json'
ENROLLED=ROOT/'audits/closed-support-charts-enrolled-v1.json'
JOB='04-retire-closed-support-charts-v1'


def consumer_proof(own):
    terminal=[];independent=[]
    for p in (ROOT/'queue').glob('*.json'):
        j=read(checked(read(p)['spec']))
        if j['id']==own:continue
        rp=ROOT/'jobs'/j['id']/'receipt.json'
        if not rp.exists() and j['id'] in ('08-finer-support-01-retire-admit-v1','08-finer-support-02-science-admit-v1'):
            assert j['registration']==bind(ROOT/'registrations/operations-finer-support-followup-v1.json')
            assert j['argv'][2]==MODULE+'.finer_support_followup' and j['argv'][3] in ('retire','admit_science')
            independent.append(dict(spec=read(p)['spec'],reason='Source-bound resource admission only; no H20 full-coordinate payload reads. Scientific H24 stages do not yet exist.'));continue
        assert rp.exists(),f'Unfinished consumer requires review: {j["id"]}'
        terminal.append(bind(rp))
    assert read(ROOT/'audits/hierarchy-chart-capacity-work-admission-v1.json')['status']=='complete'
    return dict(terminal_receipts=terminal,independent_admission_jobs=independent,future_consumer_review='Prospective H24 uses H20 preparation, scientific profiles and frozen graph/fit routines, not H20 full projection payloads. All H22/H23 numerical consumers must have terminal receipts before retirement.')


def register():
    assert not REG.exists();items=[];proof=[]
    for ds in ('openalex','monet'):
        out=ROOT/'hierarchy'/ds/'local-support-v1'
        for dim in (2,3):
            p=out/f'projection-d{dim}.json';r=read(p);assert r['status']=='complete';original=r['arrays'];path=checked(original);assert path.stat().st_nlink==1 and not path.is_symlink()
            items.append(dict(name=f'{ds}-d{dim}',original=original,projection=bind(p),retained_path=str(FOLDER/f'{ds}-d{dim}-clean1m-and-queries.npz')));proof.append(bind(p))
        for p in out.glob('*.json'):
            if p.name.startswith(('1000000','4000000','density-','movement','performance','fit-d','graphs','prepare')):
                proof.append(bind(p));r=read(p)
                for key in ('per_query','coordinates','state','roles','graphs'):
                    b=r.get(key)
                    if isinstance(b,dict) and set(b)=={'path','sha256'}:proof.append(b)
        for p in (out/'fits').glob('d*/*/*'):
            if p.is_file():proof.append(bind(p))
        h22=read(ROOT/'registrations/hierarchy-full-window-population-v1.json')['inputs'][ds];b=h22['root_projection'];proof.extend([b,read(checked(b))['arrays']])
    proof=list({(b['path'],b['sha256']):b for b in proof}.values());targets={v['original']['path'] for v in items};assert not targets.intersection(b['path'] for b in proof)
    for b in proof:checked(b)
    assert not open_consumers(targets)
    paths=[str(__file__),parent.__file__,capacity_dimension.__file__,reference_identity_cache.__file__,str(RUNTIME/'common.py'),str(RUNTIME/'completed_state_retirement.py')];draft=dict(id=JOB,threads=2,gpu=False,seconds=600)
    with admission_lock(ROOT):
        consumers=consumer_proof(JOB);f=capacity_dimension.forecast([draft]);actual=campaign_disk_used(ROOT)/GIB;pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists()];peak=actual+sum(j['disk_gib'] for j in pending)+.110+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+620<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id='UC-B2-closed-support-charts-v1',created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),sources=[bind(p) for p in paths],items=items,retained_evidence=proof,consumer_proof=consumers,earlier_ledgers_citing_these_then_available_inputs=[bind(ROOT/f'retentions/closed-charts-{phase}-v1/complete.json') for phase in ('h14','h18')],
            authorization='Owner requested cleanup of repeatable research assets not directly needed. All campaign numerical consumers, especially H22/H23, must be terminal. Future H24 uses retained preparation and scientific profiles, not these payloads.',
            controls='Reuse exact qualified H14/H18 retention transaction bytecode in a private namespace. Original file/array identities, one-link check, exact first1M reference prefixes and every nonreference member verified before durable intent and unlink. No open descriptors/maps. Preserve all fitted native charts, initial coordinates, graphs, roles, query data and scientific profiles.',
            consequence='Not a lossless full4M archive. Exact1M references and every query/alignment/optimizer diagnostic member retained. Earlier H14/H18 ledgers verified these then-active H20 inputs; this later ledger explicitly changes their availability after all consumers close. Original bytes are not claimed preserved. Replay requires new identity/budget and matching full-array hashes. No replay authorized.',
            forecasts=dict(**f,actual_storage_gib=actual,new_retained_gib_bound=.110,prospective_storage_with_all_reservations_and_closeout_gib=peak),stopping='One600s CPU2 attempt. Any unfinished/unreviewed consumer, identity discrepancy, open file or prefix mismatch stops before unlink; no automatic partial transaction replay.'))
        j=spec(JOB,MODULE+'.closed_support_retirement',['run'],threads=2,memory=6,seconds=600,disk=.110,outputs=[OUTPUT],card='shared',experiment='UC-B2-closed-support-charts-v1',registration=REG,sources=paths,category='preparation');enqueue(j,[dict(path=str(ENROLLED),status='complete')]);immutable(ENROLLED,dict(status='complete',registration=bind(REG),created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


def run():
    r=read(REG)
    for b in r['sources']:checked(b)
    clone(parent.run,regpath=lambda phase:REG,folder=lambda phase:FOLDER,output=lambda phase:OUTPUT,consumer_proof=consumer_proof,jobid=lambda phase:JOB)('support')


if __name__=='__main__':globals()[sys.argv[1]]()
