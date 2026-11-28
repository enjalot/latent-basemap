"""New full-MONET execution after a bounded contiguous-stream cost diagnosis."""
from .common import *
from . import capacity_full_corpus as scientific, capacity_full_timing as timing, capacity_dimension
from .jobs import spec,enqueue
from contextlib import contextmanager
import sys

REG=ROOT/'registrations/capacity-full-monet-stream-execution-v2.json'
ENROLLED=ROOT/'audits/capacity-full-monet-stream-execution-enrollment-v2.json'
EXPERIMENT='UC-B2-U6-full-MONET-stream-execution-v2'
ORIGINAL_FOLDER=scientific.folder


def folder(ds):
    assert ds=='monet'
    return ROOT/'capacity-full-corpus/monet/stream-execution-v2'


@contextmanager
def execution():
    old_reg,old_folder=scientific.REG,scientific.folder
    scientific.REG,scientific.folder=REG,folder
    try:yield
    finally:scientific.REG,scientific.folder=old_reg,old_folder


def run(action,*args):
    with execution():getattr(scientific,action)(*args)


def register():
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    import shutil
    parent=scientific.registry();evidence=read(timing.OUT)
    assert evidence['status']=='complete' and evidence['projection_cost_disposition']=='admitted_under_new_cost_hypothesis'
    assert evidence['predicted_projection_seconds']<=scientific.PROJECT_SECONDS['monet']==21600
    closed=ORIGINAL_FOLDER('monet')/'unstarted-cost-closure-v1.json'
    assert read(closed)['all_seven_jobs_unstarted_and_transitively_unreachable']
    assert not (SECONDARY/'density'/scientific.name('monet')/'complete.json').exists()
    out=folder('monet');paths=list(dict.fromkeys([str(__file__),str(timing.__file__),*[b['path'] for b in parent['sources']]]))
    jobs=[]
    def need(path,status='complete'):return dict(path=str(path),status=status)
    def draft(action,args=(),seconds=180,threads=2,memory=4,disk=.002,outputs=(),deps=()):
        jid='41-capacity-full-stream-'+action+'-monet'+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid,action=action,args=list(args),seconds=seconds,threads=threads,memory=memory,disk=disk,gpu=False,
            outputs=list(map(str,outputs)),dependencies=list(deps)))
    draft('project',seconds=21600,threads=8,memory=32,disk=1.1,
        outputs=[SECONDARY/'density'/scientific.name('monet')/'complete.json'],deps=[need(out/'projection-cost.json','admitted')])
    draft('verify',seconds=300,outputs=[out/'verified.json'],deps=[need(SECONDARY/'density'/scientific.name('monet')/'complete.json')])
    for policy,n in scientific.COUNTS['monet'].items():
        draft('score',[policy],seconds=11000,threads=4,memory=32,disk=.01,outputs=[scientific.profile_paths('monet',policy,n)[3]],
            deps=[need(out/'verified.json'),need(out/(policy+'-cost.json'),'admitted')])
        draft('factorial',[policy],outputs=[out/(policy+'-factorial.json')],deps=[need(scientific.profile_paths('monet',policy,n)[3])])
    draft('density_response',outputs=[out/'clean-density-response.json'],deps=[need(out/'clean-factorial.json')])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for qp in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(qp)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        storage=actual+sum(j['disk_gib'] for j in pending)+sum(j['disk'] for j in jobs)+.2
        assert storage<6
        for volume in ('/data','/data2'):assert shutil.disk_usage(volume).free/GIB>=60
        assert shutil.disk_usage('/data').free/GIB-(storage-actual)>=60 and shutil.disk_usage('/').free/GIB>=20
        # Conservative serial path including both full scores and all stages.
        serial=sum(j['seconds']+20 for j in jobs)
        assert datetime.now(timezone.utc).timestamp()+serial<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),
            scientific_registration=bind(scientific.REG),cost_registration=bind(timing.REG),cost_evidence=bind(timing.OUT),original_unstarted_closure=bind(closed),
            inherited=parent['inherited'],sources=[bind(p) for p in paths],reference_counts=scientific.COUNTS,
            changed_hypothesis='Contiguous serving-stream cost is bounded by the prospective worst-segment calibration with old full sourceIO floor; sparse4M total extrapolation was overconservative in this measured environment.',
            unchanged_science='Same frozen width2048/native3D/A4M model,canonicalCPU-FP32 coordinates,CPU-FP64 source truth,1024exposed densityfamilies,current/fixed1Mtargets,fullclean69,722,800andserving92,722,800references,andretainedfour-cellwidth/dimensionfactorial. No newfit,roles,targets,gatesorconfirmation.',
            execution='Reuse identical numerical projection/verification/scoring/factorial functions. Process-local registration and report-folder attribution change. Original cost gate/retired jobs/receipts preserved. Newprojection and scientific profile paths were unpopulated and remain canonical.',
            verification='Exact full source-stream hash versus oldsmall3D,exactallquery andclean4Mcoordinates versus completedwide3Dpartialprojection,finitefullcoordinates,sameclean-to-servingmapping.',
            stopping='One21600sprojection andone11000s score perpopulation,originalbounds unchanged. No automatic retry or escalation. Source/coordinate mismatch invalidates dependent cells. Cost/time interruption remains unresolved,not scientific rejection.',
            forecast=dict(**bounds,actual_storage_gib=actual,all_new_stage_disk_reservations_gib=sum(j['disk'] for j in jobs),
                all_other_full_disk_reservations_gib=sum(j['disk_gib'] for j in pending),prospective_storage_with_full_reservations_and_closeout_gib=storage,
                historical_peak_forecast_gib=5.988732452392579,all_stages_serial_seconds=serial),stages=jobs))
        immutable(out/'projection-cost.json',dict(status='admitted',registration=bind(REG),cost_evidence=bind(timing.OUT),
            predicted_seconds=evidence['predicted_projection_seconds'],bound_seconds=21600,original_gate=bind(ORIGINAL_FOLDER('monet')/'projection-cost.json'),created_utc=now()))
        for policy in ('clean','serving'):
            old=ORIGINAL_FOLDER('monet')/(policy+'-cost.json');gate=read(old);assert gate['status']=='admitted'
            immutable(out/(policy+'-cost.json'),dict(gate,registration=bind(REG),original_gate=bind(old)))
        for d in jobs:
            j=spec(d['id'],MODULE+'.capacity_full_stream_execution_v2',['run',d['action'],'monet',*d['args']],threads=d['threads'],memory=d['memory'],seconds=d['seconds'],disk=d['disk'],
                outputs=d['outputs'],card='U6',experiment=EXPERIMENT,registration=REG,sources=paths)
            j['research_phase']='larger_followup';enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecast'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
