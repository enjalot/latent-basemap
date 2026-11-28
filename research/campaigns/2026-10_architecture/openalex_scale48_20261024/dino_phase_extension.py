"""Extend the unchanged low-RSS,training-marker phase guard to full DINO."""
from .common import *
from .memory_phases import qualified_window
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from datetime import timedelta
import sys


REG=ROOT/'registrations/dino-neural-memory-extension-v1.json'
POLICY=ROOT/'registrations/dino-neural-memory-policy-v1.json'
IDENTIFIER='bench4m-monet-dino-full-N2'


def stage():
    previous=ROOT/'reports/neural-phase-memory-evidence-v1.json'
    evidence=next(x for x in read(previous)['records'] if x['dataset']=='monet-dino-full')
    for key in ['job','resources']:assert bind(evidence[key]['path'])==evidence[key]
    folder=Path(evidence['job']['path']).parent;receipt=read(evidence['job']['path'])
    assert receipt['status']=='complete'
    log=folder/'stdout.log';lines=log.read_text().splitlines()
    marker=next(x for x in lines if 'Starting training with balanced batches' in x)
    started=datetime.fromisoformat(receipt['started_utc'])
    clock=datetime.strptime(marker[:8],'%H:%M:%S').time()
    marker_time=datetime.combine(started.date(),clock,tzinfo=timezone.utc)
    if marker_time<started:marker_time+=timedelta(days=1)
    samples=[json.loads(x) for x in Path(evidence['resources']['path']).read_text().splitlines()]
    accepted=None
    for i,sample in enumerate(samples):
        if datetime.fromisoformat(sample['utc'])<marker_time:continue
        window=qualified_window(samples[:i+1])
        if window is not None:accepted=i;break
    assert accepted is not None
    late=max(s['rss_bytes'] for s in samples[accepted:])/1024**3
    assert late<8
    peak=max(samples,key=lambda s:s['rss_bytes'] if s['elapsed_seconds']>300 else 0)
    assert datetime.fromisoformat(peak['utc'])<marker_time
    proof=ROOT/'reports/dino-neural-post-marker-memory-v1.json'
    immutable(proof,dict(status='passed',original_evidence=bind(previous),historical_job=evidence['job'],
        resources=evidence['resources'],log=bind(log),training_marker=marker,training_marker_utc=marker_time.isoformat(),
        old_post300_peak_gib=peak['rss_bytes']/1024**3,old_peak_precedes_training_marker=True,
        first_existing_guard_acceptance=samples[accepted],maximum_rss_after_existing_guard_gib=late,
        all_later_training_and_projection_samples_checked=len(samples)-accepted,
        unchanged_guard_core=bind(Path(__file__).with_name('memory_phases.py')),
        source=bind(Path(__file__)),completed_utc=now()))
    immutable(REG,dict(status='registered',evidence=bind(proof),prior_policy=bind(ROOT/'registrations/neural-memory-phases-v1.json'),
        target_job=IDENTIFIER,phase_memory_gib=16,initial_memory_gib=56,
        guard='Unchanged memory_phases.transition:4Mdevice_fp16 training marker andfit binding;after300seconds,at least30samples spanning60seconds inlast120seconds,allRSS<=8GiB,freshlastsample<=10seconds.',
        reason='The prior17.98GiB post300second peak preceded fullDINO device-resident training. Replaying the actual existing marker-plus-window guard excludes it;all later training/inference samples stay below2.6GiB. Initial56GiBcap remains untilthe live4M guard independently passes.',
        cap_is_enforced=True,numerical_recipes_changed=False,source=bind(Path(__file__)),registered_utc=now()))
    ready=ROOT/'benchmarks/monet-dino-full/4m/specs/N2.ready.json'
    job('dino-neural-memory-policy-admit',[PYTHON,'-m',MODULE+'.dino_phase_extension','admit'],seconds=120,threads=1,memory=2,
        disk=.01,outputs=[POLICY],dependencies=[REG,ready],priority=19)
    validate(read(ROOT/'specs/dino-neural-memory-policy-admit.job.json'),read(ROOT/'campaign.json'))
    print('DINO guard replay passed;post-trigger maximumGiB',late,flush=True)


def admit():
    reg=read(REG);assert reg['status']=='registered'
    original=read(ROOT/'registrations/neural-memory-phases-v1.json')
    sp=ROOT/'specs'/(IDENTIFIER+'.job.json');spec=read(sp)
    ready=ROOT/'benchmarks/monet-dino-full/4m/specs/N2.ready.json'
    assert spec['gpu'] and spec['is_fit'] and spec['memory_gib']==56
    assert spec['argv'][-1]==str(ready)
    assert Path(spec['argv'][1])==REPO/'experiments/benchmark_20261019/parametric_fit.py'
    immutable(POLICY,dict(status='registered',core=original['core'],qualification=original['qualification'],
        numerical_runner=original['numerical_runner'],extension=bind(REG),
        jobs={IDENTIFIER:dict(spec=bind(sp),fit_spec=bind(ready),phase_memory_gib=16)},
        previous56GiBcap_retained_until_live_guard=True,source=bind(Path(__file__)),registered_utc=now()))


if __name__=='__main__':
    {'stage':stage,'admit':admit}[sys.argv[1]]()
