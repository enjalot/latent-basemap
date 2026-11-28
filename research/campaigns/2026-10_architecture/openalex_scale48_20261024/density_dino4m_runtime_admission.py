"""Extend one unstarted full-width4M density job using measured2M runtime."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import signal
import time

REG=ROOT/'registrations/density-dino4m-source-runtime7200-v1.json'
PROOF=ROOT/'reports/density-dino4m-source-runtime7200-v1.json'


def process(pid):
    p=Path('/proc')/str(pid);stat=(p/'stat').read_text();tail=stat[stat.rfind(')')+2:].split()
    return dict(pid=pid,start_ticks=int(tail[19]),state=tail[0],argv=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode())


def run():
    old='density-matrix-source-monet-dino-full-train_4m';new=old+'-runtime7200-v2'
    assert not REG.exists() and not PROOF.exists();queue_path=ROOT/'queue'/(old+'.json');queue=read(queue_path);spec=read(queue['job']['path'])
    assert spec['argv']==[PYTHON,'-m',MODULE+'.density_source','monet-dino-full','train_4m','4000000']
    assert spec['seconds']==2400 and spec['threads']==8 and spec['memory_gib']==16 and not spec['gpu'] and not spec['is_fit']
    two_path=ROOT/'jobs/density-matrix-source-monet-dino-full-train_2m/receipt.json';two=read(two_path);assert two['status']=='complete' and two['returncode']==0
    assert two['wall_seconds']*2>2400 and two['wall_seconds']<2400
    sources=[REPO/'experiments/openalex_scale48_20261024/density_source.py',REPO/'experiments/openalex_scale48_20261024/public_source.py',
        REPO/'experiments/metrics/density_v3.py',REPO/'experiments/benchmark_20261019/truth_roles.py']
    before=read(two['source_snapshot_before']['path']);after=read(two['source_snapshot_after']['path'])
    for p in sources:assert before['files'][str(p.relative_to(REPO))]==after['files'][str(p.relative_to(REPO))]==sha(p)
    assert read(ROOT/'registrations/density-metric-contract-v1.json')['core']==bind(sources[2])
    controllers=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:record=process(int(p.name))
        except (OSError,ValueError):continue
        if MODULE+'.queue_phase_v18 run' in record['argv']:controllers.append(record)
    assert len(controllers)==1;controller=controllers[0];stopped=False;start=time.monotonic()
    try:
        # Suspend only admission, not any scheduler or numerical child. This
        # closes the cancellation/start race for the unstarted original job.
        assert process(controller['pid'])['start_ticks']==controller['start_ticks'];os.kill(controller['pid'],signal.SIGSTOP);stopped=True
        for _ in range(100):
            if process(controller['pid'])['state']=='T':break
            time.sleep(.001)
        assert process(controller['pid'])['state']=='T'
        folder=ROOT/'jobs'/old
        assert not (folder/'state.json').exists() and not (folder/'receipt.json').exists()
        assert not (ROOT/'queue-cancelled'/queue_path.name).exists()
        assert not any(Path(p).exists() for p in spec['expected_outputs'])
        assert not any(MODULE+'.density_source monet-dino-full train_4m 4000000' in process(int(p.name))['argv']
            for p in Path('/proc').iterdir() if p.name.isdigit() and (p/'cmdline').exists() and int(p.name)!=os.getpid())
        immutable(REG,dict(status='registered',original_spec=queue['job'],original_queue=bind(queue_path),successor_id=new,
            runtime_before_seconds=2400,runtime_after_seconds=7200,evidence_2m_receipt=bind(two_path),observed_2m_wall_seconds=two['wall_seconds'],
            linear_count_forecast_4m_seconds=2*two['wall_seconds'],forecast_is_engineering_estimate_not_completion_guarantee=True,
            source=bind(__file__),bound_numerical_sources=[bind(p) for p in sources],density_contract=bind(ROOT/'registrations/density-metric-contract-v1.json'),
            explanation='The matched full-width2M scan completed in1976seconds, exceeding half the unstarted4M2400-second bound. Extend only the4M wall bound to7200seconds; preserve numerical command, metric, data roles, anchors, witnesses, priority and all other resources. Original artifacts are retained.',
            original_never_started=True,registered_utc=now()))
        immutable(ROOT/'queue-cancelled'/queue_path.name,dict(reason='Unstarted full-width4M source scan receives7200seconds using measured2M runtime evidence.',successor=new,admission=bind(REG),cancelled_utc=now()))
        job(new,spec['argv'],seconds=7200,threads=spec['threads'],memory=spec['memory_gib'],disk=spec['disk_gib'],env=spec['env'],
            outputs=spec['expected_outputs'],dependencies=[*queue['dependencies'],REG,PROOF],priority=queue['priority'])
        path=ROOT/'specs'/(new+'.job.json');replacement=read(path)
        assert {k:v for k,v in replacement.items() if k not in ['id','seconds']}=={k:v for k,v in spec.items() if k not in ['id','seconds']}
        validate(replacement,read(ROOT/'campaign.json'))
        immutable(PROOF,dict(status='passed',admission=bind(REG),successor_spec=bind(path),source=bind(__file__),original_never_started=True,
            all_spec_fields_identical_except_id_and_seconds=True,original_priority_and_dependencies_retained=True,
            numerical_sources_match_completed2m_before_and_after_snapshots=True,queue_controller=controller,
            only_queue_admission_temporarily_suspended=True,no_numerical_child_or_scheduler_interrupted=True,completed_utc=now()))
    finally:
        if stopped:
            assert process(controller['pid'])['start_ticks']==controller['start_ticks'];os.kill(controller['pid'],signal.SIGCONT)
    print('Unstarted DINO4M density runtime extended; admission suspension seconds',time.monotonic()-start,flush=True)


if __name__=='__main__':run()
