"""Retain an early interrupted4M DINO density attempt; retry identical math."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .density_dino4m_runtime_admission import process
import signal
import sys

OLD='density-matrix-source-monet-dino-full-train_4m'
NEW=OLD+'-runtime7200-v2'
REG=ROOT/'registrations/density-dino4m-source-runtime7200-retry-v1.json'
PROOF=ROOT/'reports/density-dino4m-source-runtime7200-retry-v1.json'


def begin():
    assert not REG.exists() and not PROOF.exists();qp=ROOT/'queue'/(OLD+'.json');queue=read(qp);spec=read(queue['job']['path']);folder=ROOT/'jobs'/OLD;state=read(folder/'state.json')
    assert state['status']=='running' and spec==state['spec'] and not (folder/'receipt.json').exists()
    assert spec['seconds']==2400 and spec['argv']==[PYTHON,'-m',MODULE+'.density_source','monet-dino-full','train_4m','4000000']
    assert not spec['gpu'] and not spec['is_fit'] and spec['threads']==8 and spec['memory_gib']==16
    two=ROOT/'jobs/density-matrix-source-monet-dino-full-train_2m/receipt.json';evidence=read(two)
    assert evidence['status']=='complete' and evidence['returncode']==0 and 2*evidence['wall_seconds']>spec['seconds']
    sources=[REPO/'experiments/openalex_scale48_20261024/density_source.py',REPO/'experiments/openalex_scale48_20261024/public_source.py',
        REPO/'experiments/metrics/density_v3.py',REPO/'experiments/benchmark_20261019/truth_roles.py']
    snapshots=[read(evidence[k]['path']) for k in ['source_snapshot_before','source_snapshot_after']]+[read(state['source_snapshot_before']['path'])]
    for p in sources:assert all(s['files'][str(p.relative_to(REPO))]==sha(p) for s in snapshots)
    assert read(ROOT/'registrations/density-metric-contract-v1.json')['core']==bind(sources[2])
    child=state['child'];live=process(child['pid']);assert live['start_ticks']==child['start_ticks'] and os.getpgid(child['pid'])==child['pgrp']==child['pid']
    assert 'timeout' in live['argv'] and MODULE+'.density_source monet-dino-full train_4m 4000000' in live['argv']
    assert not any(Path(p).exists() for p in spec['expected_outputs'])
    immutable(REG,dict(status='admitted_early_runtime_retry',original_spec=queue['job'],original_queue=bind(qp),original_state=state,successor_id=NEW,
        runtime_before_seconds=2400,runtime_after_seconds=7200,evidence_2m_receipt=bind(two),observed_2m_wall_seconds=evidence['wall_seconds'],
        linear_count_forecast_4m_seconds=2*evidence['wall_seconds'],forecast_is_engineering_estimate_not_completion_guarantee=True,
        bound_numerical_sources=[bind(p) for p in sources],source=bind(__file__),process_helper=bind(Path(__file__).with_name('density_dino4m_runtime_admission.py')),
        explanation='The4M scan started while an unstarted-only runtime admission was being prepared; that earlier guard rejected it and restored queue admission without mutations. Interrupt this early attempt rather than consume the full2400-second bound. The matched2M scan took1976seconds. Retry identical numerical inputs, anchors, metric, witnesses, command, resources and priority with7200seconds. Retain all interrupted work and partial artifacts.',
        recorded_controller_and_child_identity_verified=True,registered_utc=now()))
    immutable(ROOT/'queue-cancelled'/qp.name,dict(reason='Early attempt interrupted for evidence-based wall-time extension; all original costs and partials retained.',successor=NEW,admission=bind(REG),cancelled_utc=now()))
    assert process(child['pid'])['start_ticks']==child['start_ticks'];os.killpg(child['pgrp'],signal.SIGTERM)
    print('DINO4M density early attempt signalled; await retained scheduler receipt.',flush=True)


def finish():
    r=read(REG);assert r['source']==bind(__file__) and r['process_helper']==bind(Path(__file__).with_name('density_dino4m_runtime_admission.py'))
    for b in r['bound_numerical_sources']:assert bind(b['path'])==b
    rp=ROOT/'jobs'/OLD/'receipt.json';receipt=read(rp);assert receipt['status']=='failed' and receipt['returncode'] in [-15,143]
    after=read(receipt['source_snapshot_after']['path'])
    for b in r['bound_numerical_sources']:assert after['files'][str(Path(b['path']).relative_to(REPO))]==b['sha256']
    spec=read(r['original_spec']['path']);queue=read(r['original_queue']['path']);outputs=[Path(p) for p in spec['expected_outputs']]
    assert len(outputs)==1 and not outputs[0].exists();directory=outputs[0].parent;archive=ROOT/'failed-partials/density-sources'/OLD
    assert not archive.exists();originals=[]
    if directory.exists():
        originals=[dict(relative=str(p.relative_to(directory)),binding=bind(p)) for p in sorted(directory.rglob('*')) if p.is_file()]
        archive.parent.mkdir(parents=True,exist_ok=True);directory.rename(archive)
        for v in originals:assert sha(archive/v['relative'])==v['binding']['sha256']
    job(NEW,spec['argv'],seconds=7200,threads=spec['threads'],memory=spec['memory_gib'],disk=spec['disk_gib'],env=spec['env'],
        outputs=outputs,dependencies=[*queue['dependencies'],REG,PROOF],priority=queue['priority'])
    p=ROOT/'specs'/(NEW+'.job.json');replacement=read(p)
    assert {k:v for k,v in replacement.items() if k not in ['id','seconds']}=={k:v for k,v in spec.items() if k not in ['id','seconds']}
    validate(replacement,read(ROOT/'campaign.json'))
    immutable(PROOF,dict(status='passed',admission=bind(REG),interrupted_receipt=bind(rp),successor_spec=bind(p),source=bind(__file__),
        archived_partial_files=originals,archive_directory=str(archive) if archive.exists() else None,
        all_spec_fields_identical_except_id_and_seconds=True,original_priority_and_dependencies_retained=True,
        original_numeric_sources_unchanged_through_interruption=True,all_interrupted_work_and_partials_retained=True,completed_utc=now()))
    print('DINO4M exact density retry admitted; original wall/CPU',receipt['wall_seconds'],receipt['charged_cpu_seconds'],flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
