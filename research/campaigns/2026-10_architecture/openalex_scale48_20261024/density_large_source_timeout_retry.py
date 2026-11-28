"""Resource-only retry for the timed-out 4M MiniLM source-density scan."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate


def run():
    old='density-matrix-source-minilm-mix-train_4m';new=old+'-runtime7200-v2'
    rp=ROOT/'registrations/density-source-timeout-retries'/(new+'.json');proof=ROOT/'reports/density-source-timeout-retries'/(new+'.json')
    assert not rp.exists() and not proof.exists()
    receipt=ROOT/'jobs'/old/'receipt.json';failed=read(receipt);qp=ROOT/'queue'/(old+'.json');queue=read(qp);spec=read(queue['job']['path'])
    assert failed['status']=='failed' and failed['returncode']==124 and failed['wall_seconds']>=2400
    assert spec['seconds']==2400 and spec['threads']==8 and not spec['gpu'] and not spec['is_fit']
    assert spec['argv']==[PYTHON,'-m',MODULE+'.density_source','minilm-mix','train_4m','4000000']
    assert read(ROOT/'jobs'/old/'state.json')['status']=='failed'
    sourcefiles=['experiments/openalex_scale48_20261024/density_source.py','experiments/openalex_scale48_20261024/public_source.py',
        'experiments/metrics/density_v3.py','experiments/benchmark_20261019/truth_roles.py']
    before=read(failed['source_snapshot_before']['path']);after=read(failed['source_snapshot_after']['path'])
    for name in sourcefiles:assert before['files'][name]==after['files'][name]==sha(REPO/name)
    assert read(ROOT/'registrations/density-metric-contract-v1.json')['core']==bind(REPO/'experiments/metrics/density_v3.py')
    outputs=[Path(p) for p in spec['expected_outputs']];assert len(outputs)==1 and not outputs[0].exists()
    directory=outputs[0].parent;partial=sorted(directory.iterdir());assert [p.name for p in partial]==['progress.json']
    progress=read(partial[0]);assert progress['done']==progress['total']==4000000
    archive=ROOT/'failed-partials/density-sources'/old;assert not archive.exists();originals=[bind(p) for p in partial]
    immutable(rp,dict(status='admitted',failed_receipt=bind(receipt),original_spec=queue['job'],retry_id=new,runtime_seconds=7200,
        original_partial_files=originals,archive_directory=str(archive),bound_sources=[bind(REPO/p) for p in sourcefiles],
        explanation='The original2400-second bound expired after the source-selection loop. The rerank and full-source witnesses were not complete; progress is not a valid density result. Retry the identical numerical command, anchors, population, witnesses and resource limits with a7200-second wall bound. No scientific parameter, metric, source role, priority or output changes.',
        timeout_costs_retained=True,source=bind(__file__),registered_utc=now()))
    archive.parent.mkdir(parents=True,exist_ok=True);directory.rename(archive)
    for b in originals:assert bind(archive/Path(b['path']).name)['sha256']==b['sha256']
    immutable(ROOT/'queue-cancelled'/qp.name,dict(reason='Failed2400-second attempt retained; exact command retries under7200-second runtime.',successor=new,admission=bind(rp),failed_receipt=bind(receipt),cancelled_utc=now()))
    job(new,spec['argv'],seconds=7200,threads=spec['threads'],memory=spec['memory_gib'],disk=spec['disk_gib'],env=spec['env'],
        outputs=outputs,dependencies=[*queue['dependencies'],rp,proof],priority=queue['priority'])
    sp=ROOT/'specs'/(new+'.job.json');successor=read(sp)
    assert {k:v for k,v in successor.items() if k not in ['id','seconds']}=={k:v for k,v in spec.items() if k not in ['id','seconds']}
    validate(successor,read(ROOT/'campaign.json'))
    immutable(proof,dict(status='passed',admission=bind(rp),successor_spec=bind(sp),all_spec_fields_identical_except_id_and_seconds=True,
        original_bound_numerical_sources_unchanged_through_failed_job=True,old_directory_retained_with_identical_bytes=True,
        archived_files=[bind(p) for p in archive.iterdir()],source=bind(__file__),completed_utc=now()))
    print('Admitted unchanged density scan:',new,flush=True)


if __name__=='__main__':run()
