"""Retain short-bound failures and restore the original runtime for retries."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate


def run():
    admission=ROOT/'registrations/density-small-source-runtime-admission-v1.json'
    catalog=read(admission);records=[]
    assert catalog['producer']==bind(Path(__file__).with_name('density_source.py'))
    assert catalog['numerical_core']==bind(REPO/'experiments/metrics/density_v3.py')
    for entry in catalog['revisions']:
        old=entry['successor'];receipt=ROOT/'jobs'/old/'receipt.json'
        new=entry['original_id']+'-timeout-retry2400-v3'
        rp=ROOT/'registrations/density-source-timeout-retries'/(new+'.json')
        if not receipt.exists() or rp.exists():continue
        failed=read(receipt)
        if failed['status']!='failed':continue
        assert failed['returncode']==124 and failed['wall_seconds']>=600
        qp=ROOT/'queue'/(old+'.json');queue=read(qp);spec=read(queue['job']['path'])
        assert spec['seconds']==600 and not spec['gpu'] and not spec['is_fit']
        assert spec['argv'][2]==MODULE+'.density_source'
        assert not (ROOT/'jobs'/old/'state.json').exists() or read(ROOT/'jobs'/old/'state.json')['status']!='running'
        outputs=[Path(p) for p in spec['expected_outputs']];assert len(outputs)==1
        output=outputs[0];assert not output.exists()
        directory=output.parent;partial=sorted(directory.glob('*'))
        assert partial and all(p.name=='progress.json' and p.is_file() for p in partial)
        archived=ROOT/'failed-partials/density-sources'/old
        assert not archived.exists()
        originals=[bind(p) for p in partial]
        immutable(rp,dict(status='admitted',failed_receipt=bind(receipt),original_spec=queue['job'],
            original_runtime_admission=bind(admission),producer=catalog['producer'],
            numerical_core=catalog['numerical_core'],retry_id=new,runtime_seconds=2400,
            original_partial_files=originals,archive_directory=str(archived),
            explanation='The600-second engineering cap was insufficient. Restore the previously declared2400-second bound. No change to source population,anchors,numerical core,witnesses,threads,memory,priority or outputs. Failed receipt and partial progress are retained.',
            unrelated_source_changes=failed.get('source_files_changed_during_job',[]),
            source_change_review='Only explicitly bound producer and numerical-core hashes are accepted; unrelated reporting modules are not imported by this producer.',
            source=bind(Path(__file__)),registered_utc=now()))
        archived.parent.mkdir(parents=True,exist_ok=True);directory.rename(archived)
        for oldbinding in originals:assert bind(archived/Path(oldbinding['path']).name)['sha256']==oldbinding['sha256']
        proof=ROOT/'reports/density-source-timeout-retries'/(new+'.json')
        immutable(ROOT/'queue-cancelled'/qp.name,dict(reason='Failed hard600-second attempt retained; use original2400-second runtime on a fresh output directory.',
            successor=new,admission=bind(rp),failed_receipt=bind(receipt),cancelled_utc=now()))
        job(new,spec['argv'],seconds=2400,threads=spec['threads'],memory=spec['memory_gib'],disk=spec['disk_gib'],
            env=spec['env'],outputs=outputs,dependencies=[*queue['dependencies'],rp,proof],priority=queue['priority'])
        sp=ROOT/'specs'/(new+'.job.json');successor=read(sp)
        assert {k:v for k,v in successor.items() if k not in ['id','seconds']}=={k:v for k,v in spec.items() if k not in ['id','seconds']}
        validate(successor,read(ROOT/'campaign.json'))
        immutable(proof,dict(status='passed',admission=bind(rp),successor_spec=bind(sp),
            all_spec_fields_identical_except_id_and_seconds=True,old_directory_retained_with_identical_bytes=True,
            archived_files=[bind(p) for p in archived.glob('*')],source=bind(Path(__file__)),completed_utc=now()))
        records.append(new)
    print(json.dumps(dict(staged=records)))


if __name__=='__main__':run()
