"""Replace only R58 view-scoring jobs with a qualified exact execution adapter."""
from .common import *
from . import fixed_map_reference_view_counting_v3 as fast
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import signal
import time

PROOF=ROOT/'reports/fixed-map-reference-view-counting-v3-admission.json'


def run():
    fast.validate();e=fast.original;assert not fast.REG.exists() and not PROOF.exists()
    revisions=[]
    for support in [2,4]:
        for n in [1000000,2000000]:
            c=e.case(support,n);old='r58-'+c['key']+'-score';qp=ROOT/'queue'/(old+'.json');q=read(qp);spec=read(q['job']['path'])
            assert spec['argv']==[PYTHON,'-m',MODULE+'.fixed_map_reference_view','score',str(support),str(n)]
            assert not spec['gpu'] and not spec['is_fit'] and spec['seconds']==1800 and spec['threads']==4
            assert not c['scores'].exists(), 'Retain a completed original score instead of replacing it'
            revisions.append(dict(support=support,count=n,original_id=old,successor=old+'-counting-v3',original_queue=bind(qp),original_spec=q['job'],outputs=spec['expected_outputs']))
    immutable(fast.REG,dict(status='admitted',original_master=bind(e.MASTER),adapter=bind(fast.__file__),qualification=bind(fast.QUAL),
        original_qualification=bind(e.QUAL),counting_changes=fast.CHANGES,revisions=revisions,
        explanation='The full-view scorer repeats a uniqueness hash over an already ordered reference-position array. A qualified equivalent ascending-order predicate retains the fallback unique count for all other arrays; exact threshold counts use smaller temporary arrays. All numerical arithmetic, coordinates, IDs, truth, budgets, policies, forecasts and original producer sources remain unchanged. Replace running and conditional view-score jobs only; retain interrupted receipts and any partial score arrays. Runtime,threads,memory,disk and priority remain unchanged.',
        original_known4m_runtime_probe=bind(ROOT/'reports/fixed-map-reference-view-counting-v2-runtime-probe.json'),
        v2_not_admitted='Lower-memory threshold counting alone was numerically valid but did not remove the dominant repeated uniqueness cost.',
        source=bind(__file__),registered_utc=now()))
    records=[]
    for revision in revisions:
        old,new=revision['original_id'],revision['successor'];c=e.case(revision['support'],revision['count'])
        qp=Path(revision['original_queue']['path']);q=read(qp);spec=read(q['job']['path']);state_path=ROOT/'jobs'/old/'state.json';receipt_path=ROOT/'jobs'/old/'receipt.json'
        state=read(state_path) if state_path.exists() else None
        immutable(ROOT/'queue-cancelled'/qp.name,dict(reason='Use separately qualified mathematically identical full-view counting adapter; preserve original numerical source and interrupted work.',
            successor=new,admission=bind(fast.REG),cancelled_utc=now()))
        interrupted=False
        if state and state['status']=='running':
            child=state['child'];pid=child['pid'];stat=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
            assert int(stat[19])==child['start_ticks'] and os.getpgid(pid)==child['pgrp']==pid
            command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0');assert (MODULE+'.fixed_map_reference_view').encode() in command and b'score' in command
            assert not c['scores'].exists();os.killpg(pid,signal.SIGTERM);interrupted=True
            deadline=time.monotonic()+30
            while not receipt_path.exists() and time.monotonic()<deadline:time.sleep(.25)
            assert receipt_path.exists() and read(receipt_path)['status']=='failed'
        else:assert state is None or state['status'] in ['failed','queued','pending']
        assert not c['scores'].exists()
        partials=[]
        for arm in e.core.METHODS:
            directory=c['folder']/arm
            if directory.exists():
                archive=ROOT/'failed-partials/fixed-map-reference-view'/old/arm;assert not archive.exists()
                original_files=[(p.relative_to(directory),bind(p)) for p in directory.rglob('*') if p.is_file()]
                archive.parent.mkdir(parents=True,exist_ok=True);directory.rename(archive)
                for name,b in original_files:assert sha(archive/name)==b['sha256']
                partials.append(dict(original=str(directory),archived=str(archive),files=[bind(archive/name) for name,b in original_files]))
        argv=spec['argv'].copy();argv[2]=MODULE+'.fixed_map_reference_view_counting_v3'
        job(new,argv,seconds=spec['seconds'],threads=spec['threads'],memory=spec['memory_gib'],disk=spec['disk_gib'],env=spec['env'],
            outputs=list(map(Path,spec['expected_outputs'])),dependencies=[*q['dependencies'],fast.REG,fast.QUAL,PROOF],priority=q['priority'])
        sp=ROOT/'specs'/(new+'.job.json');successor=read(sp);normalized=dict(successor,id=spec['id'],argv=spec['argv'])
        assert normalized==spec;validate_job(successor,read(ROOT/'campaign.json'))
        records.append(dict(original=old,successor=new,successor_spec=bind(sp),interrupted=interrupted,failed_receipt=bind(receipt_path) if receipt_path.exists() else None,
            partials=partials,all_job_limits_and_scientific_arguments_unchanged=True))
    immutable(PROOF,dict(status='passed',admission=bind(fast.REG),qualification=bind(fast.QUAL),records=records,
        original_frozen_sources_unchanged=True,original_density_outputs_preserved=True,source=bind(__file__),completed_utc=now()))
    print('Admitted exact R58 counting adapter for four view-score jobs.',flush=True)


if __name__=='__main__':run()
