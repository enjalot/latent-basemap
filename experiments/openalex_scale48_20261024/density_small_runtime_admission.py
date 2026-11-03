"""Tighten only unstarted <=1M density-source runtime caps for short-job backfill."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate


REG=ROOT/'registrations/density-small-source-runtime-admission-v1.json'


def run():
    assert not REG.exists()
    evidence=[]
    for identifier in ['density-source-oa-heldout1m','density-matrix-source-jina-fineweb-en-ref_heldout',
                       'density-matrix-source-jina-multilingual-ref_heldout','density-matrix-source-jina-fineweb-en-train_512k']:
        p=ROOT/'jobs'/identifier/'receipt.json';r=read(p);spec=read(p.parent/'spec.json')
        assert r['status']=='complete' and r['returncode']==0 and not spec['gpu']
        assert MODULE+'.density_source' in spec['argv'] and int(spec['argv'][-1])<=1000000
        assert spec['threads']==8 and r['wall_seconds']<150
        evidence.append(dict(job=bind(p),spec=bind(p.parent/'spec.json'),wall_seconds=r['wall_seconds'],
            cpu_seconds=r['cpu_seconds'],peak_sampled_rss_bytes=r['peak_sampled_rss_bytes']))
    selected=[]
    for p in sorted((ROOT/'queue').glob('*.json')):
        if (ROOT/'queue-cancelled'/p.name).exists():continue
        q=read(p);s=read(q['job']['path'])
        if MODULE+'.density_source' not in s['argv'] or int(s['argv'][-1])>1000000:continue
        if (ROOT/'jobs'/s['id']/'state.json').exists() or (ROOT/'jobs'/s['id']/'receipt.json').exists():continue
        assert s['seconds']==2400 and not s['gpu'] and not s['is_fit']
        assert s['threads']==8 and s['memory_gib']==16
        assert not any(Path(o).exists() for o in s['expected_outputs'])
        selected.append((p,q,s))
    assert len(selected)==12
    revisions=[]
    for p,q,s in selected:
        assert not (ROOT/'jobs'/s['id']/'state.json').exists() and not (ROOT/'jobs'/s['id']/'receipt.json').exists()
        identifier=s['id']+'-runtime600-v2'
        immutable(ROOT/'queue-cancelled'/p.name,dict(reason='Unstarted <=1M source-density job receives a hard600-second bound, enabling existing short CPU backfill. No numerical,thread,memory oroutput change.',successor=identifier))
        job(identifier,s['argv'],seconds=600,threads=s['threads'],memory=s['memory_gib'],disk=s['disk_gib'],
            outputs=s['expected_outputs'],dependencies=[*q['dependencies'],REG],priority=q['priority'],env=s['env'])
        newp=ROOT/'specs'/(identifier+'.job.json');new=read(newp)
        assert {k:v for k,v in s.items() if k not in ['id','seconds']}=={k:v for k,v in new.items() if k not in ['id','seconds']}
        validate(new,read(ROOT/'campaign.json'))
        revisions.append(dict(original_id=s['id'],original_spec=q['job'],successor=identifier,
            successor_spec=bind(newp),runtime_before=2400,runtime_after=600,rows=int(s['argv'][-1])))
    immutable(REG,dict(status='registered',revisions=revisions,evidence=evidence,
        producer=bind(Path(__file__).with_name('density_source.py')),
        numerical_core=bind(REPO/'experiments/metrics/density_v3.py'),
        density_contract=bind(ROOT/'registrations/density-metric-contract-v1.json'),
        qualification=dict(original_argv_env_resources_outputs_identical_except_id_and_runtime=True,
            only_unstarted_512k_or1m_source_jobs=True,all_specs_validate=True),
        interpretation='This is an engineering runtime bound,not a proof of future completion time. Completed comparable1M jobs use91.8–129.1seconds; the new bound retains timeout enforcement and failed attempts. Full-width DINO and filesystem variation remain unmeasured in that timing sample. Existing queue-controller and scheduler code are unchanged.',
        source=bind(Path(__file__)),registered_utc=now()))
    print(json.dumps(dict(revisions=len(revisions),max_observed_seconds=max(r['wall_seconds'] for r in evidence),new_hard_seconds=600)))


if __name__=='__main__':run()
