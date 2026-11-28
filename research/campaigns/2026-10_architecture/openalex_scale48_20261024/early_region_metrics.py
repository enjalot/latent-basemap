"""Priority-only admission of small frozen vocabularies and first4M readout."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .scheduler import alive
from .memory_phases import memory_limit


def run():
    running=[read(p) for p in (ROOT/'jobs').glob('*/state.json')]
    running=[s for s in running if s.get('status')=='running' and (alive(s.get('controller',{})) or alive(s.get('child',{})))]
    used=sum(memory_limit(s) for s in running)
    neural='bench4m-openalex-denseon-N3-priority-v3';ns=read(ROOT/'specs'/(neural+'.job.json'))
    assert not any(s['spec']['gpu'] for s in running)
    assert used+ns['memory_gib']>read(ROOT/'campaign.json')['resources']['host_memory_job_aggregate_gib']
    jobs=[('region-purity-codebooks-'+ds,58) for ds in sorted(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']) if ds!='openalex-denseon']
    jobs.append(('region-purity-source-jina-fineweb-en-ref_heldout',59))
    revisions=[]
    for ident,priority in jobs:
        q=read(ROOT/'queue'/(ident+'.json'));s=read(q['job']['path']);assert not (ROOT/'jobs'/ident/'state.json').exists()
        assert not any(Path(p).exists() for p in s['expected_outputs']) and s['memory_gib']==12
        successor=ident+'-priority-v2'
        immutable(ROOT/'queue-cancelled'/(ident+'.json'),dict(reason='Priority-only small-metric admission during observed canonical GPU fit memory wait; exact producer and resources retained.',successor=successor))
        job(successor,s['argv'],gpu=s['gpu'],fit=s['is_fit'],seconds=s['seconds'],threads=s['threads'],memory=s['memory_gib'],
            disk=s['disk_gib'],outputs=s['expected_outputs'],dependencies=q['dependencies'],priority=priority,env=s['env'])
        sp=ROOT/'specs'/(successor+'.job.json');new=read(sp)
        assert {k:v for k,v in new.items() if k!='id'}=={k:v for k,v in s.items() if k!='id'}
        validate(new,read(ROOT/'campaign.json'))
        revisions.append(dict(previous=q['job'],successor=bind(sp),old_priority=q['priority'],new_priority=priority))
    out=ROOT/'registrations/region-purity-early-readout-priority-v1.json'
    immutable(out,dict(status='registered',revisions=revisions,observed_active_hard_memory_gib=used,
        waiting_neural_job=neural,waiting_neural_memory_gib=ns['memory_gib'],
        purpose='Use the observed memory-constrained GPU gap for seven frozen65536-row codebooks and the first completed new4M condition\'s heldout1M source agreement. Source-label definitions and comparison roster do not change.',
        qualification='Every successor is byte-value identical to the original job specification except ID; only queue priority changes. No running job interrupted. Original hard runtime, RAM, threads, GPU lease, cutoff and total cost bounds retained.',
        no_numerical_recipe_changes=True,source=bind(Path(__file__)),registered_utc=now()))
    print('Priority-only metric successors',len(revisions))


if __name__=='__main__':run()
