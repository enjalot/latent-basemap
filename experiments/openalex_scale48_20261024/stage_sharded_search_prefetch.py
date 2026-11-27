from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate


def run():
    oldid='bench4m-monet-dino-full-source-search-sharded-v1'
    assert not (ROOT/'jobs'/oldid/'state.json').exists()
    oldqueue=read(ROOT/'queue'/(oldid+'.json'));oldjob=read(oldqueue['job']['path'])
    qual=ROOT/'reports/dino-source-read-cache-qualification-v1.json'
    qid='qualify-dino-source-read-cache-v1'
    job(qid,[PYTHON,'-m',MODULE+'.qualify_dino_source_cache'],seconds=300,threads=2,memory=4,disk=.01,
        outputs=[qual],dependencies=[ROOT/'reports/source-read-cache-qualification-v1.json'],priority=18)
    newid='bench4m-monet-dino-full-source-search-sharded-prefetch-v2'
    immutable(ROOT/'queue-cancelled'/(oldid+'.json'),dict(status='cancelled',successor=newid,
        reason='Apply qualified raw-prefetch reader to both shard passes before execution;search math and full-support gates unchanged.',created_utc=now()))
    argv=list(oldjob['argv']);argv[2]=MODULE+'.sharded_search_prefetch'
    job(newid,argv,gpu=True,seconds=oldjob['seconds'],threads=oldjob['threads'],memory=oldjob['memory_gib'],
        disk=oldjob['disk_gib'],outputs=oldjob['expected_outputs'],dependencies=[*oldqueue['dependencies'],qual],priority=oldqueue['priority'])
    for jid in [qid,newid]:validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    immutable(ROOT/'registrations/dino-source-search-prefetch-v2.json',dict(status='registered',
        predecessor_job=oldqueue['job'],original_core=bind(Path(__file__).with_name('sharded_search.py')),
        successor_core=bind(Path(__file__).with_name('sharded_search_prefetch.py')),
        reader_core=bind(Path(__file__).with_name('source_read_cache.py')),
        qualification_source=bind(Path(__file__).with_name('qualify_dino_source_cache.py')),
        profile_evidence=bind(ROOT/'registrations/mixed-source-search-madvise-intervention-v1.json'),
        jobs=[bind(ROOT/'specs'/(jid+'.job.json')) for jid in [qid,newid]],
        numerical_change='Only raw-source I/O batching changes. The original qualified search_shard,merge_top15 andexact_audit functions are imported unchanged;128-row normalized numerical batches must match bitwise.',
        protected_roles_opened=False,source=bind(Path(__file__)),registered_utc=now()))


if __name__=='__main__':run()
