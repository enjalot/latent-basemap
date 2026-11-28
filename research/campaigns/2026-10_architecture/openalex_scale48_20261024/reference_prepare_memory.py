"""Admit four pending 4M query preparations under a measured hard 4GiB cap."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate

REG=ROOT/'registrations/reference4m-query-preparation-memory-v1.json'


def run():
    core=REPO/'experiments/openalex_scale48_20261024/reference_queries.py'
    evidence=[]
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        receipt=read(p);spec=read(p.with_name('spec.json'));argv=spec['argv']
        if receipt['status']!='complete' or len(argv)!=5 or argv[2]!=MODULE+'.reference_queries' or argv[3]!='prepare':continue
        fit=read(ROOT/'fits'/argv[4]/'fit.json')
        assert 1000000<=fit['reference_count']<=8000000 and fit['dimension']==2 and fit['query_count']==4096
        assert 0<receipt['peak_sampled_rss_bytes']<2*1024**3
        prep=read(ROOT/'data/reference-only-queries'/argv[4]/'complete.json')
        assert prep['status']=='complete' and prep['source']==bind(core)
        evidence.append(dict(receipt=bind(p),reference_count=fit['reference_count'],
            peak_sampled_rss_bytes=receipt['peak_sampled_rss_bytes']))
    assert len(evidence)>=20 and any(r['reference_count']==8000000 for r in evidence)
    records=[]
    for prefix in ['r06-pagerank-4m','r07-portfolio-4m']:
        for arm in ['b0005','b0010']:
            old=prefix+'-'+arm+'-prepare';new=old+'-memory-v2'
            q=read(ROOT/'queue'/(old+'.json'));s=read(q['job']['path'])
            assert not (ROOT/'jobs'/old/'state.json').exists()
            assert s['argv'][2:4]==[MODULE+'.reference_queries','prepare'] and s['memory_gib']==16
            fitp=ROOT/'fits'/s['argv'][4]/'fit.json';fit=read(fitp)
            assert fit['reference_count']==4000000 and fit['dimension']==2 and fit['query_count']==4096
            assert not any(Path(p).exists() for p in s['expected_outputs'])
            immutable(ROOT/'queue-cancelled'/(old+'.json'),dict(successor=new,
                reason='Use the measured4GiB hard preparation cap; keep exact numerical producer, arguments and all outputs.',cancelled_utc=now()))
            job(new,s['argv'],gpu=s['gpu'],fit=s['is_fit'],seconds=s['seconds'],threads=s['threads'],memory=4,
                disk=s['disk_gib'],outputs=s['expected_outputs'],dependencies=[*q['dependencies'],REG],priority=q['priority'],env=s.get('env'))
            sp=ROOT/'specs'/(new+'.job.json');successor=read(sp)
            for key in ['argv','gpu','is_fit','seconds','threads','disk_gib','expected_outputs']:assert successor[key]==s[key]
            validate(successor,read(ROOT/'campaign.json'))
            records.append(dict(original=q['job'],successor=bind(sp),fit=bind(fitp)))
    immutable(REG,dict(status='admitted',jobs=records,evidence=evidence,core=bind(core),
        original_memory_gib=16,hard_memory_gib=4,maximum_observed_peak_gib=max(r['peak_sampled_rss_bytes'] for r in evidence)/2**30,
        numerical_producer_and_arguments_unchanged=True,active_jobs_changed=False,
        rationale='Twenty-two completed1M/2M/4M/8M preparations peak below1GiB. The original routine holds reference coordinates, owner/order arrays andbounded64-query source-Gram batches, not the full high-dimensional reference matrix. A4GiB hard cap retains more than4x observed headroom andallows these short CPU stages beside the32GiB public truth job.',
        source=bind(Path(__file__)),admitted_utc=now()))
    print('Four4M reference-query preparations admitted with hard4GiB caps; max observed',max(r['peak_sampled_rss_bytes'] for r in evidence)/2**30,flush=True)


if __name__=='__main__':run()
