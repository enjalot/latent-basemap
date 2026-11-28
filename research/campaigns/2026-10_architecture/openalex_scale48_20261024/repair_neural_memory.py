"""Use measured4M neural memory and admit concurrent canonical UMAP jobs."""
from .common import *
from .stage_benchmarks import job


def run():
    evidence=RANK/'jobs/oa-4000000-N2-common-v3/receipt.json'
    measured=read(evidence);assert measured['status']=='complete'
    peak=measured['peak_sampled_rss_bytes']/1024**3
    assert 34<peak<35
    entries=[]
    for oldpath in sorted((ROOT/'specs').glob('bench4m-*-N[23].job.json')):
        old=read(oldpath)
        if old['memory_gib']>=38:continue
        ident=old['id'];assert not (ROOT/'jobs'/ident/'state.json').exists()
        q=read(ROOT/'queue'/(ident+'.json'));successor=ident+'-memory-v2'
        immutable(ROOT/'queue-cancelled'/(ident+'.json'),dict(reason='Measured corrected4M N2 initialization peaked34.60GiB, exceeding original28GiB reservation.',successor=successor))
        job(successor,old['argv'],gpu=True,fit=True,seconds=old['seconds'],threads=old['threads'],memory=38,
            disk=old['disk_gib'],outputs=old['expected_outputs'],dependencies=q['dependencies'],priority=q['priority'],env=old['env'])
        reviewid=ident+'-review';review=read(ROOT/'specs'/(reviewid+'.job.json'));rq=read(ROOT/'queue'/(reviewid+'.json'))
        assert not (ROOT/'jobs'/reviewid/'state.json').exists()
        immutable(ROOT/'queue-cancelled'/(reviewid+'.json'),dict(reason='Bind review to successor fit execution receipt.',successor=reviewid+'-memory-v2'))
        args=review['argv'].copy();oldreceipt=str(ROOT/'jobs'/ident/'receipt.json');newreceipt=str(ROOT/'jobs'/successor/'receipt.json')
        assert args[args.index('--job')+1]==oldreceipt;args[args.index('--job')+1]=newreceipt
        deps=[newreceipt if p==oldreceipt else p for p in rq['dependencies']]
        job(reviewid+'-memory-v2',args,seconds=review['seconds'],threads=review['threads'],memory=review['memory_gib'],
            disk=review['disk_gib'],outputs=review['expected_outputs'],dependencies=deps,priority=rq['priority'])
        entries.append(dict(previous=bind(oldpath),successor=bind(ROOT/'specs'/(successor+'.job.json')),numerical_recipe_changed=False))
    campaign=read(ROOT/'campaign.json');previous=ROOT/'registrations/campaign-before-memory-v3.json';immutable(previous,campaign)
    total=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemTotal:')))*1024
    assert total/1024**3>123
    campaign['resources']['host_memory_job_aggregate_gib']=102
    write(ROOT/'campaign.json',campaign)
    immutable(ROOT/'registrations/neural4m-memory-and-concurrency-v3.json',dict(status='registered',
        prior_campaign=bind(previous),updated_campaign=bind(ROOT/'campaign.json'),evidence=bind(evidence),measured_neural_peak_gib=peak,
        entries=entries,host_total_gib=total/1024**3,aggregate_reservation_gib=102,
        rationale='38GiB neural reservation adds9.8% to measured34.60GiB peak.64GiB UMAP plus38GiB neural can coexist on123.43GiB host. Existing20GiB live available-memory floor and admission checks remain enforced. Full1536D DINO keeps56GiB and cannot overlap64GiB UMAP.',
        queue_source=bind(REPO/'experiments/openalex_scale48_20261024/queue_memory_v2.py'),
        source=bind(Path(__file__)),registered_utc=now()))


if __name__=='__main__':run()
