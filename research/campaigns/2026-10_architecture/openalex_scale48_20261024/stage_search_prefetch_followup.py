"""Bound the live-profile-driven source I/O correction to untouched search math."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .scheduler import alive


def run():
    qual=ROOT/'reports/source-read-cache-qualification-v1.json';assert read(qual)['status']=='passed'
    intervention=ROOT/'registrations/mixed-source-search-madvise-intervention-v1.json'
    assert read(intervention)['mapped_release_fraction']>.9
    jid='bench4m-minilm-mix-source-search';folder=ROOT/'jobs'/jid
    receipt=read(folder/'receipt.json');assert receipt['status']=='failed'
    state=read(folder/'state.json');assert not alive(state['child'])
    old=ROOT/'benchmarks/minilm-mix/4m/source-search'
    preserved=old.with_name('source-search.interrupted-madvise-v1')
    assert old.is_dir() and not preserved.exists()
    assert not (old/'search_receipt.json').exists()
    old.rename(preserved)
    arrays=[bind(p) for p in sorted(preserved.glob('*.npy'))]
    assert arrays
    records=[]
    for dataset in ['minilm-mix','monet-clip','minilm-wikipedia-en']:
        jid='bench4m-'+dataset+'-source-search';qp=ROOT/'queue'/(jid+'.json');queue=read(qp)
        original=read(queue['job']['path'])
        if dataset!='minilm-mix':assert not (ROOT/'jobs'/jid/'state.json').exists()
        spec_path=Path(original['argv'][-1]);spec=read(spec_path)
        assert spec['query_batch_rows']==spec['candidate_count']==128
        spec['source_read_cache_qualification']=str(qual)
        successor_spec=spec_path.with_name('source_search.prefetch-v1.json');immutable(successor_spec,spec)
        identifier=jid+'-prefetch-v1';runner=REPO/'experiments/openalex_scale48_20261024/projection_search_prefetch.py'
        if dataset!='minilm-mix':
            immutable(ROOT/'queue-cancelled'/(jid+'.json'),dict(status='cancelled',successor=identifier,
                reason='Qualified raw prefetch avoids full-mapping release per128-row search batch. Same source vectors,numerical batches andexact quality gate.',created_utc=now()))
        job(identifier,[original['argv'][0],runner,successor_spec],gpu=True,seconds=original['seconds'],
            threads=original['threads'],memory=original['memory_gib'],disk=original['disk_gib'],env=original['env'],
            outputs=original['expected_outputs'],dependencies=queue['dependencies']+[str(qual)],priority=queue['priority'])
        successor=ROOT/'specs'/(identifier+'.job.json');validate(read(successor),read(ROOT/'campaign.json'))
        records.append(dict(dataset=dataset,original_job=queue['job'],original_search_spec=bind(spec_path),
            successor_job=bind(successor),successor_search_spec=bind(successor_spec)))
    immutable(ROOT/'registrations/source-search-prefetch-profile-extension-v1.json',dict(status='registered',
        records=records,intervention=bind(intervention),interrupted_receipt=bind(folder/'receipt.json'),
        preserved_partial_arrays=arrays,partial_arrays_admitted_as_completed_search=False,
        reader_qualification=bind(qual),runner=bind(runner),reader=read(qual)['core'],
        pca_predecessor=bind(ROOT/'registrations/pca4m-source-search-prefetch-v1.json'),
        numerical_change='None to128-row normalized query matrices,CAGRA index/search parameters,candidate reranking orfull-support recall gates. Rawsource reads are grouped8192at a time. Fresh index build is audited,not assumed bitwise equal to an interrupted build.',
        source=bind(Path(__file__)),registered_utc=now()))
    print('Qualified source-prefetch successors staged for mix,CLIP,Wikipedia;partial mix artifacts retained',flush=True)


if __name__=='__main__':run()
