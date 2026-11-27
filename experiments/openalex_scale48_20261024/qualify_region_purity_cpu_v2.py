"""Independent component oracles and complete CPU source-universe replay."""
from .common import *
from . import region_purity_cpu as adapter
from . import region_purity_source as original
from . import public_source
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import numpy as np
import tempfile
import time


def synthetic_universe(folder):
    rng=np.random.default_rng(66027);patterns=rng.normal(size=(64,17)).astype(np.float32)
    patterns/=np.linalg.norm(patterns,axis=1,keepdims=True)
    patterns[1]=patterns[0]
    query=patterns[[0,1,2,3,20,21,22,23]].copy();n=1000000
    ids=np.arange(n,dtype=np.int64);qi=np.arange(n,n+len(query),dtype=np.int64)
    manifest=folder/'manifest.json';immutable(manifest,dict(synthetic=True))
    reg=dict(read(original.REG),query_count=len(query));rp=folder/'registration.json';immutable(rp,reg)
    centers=[patterns[:7].astype(float),patterns[:13].astype(float)];entries=[]
    for k,c in enumerate(centers):
        p=folder/f'centers{k}.npy';np.save(p,c);entries.append(dict(k=len(c),centers=bind(p)))
    base=folder/'source';cp=base/'synthetic/codebooks/complete.json';immutable(cp,dict(status='complete',registration=bind(rp),vocabularies=entries))
    class Source:
        def __init__(self,dataset):assert dataset=='synthetic';self.record=dict(role_manifest=bind(manifest))
        def arrays(self,role):
            assert role in ['ref_heldout','dev_queries']
            return (ids,ids) if role=='ref_heldout' else (np.arange(len(query)),qi)
        def vectors(self,role,selection=slice(None),normalize=False):
            assert normalize
            return patterns[np.asarray(ids[selection])%len(patterns)].copy() if role=='ref_heldout' else query[selection].copy()
        def close(self):pass
    routine=injected(original.universe,setup=adapter.setup,Source=Source,BASE=base,REG=rp,check=lambda:reg)
    assert routine.__code__ is original.universe.__code__
    routine('synthetic','ref_heldout');result=read(base/'synthetic/ref_heldout/complete.json')
    labels=np.load(result['labels']['path']);qlabels=np.load(result['query_labels']['path']);qrows=np.load(result['query_positions']['path'])
    tiny_labels=np.column_stack([[np.argmin(original.squared_distances(x,c)) for x in patterns] for c in centers])
    np.testing.assert_array_equal(labels,tiny_labels[np.arange(n)%len(patterns)])
    np.testing.assert_array_equal(qlabels,np.column_stack([[np.argmin(original.squared_distances(x,c)) for x in query[qrows]] for c in centers]))
    observed=np.load(result['panels'][0]['source_agreement']['path']);requests=original.budgets(n)
    for i,row in enumerate(query[qrows]):
        distances=original.squared_distances(row,patterns)[np.arange(n)%len(patterns)]
        expected=original.agreement(distances,labels,qlabels[i],requests)
        np.testing.assert_allclose(observed[i],expected,rtol=0,atol=2e-15)
    assert result['panels'][0]['full_component_witnesses_passed'] and result['self_matches_absent']
    return dict(reference_rows=n,query_rows=len(query),all_query_all_budget_agreements_equal_component_oracle=True,
        all_source_and_query_labels_equal_component_oracle=True,duplicate_vectors_and_duplicate_centroids=True,
        original_universe_code_object=True,full_reference_witnesses_passed=True)


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(4);start=time.monotonic();original.check();assert not adapter.QUAL.exists() and not adapter.REG.exists()
    torch=adapter.setup();codebooks=[];cases=[];comparisons=0
    for dataset in read(original.REG)['datasets']:
        cp=original.BASE/dataset/'codebooks/complete.json';cb=read(cp);codebooks.append(bind(cp))
        assert cb['status']=='complete' and cb['registration']==bind(original.REG)
        source=public_source.Source(dataset)
        rows=source.vectors('train_512k',slice(0,64),normalize=True)
        for entry in cb['vocabularies']:
            assert bind(entry['centers']['path'])==entry['centers'];codebooks.append(entry['centers']);centers=np.load(entry['centers']['path'])
            labels,ambiguous=original.nearest(torch,rows,centers)
            expected=np.array([np.argmin(original.squared_distances(row,centers)) for row in rows])
            np.testing.assert_array_equal(labels,expected);comparisons+=len(rows)
            cases.append(dict(dataset=dataset,k=entry['k'],rows=len(rows),component_labels_exact=True,ambiguous=ambiguous))
        source.close()
    cuda_replays=[]
    for dataset in ['jina-fineweb-en','openalex-denseon']:
        p=original.BASE/dataset/'ref_heldout/complete.json';old=read(p);source=public_source.Source(dataset)
        positions=np.load(old['query_positions']['path']);q=source.vectors('dev_queries',positions,normalize=True)
        refs=source.vectors('ref_heldout',slice(0,257),normalize=True)
        cb=read(old['codebooks']['path']);centers=[np.load(v['centers']['path']) for v in cb['vocabularies']]
        np.testing.assert_array_equal(np.column_stack([original.nearest(torch,q,c)[0] for c in centers]),np.load(old['query_labels']['path']))
        np.testing.assert_array_equal(np.column_stack([original.nearest(torch,refs,c)[0] for c in centers]),np.load(old['labels']['path'],mmap_mode='r')[:257])
        cuda_replays.append(dict(completed_source=bind(p),query_rows=len(q),reference_rows=len(refs),both_vocabularies_equal_existing_cuda_labels=True));source.close()
    with tempfile.TemporaryDirectory(prefix='region-purity-cpu-',dir=ROOT/'data') as temp:synthetic=synthetic_universe(Path(temp))
    jobs=[]
    for p in sorted((ROOT/'queue').glob('region-purity-source-*.json')):
        if (ROOT/'queue-cancelled'/p.name).exists():continue
        q=read(p);sp=read(q['job']['path'])
        if not sp['gpu'] or sp['argv'][2:4]!=[MODULE+'.region_purity_source','universe']:continue
        receipt=ROOT/'jobs'/q['id']/'receipt.json'
        if receipt.exists() and read(receipt)['status']=='complete':continue
        assert not (ROOT/'jobs'/q['id']/'state.json').exists() and not any(Path(o).exists() for o in sp['expected_outputs'])
        revised=dict(sp,id=q['id']+'-cpu-v2',argv=[PYTHON,'-m',MODULE+'.region_purity_cpu',*sp['argv'][4:]],gpu=False,seconds=7200)
        validate_job(revised,read(ROOT/'campaign.json'))
        jobs.append(dict(id=q['id'],queue=bind(p),original_job=q['job'],revised_spec=revised,dataset=sp['argv'][4],role=sp['argv'][5]))
    assert len(jobs)==15
    # No CUDA methods are exposed by the adapter, including availability checks.
    try:torch.cuda
    except AssertionError:pass
    else:raise AssertionError('CUDA access was allowed')
    immutable(adapter.QUAL,dict(status='passed',source=bind(__file__),adapter=bind(adapter.__file__),
        bound_sources=[bind(p) for p in [original.__file__,public_source.__file__,Path(original.__file__).with_name('region_purity_core.py')]],
        codebooks=codebooks,actual_component_label_comparisons=comparisons,actual_cases=cases,completed_cuda_label_replays=cuda_replays,
        synthetic_universe=synthetic,jobs=jobs,all15_nonfit_CPU_specs_valid=True,no_new_actual_full_universe_outcomes_computed=True,
        no_queue_written=True,original_codebooks_metrics_budget_definitions_and_witnesses_unchanged=True,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('CPU source-region qualification passed',comparisons,'actual component labels;',len(jobs),'unstarted jobs;',time.monotonic()-start,flush=True)


if __name__=='__main__':run()
