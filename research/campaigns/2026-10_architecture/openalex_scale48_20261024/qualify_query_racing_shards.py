"""Full existing-result replay and bounded dispatch for R30 query batches."""
from .common import *
from . import query_racing_shards as study
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import copy
import numpy as np
import tempfile
import time


def run():
    study.original.validate();assert not study.REG.exists()
    rows=np.array([0,511,512,1023,1024,2047,2048,3584,4095],np.int64)
    x=study.source_inputs(2,1000000,rows);records=study.run_tasks(x['tasks']);actual=study.fill(records,rows)
    parents={};fields={};before=None
    for arm,method in study.original.METHODS.items():
        p=study.original.existing.placement(x['c'],method);r=read(p);parents[arm]=bind(p)
        f={'coordinates':study.original.array(r['coordinates']).copy()}
        for k,b in r['arrays'].items():
            a=study.original.array(b)
            if k=='proxy':
                f[k]=a[:,1].copy()
                if before is None:before=a[:,0].copy()
                else:np.testing.assert_array_equal(before,a[:,0])
            else:f[k]=a.copy()
        assert set(f)==set(study.empty_fields(0)[arm]);fields[arm]=f
        for k,v in actual[arm].items():
            if k not in ['wall_seconds','cpu_seconds']:np.testing.assert_array_equal(v,f[k][rows])
    np.testing.assert_array_equal(x['before'],before[rows])
    parts=[dict(rows=np.arange(i*512,(i+1)*512,dtype=np.int64),before=before[i*512:(i+1)*512].copy(),inputs=x['inputs'],
        fields={a:{k:v[i*512:(i+1)*512].copy() for k,v in f.items()} for a,f in fields.items()}) for i in range(8)]
    merged_before,merged=study.merge(parts[::-1],x['inputs'])
    np.testing.assert_array_equal(before,merged_before)
    for a in fields:
        for k,v in fields[a].items():np.testing.assert_array_equal(v,merged[a][k])
    invalid=[]
    invalid.append(parts[:-1]);invalid.append(parts+[parts[0]])
    bad=copy.deepcopy(parts);bad[0]['rows'][0]=4096;invalid.append(bad)
    bad=copy.deepcopy(parts);bad[0]['rows'][0]=bad[0]['rows'][1];invalid.append(bad)
    bad=copy.deepcopy(parts);bad[0]['inputs']=[dict(path='wrong',sha256='wrong')];invalid.append(bad)
    bad=copy.deepcopy(parts);bad[0]['fields']['uniform6']['seeds']=bad[0]['fields']['uniform6']['seeds'].astype(np.int64);invalid.append(bad)
    for bad in invalid:
        try:study.merge(bad,x['inputs'])
        except (AssertionError,KeyError,IndexError,ValueError):pass
        else:raise AssertionError('Malformed query shard set accepted.')
    with tempfile.TemporaryDirectory(prefix='r30-shards-qualification-',dir=ROOT/'data') as temp:
        folder=Path(temp);saved=[]
        for i,part in enumerate(parts):
            p=folder/f'part-{i}.npz';np.savez(p,rows=part['rows'],before=part['before'],
                **{a+'__'+k:v for a,f in part['fields'].items() for k,v in f.items()})
            saved.append(study.load_part(dict(status='complete',all_exact_source_before_after_checks=True,
                arrays=bind(p),inputs=part['inputs'])))
        loaded_before,loaded=study.merge(saved,x['inputs'])
        fixture=dict(x);fixture['c']=dict(x['c'],folder=folder/'reports/initial')
        f=study.publisher(folder,dict(execution_adapter_fixture=True))
        f(**{k:fixture[k] for k in ['c','reg','fp','fit','p','bp','prep_path','initial','a','name']},
            before=loaded_before,fields=loaded,start=time.monotonic())
        index=read(fixture['c']['folder']/'placements.json')
        for arm,b in index['placements'].items():
            out=read(b['path']);parent=read(parents[arm]['path'])
            assert out['coordinates']['sha256']==parent['coordinates']['sha256']
            assert out['arrays'].keys()==parent['arrays'].keys()
            for k in out['arrays']:assert out['arrays'][k]['sha256']==parent['arrays'][k]['sha256'],(arm,k)
            for k in ['source_proxy_before','source_proxy_after','mean_sweeps','mean_proposals','changed_queries',
                    'movement_over_map15_scale_quantiles','containment','method_cpu_seconds','method_worker_wall_seconds']:
                assert out[k]==parent[k],(arm,k)
    transfer=[]
    for support,count in study.CASES:
        source=study.source_inputs(support,count,np.array([0],np.int64))
        transfer.append(dict(key=source['c']['key'],inputs=source['inputs']))
    stored={};jobs=[];fixture_qualification=dict(transfer_inputs=transfer)
    def reader(path):return fixture_qualification if Path(path)==study.QUAL else read(path)
    def binder(path):return dict(path=str(path),sha256='fixture') if str(path) in stored or not Path(path).exists() else bind(path)
    def publish(path,value):
        assert str(path) not in stored;stored[str(path)]=json.loads(json.dumps(value,allow_nan=False))
    def capture(identifier,argv,**kw):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kw['seconds'],threads=kw['threads'],
            memory_gib=kw['memory'],disk_gib=kw['disk'],expected_outputs=list(map(str,kw['outputs'])),env=kw.get('env',{}))
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(spec)
    injected(study.stage,validate=lambda:None,read=reader,bind=binder,immutable=publish,job=capture)()
    assert len(jobs)==27 and sum(j['seconds']==600 for j in jobs)==24 and sum(j['seconds']==300 for j in jobs)==3
    for support,count in study.CASES:
        c=study.original.case(support,count);old=read(ROOT/'specs'/('r30-'+c['key']+'-place.job.json'))
        final=next(j for j in jobs if j['id']=='r30-'+c['key']+'-assemble-shards-v1')
        assert final['expected_outputs']==old['expected_outputs']
    immutable(study.QUAL,dict(status='passed',source=bind(Path(__file__)),producer=bind(study.__file__),intent=bind(study.INTENT),
        bound_sources=[bind(study.original.__file__),bind(study.original.core.__file__),bind(study.original.qualification.__file__),
            bind(REPO/'experiments/openalex_windows_20261024/scale_geometry.py')],
        actual_initial_query_worker_bitwise_replays=rows.tolist(),arms=study.original.ARMS,
        full4096_row_all_arrays_reverse_shard_merge_bitwise=True,full_NPZ_and_original_publication_array_sha256_replay=True,
        original_publication_source_AST_suffix_unchanged=True,original_containment_and_scalar_statistics_replayed=True,
        malformed_shard_sets_rejected=len(invalid),transfer_inputs=transfer,
        bounded_virtual_jobs=jobs,original_outputs_and_downstream_producers_preserved=True,
        no_unseen_transfer_coordinate_or_query_truth_opened=True,no_real_queue_or_original_output_changed=True,completed_utc=now()))
    print('R30 batching qualified:9actual query replays, full4096-row hashes,6invalid sets,27bounded virtual jobs.',flush=True)


if __name__=='__main__':run()
