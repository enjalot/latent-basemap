"""Qualify seed/path dispatch using existing public outcomes only."""
from .common import *
from . import query_racing_seed_replications as study
from .scheduler_phase_v3 import validate as validate_job
from unittest.mock import patch
import numpy as np
import tempfile
import time


def run():
    start=time.monotonic();study.parent.single_thread();study.ladder.validate()
    study.multistart.adapter()['validate']();intent=read(study.INTENT)
    assert intent['new_seeds']==[43,44] and intent['gates']==study.parent.GATES
    assert intent['existing_seed_registration']==bind(study.seeds.REG)
    assert intent['existing_multistart_replication']==bind(study.multistart.MASTER)
    for seed in study.NEW_SEEDS:
        assert not study.case(seed)['fit'].exists()
        assert not any(study.placement(seed,m).exists() or study.score_path(seed,m).exists() for m in study.parent.METHODS.values())
    rows=np.array([0,511,512,1023,1024,2047,2048,3584,4095],np.int64)
    original=study.ladder.source_inputs(study.COUNT,rows)
    namespace=study.adapter(43);namespace['scientific_case']=study.ladder.scientific_case
    adapted=namespace['source_inputs'](study.COUNT,rows)
    assert adapted['inputs']==original['inputs'] and len(adapted['tasks'])==len(original['tasks'])
    np.testing.assert_array_equal(adapted['before'],original['before'])
    for a,b in zip(adapted['tasks'],original['tasks']):
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    actual=study.shards.fill(study.shards.run_tasks(adapted['tasks']),rows)
    fields={};parents={};before=None;exact_fields=0
    for arm,method in study.parent.METHODS.items():
        path=study.ladder.placement(study.COUNT,method);r=read(path);parents[arm]=bind(path)
        field=dict(coordinates=study.parent.array(r['coordinates']).copy())
        for key,b in r['arrays'].items():
            values=study.parent.array(b)
            if key=='proxy':
                field[key]=values[:,1].copy()
                if before is None:before=values[:,0].copy()
                else:np.testing.assert_array_equal(before,values[:,0])
            else:field[key]=values.copy()
        fields[arm]=field
        for key,value in actual[arm].items():
            if key not in ['wall_seconds','cpu_seconds']:
                np.testing.assert_array_equal(value,field[key][rows]);exact_fields+=value.size
    parts=[dict(rows=np.arange(i*512,(i+1)*512,dtype=np.int64),before=before[i*512:(i+1)*512].copy(),
        inputs=original['inputs'],fields={a:{k:v[i*512:(i+1)*512].copy() for k,v in f.items()} for a,f in fields.items()}) for i in range(8)]
    merged_before,merged=study.shards.merge(parts[::-1],original['inputs']);np.testing.assert_array_equal(before,merged_before)
    with tempfile.TemporaryDirectory(prefix='r30-seed-publication-qualification-',dir=ROOT/'data') as temp:
        folder=Path(temp);x=dict(original,c=dict(original['c'],folder=folder/'reports/fixture'))
        metadata=dict(execution_adapter=bind(study.__file__),nested_reference_registration=dict(path='fixture',sha256='0'*64),
            nested_reference_qualification=dict(path='fixture',sha256='0'*64),source_support_rows=2000000,
            root_hierarchy_recipe='256 coarse owners subdivided to512')
        publish=study.shards.publisher(folder,metadata)
        publish(**{k:x[k] for k in ['c','reg','fp','fit','p','bp','prep_path','initial','a','name']},
            before=before,fields=merged,start=time.monotonic())
        index=read(x['c']['folder']/'placements.json')
        for arm,b in index['placements'].items():
            out=read(b['path']);prior=read(parents[arm]['path'])
            assert out['coordinates']['sha256']==prior['coordinates']['sha256']
            for k in prior['arrays']:assert out['arrays'][k]['sha256']==prior['arrays'][k]['sha256']
            for k in metadata:assert out[k]==metadata[k]
            for k in ['containment','method_cpu_seconds','source_proxy_before','source_proxy_after','mean_proposals']:
                assert out[k]==prior[k]
    roster=read(study.seeds.REG)
    assert study.case(42)['name']==study.ladder.case(study.COUNT)['name']
    assert roster['new_seeds']==study.NEW_SEEDS and roster['control_seed']==42
    jobs=[];stored={};audits=[]
    def binder(path):return dict(path=str(path),sha256='0'*64)
    def publish(path,value):
        assert str(path) not in stored;stored[str(path)]=json.loads(json.dumps(value,allow_nan=False))
    def capture(identifier,argv,**kw):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kw.get('gpu',False),is_fit=kw.get('fit',False),
            seconds=kw['seconds'],threads=kw['threads'],memory_gib=kw['memory'],disk_gib=kw['disk'],
            expected_outputs=list(map(str,kw['outputs'])),env=kw.get('env',{}))
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append((spec,list(map(str,kw['dependencies']))))
    for seed in study.NEW_SEEDS:
        c=study.case(seed);namespace=study.adapter(seed)
        assert all(namespace[name].__code__ is getattr(study.ladder,name).__code__ for name in study.FUNCTIONS)
        namespace.update(validate=lambda:None,scientific_case=lambda support,count:(c,{}),
            bind=binder,immutable=publish,job=lambda identifier,argv,**kw:study.route_job(seed,capture,identifier,argv,**kw))
        first=len(jobs);namespace['stage_count'](study.COUNT);batch=jobs[first:]
        assert len(batch)==22 and sum(s['gpu'] for s,_ in batch)==3
        assert all(not s['is_fit'] for s,_ in batch)
        assert sum('-shard-' in s['id'] for s,_ in batch)==8
        for spec,deps in batch:
            if 'query_racing' in spec['argv'][2]:
                assert spec['argv'][2]==MODULE+'.query_racing_seed_replications'
                assert spec['argv'][4]==str(seed) and spec['argv'][5]==str(study.COUNT)
            assert MODULE+'.query_racing_reference_ladder' not in spec['argv']
        producers={out for spec,_ in batch for out in spec['expected_outputs']}
        known={str(study.QUAL),str(c['admission']),str(c['registration']),
            str(study.placement(seed,study.parent.INITIAL)),str(study.score_path(seed,study.parent.BASELINE)),
            str(study.tile_path(seed,study.parent.BASELINE))}
        for spec,deps in batch:
            for p in deps:assert Path(p).exists() or p in producers or p in stored or p in known,(spec['id'],p)
        audits.append(dict(seed=seed,jobs=len(batch),gpu_scores=3,new_fits=0,original_function_codes_unchanged=True))
    assert len({s['id'] for s,_ in jobs})==len(jobs)
    dispatch_checks=[];original_read=study.read;original_bind=study.bind
    def dispatch_bind(path):
        return binder(path) if Path(path) in [study.MASTER,study.QUAL,study.GATE] else original_bind(path)
    for passed in [False,True]:
        emitted=[];writes=[]
        def fixture_read(path):
            if Path(path)==study.GATE:
                return dict(master=original_bind(study.ladder.MASTER),registration=original_bind(study.ladder.case(study.COUNT)['registration']),
                    records=[dict(arm='halving8to4',gate_passed=passed)])
            return original_read(path)
        with patch.multiple(study,validate=lambda:None,read=fixture_read,bind=dispatch_bind,
                job=lambda *args,**kw:emitted.append((args,kw)),immutable=lambda p,v:writes.append((p,v))):
            study.dispatch()
        assert len(writes)==1 and writes[0][1]['replication_admitted']==passed
        assert len(emitted)==(3 if passed else 0)
        if passed:
            assert all(not kw.get('fit',False) for _,kw in emitted)
            for (identifier,argv),kw in emitted[:2]:
                seed=int(argv[-1]);c=study.case(seed)
                assert study.multistart.BASE/(c['key']+'-staged.json') in kw['dependencies']
                assert study.DECISION in kw['dependencies']
        dispatch_checks.append(dict(primary_gate=passed,emitted_jobs=len(emitted),no_fit_admission=True))
    immutable(study.QUAL,dict(status='passed',producer=bind(study.__file__),source=bind(__file__),intent=bind(study.INTENT),
        bound_sources=[bind(m.__file__) for m in [study.ladder,study.parent,study.shards,study.seeds,study.multistart,
            study.parent.core,study.parent.scorer]],unchanged_code_objects=study.FUNCTIONS,
        known_four_million_queries=len(rows),exact_worker_fields=exact_fields,
        complete_publication_replayed_queries=4096,publication_arms=3,virtual_cases=audits,
        conditional_dispatch_checks=dispatch_checks,seed42_parent_type_and_hierarchy_match=True,
        new_seed_fit_or_query_outcomes_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R30 seed qualification passed:',exact_fields,'exact fields,44 virtual jobs, both admission branches.',flush=True)


if __name__=='__main__':run()
