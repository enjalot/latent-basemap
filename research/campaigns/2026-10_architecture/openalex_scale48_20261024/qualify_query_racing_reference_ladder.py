"""Qualify the changed scale orchestration without new ladder search outcomes."""
from .common import *
from . import query_racing_reference_ladder as study
from . import query_racing as parent
from . import query_racing_shards as shards
from . import reference_scaling as scaling
from .scheduler_phase_v3 import validate as validate_job
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import tempfile
import time


def run():
    parent.single_thread();parent.validate();study.ladder.validate();q=read(shards.QUAL)
    assert q['status']=='passed' and q['producer']==bind(shards.__file__) and q['source']==bind(q['source']['path'])
    for b in q['bound_sources']:assert bind(b['path'])==b
    rows=np.array([0,511,512,1023,1024,2047,2048,3584,4095],np.int64)
    original=shards.source_inputs(2,1000000,rows)
    with patch.object(study,'scientific_case',parent.validate_case):adapted=study.source_inputs(1000000,rows)
    assert adapted['inputs']==original['inputs'] and len(adapted['tasks'])==len(original['tasks'])
    np.testing.assert_array_equal(adapted['before'],original['before'])
    for a,b in zip(adapted['tasks'],original['tasks']):
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    actual=shards.fill(shards.run_tasks(adapted['tasks']),rows);fields={};parents={};before=None
    for arm,method in parent.METHODS.items():
        p=parent.existing.placement(original['c'],method);r=read(p);parents[arm]=bind(p)
        f=dict(coordinates=parent.array(r['coordinates']).copy())
        for key,b in r['arrays'].items():
            values=parent.array(b)
            if key=='proxy':
                f[key]=values[:,1].copy()
                if before is None:before=values[:,0].copy()
                else:np.testing.assert_array_equal(before,values[:,0])
            else:f[key]=values.copy()
        fields[arm]=f
        for key,value in actual[arm].items():
            if key not in ['wall_seconds','cpu_seconds']:np.testing.assert_array_equal(value,f[key][rows])
    parts=[dict(rows=np.arange(i*512,(i+1)*512,dtype=np.int64),before=before[i*512:(i+1)*512].copy(),inputs=original['inputs'],
        fields={a:{k:v[i*512:(i+1)*512].copy() for k,v in f.items()} for a,f in fields.items()}) for i in range(8)]
    merged_before,merged=shards.merge(parts[::-1],original['inputs']);np.testing.assert_array_equal(before,merged_before)
    with tempfile.TemporaryDirectory(prefix='r30-nested-publication-qualification-',dir=ROOT/'data') as temp:
        folder=Path(temp);x=dict(original,c=dict(original['c'],folder=folder/'reports/fixture'))
        metadata=dict(execution_adapter=bind(study.__file__),nested_reference_qualification_fixture=True,
            source_support_rows=2000000,reference_role='fixture',root_hierarchy_recipe='qualification fixture')
        publish=shards.publisher(folder,metadata)
        publish(**{k:x[k] for k in ['c','reg','fp','fit','p','bp','prep_path','initial','a','name']},before=before,fields=merged,start=time.monotonic())
        index=read(x['c']['folder']/'placements.json')
        for arm,b in index['placements'].items():
            out=read(b['path']);prior=read(parents[arm]['path'])
            assert out['coordinates']['sha256']==prior['coordinates']['sha256']
            for k in prior['arrays']:assert out['arrays'][k]['sha256']==prior['arrays'][k]['sha256']
            for k in metadata:assert out[k]==metadata[k]
            for k in ['containment','method_cpu_seconds','source_proxy_before','source_proxy_after','mean_proposals']:
                assert out[k]==prior[k]
    inputs={};last_ids=last_owner=queries=None;teachers=[];existing_proxy_replays=0
    for n in study.COUNTS:
        x=study.source_inputs(n,np.array([0,2048,4095],np.int64));c=x['c'];f=x['fit'];p=x['p']
        assert f['reference_count']==f['fitted_rows']==n and f['reference_role']=='proj_8m' and f['dimension']==2
        assert f['query_rows_in_affinities']==f['query_rows_in_repulsion']==0 and p['realized_leaves']==512
        teacher=read(p['original_teacher']['path']);assert teacher['training_rows']==2000000;teachers.append(p['original_teacher'])
        ids=parent.array(p['ids']);owners=parent.array(p['owner']);assert len(ids)==len(owners)==n+4096
        if last_ids is not None:
            np.testing.assert_array_equal(ids[:len(last_ids)],last_ids);np.testing.assert_array_equal(owners[:len(last_owner)],last_owner)
        if queries is None:queries=(ids[n:].copy(),owners[n:].copy())
        else:
            np.testing.assert_array_equal(ids[n:],queries[0]);np.testing.assert_array_equal(owners[n:],queries[1])
        last_ids,last_owner=ids[:n].copy(),owners[:n].copy()
        initial=read(study.placement(n,parent.INITIAL));assert initial['fit']==bind(c['fit']) and initial['bitwise_independent_requests']
        np.testing.assert_array_equal(x['initial'],parent.array(initial['coordinates']))
        # Independent scalar checks on already published initial positions only.
        for args,i in x['witnesses']:
            points,positive,position=args[1],args[2][i],args[3][i]
            d=np.square(points-position).sum(1);pd=np.square(positive-position).sum(1)
            cutoff=np.sort(d)[14];strict=int((d<cutoff).sum());ties=int((d==cutoff).sum())
            expected=((pd<cutoff).sum()+(pd==cutoff).sum()*(15-strict)/ties)/15
            row=int(args[0][i]);slot=int(np.flatnonzero(x['rows']==row)[0])
            np.testing.assert_array_equal(x['before'][slot],expected);existing_proxy_replays+=1
        inputs[c['key']]=x['inputs']
    assert all(v==teachers[0] for v in teachers)
    jobs=[];stored={};completed=[];fixture_bind=lambda p:dict(path=str(p),sha256='qualification-fixture')
    real_read=study.read;real_bind=study.bind
    def binder(p):return fixture_bind(p) if Path(p) in [study.MASTER,study.QUAL,study.FORECAST] else real_bind(p)
    def reader(p):
        if Path(p)==study.FORECAST:return dict(extension_admitted=True,registration=fixture_bind(study.MASTER))
        if Path(p)==study.QUAL:return dict(source_inputs=inputs)
        return real_read(p)
    def capture(identifier,argv,**kw):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kw.get('gpu',False),is_fit=kw.get('fit',False),
            seconds=kw['seconds'],threads=kw['threads'],memory_gib=kw['memory'],disk_gib=kw['disk'],
            expected_outputs=list(map(str,kw['outputs'])),env=kw.get('env',{}))
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append((spec,list(map(str,kw['dependencies']))))
    def publish(p,v):
        assert str(p) not in stored;stored[str(p)]=json.loads(json.dumps(v,allow_nan=False));completed.append(str(p))
    with patch.multiple(study,validate=lambda:None,bind=binder,read=reader,job=capture,immutable=publish):
        study.stage();study.advance()
    assert len(jobs)==91 and len({v['id'] for v,_ in jobs})==91
    assert sum('-shard-' in v['id'] for v,_ in jobs)==32 and sum(v['gpu'] for v,_ in jobs)==12
    assert all(not v['is_fit'] for v,_ in jobs)
    producers={output:v['id'] for v,_ in jobs for output in v['expected_outputs']}
    assert len(producers)==sum(len(v['expected_outputs']) for v,_ in jobs)
    for spec,deps in jobs:
        for p in deps:assert Path(p).exists() or p in producers or p in stored or Path(p)==study.QUAL,(spec['id'],p)
        if 'reference8m-shard' in spec['id'] or ('reference8m-' in spec['id'] and spec['id'].endswith('-score')):
            assert str(study.FORECAST) in deps
    # Rejected initial guards produce only the decision, never new8M work.
    closed=[];writes=[]
    with patch.multiple(study,validate=lambda:None,bind=binder,
            read=lambda p:dict(extension_admitted=False,registration=fixture_bind(study.MASTER)) if Path(p)==study.FORECAST else real_read(p),
            stage_count=lambda n:closed.append(n),job=lambda *a,**kw:closed.append(a),immutable=lambda p,v:writes.append((p,v))):
        study.advance()
    assert not closed and len(writes)==1 and writes[0][1]['extension_admitted'] is False
    # Exercise prospective forecast and paired check using small public-shaped fixtures.
    fake_groups=np.repeat(np.arange(4),2);labels=np.array(['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct'])
    generated=[];fixture_forecast=None;loads=[]
    def load_score(p):
        text=str(p);n=next(n for n in study.COUNTS if '/projection-'+str(n)+'/' in text)
        arm=next(a for a,m in study.METHODS.items() if '/'+m+'/' in text);offset=list(study.METHODS).index(arm)*.01
        loads.append((n,arm));x=np.log2(n/1000000);v=.6+offset-.02*x+np.arange(6)[None,:]*.01+np.arange(8)[:,None]*.001
        r=dict(reference_count=n,identity=dict(fit=fixture_bind(study.case(n)['fit']),query_ids_sha256='fixture-queries'),
            nested_query_racing=fixture_bind(study.MASTER),completed_utc='2099-01-01T00:00:00+00:00')
        return r,dict(recall=v,budget_labels=labels)
    def fixture_read(p):
        if Path(p)==study.FORECAST:return fixture_forecast
        if Path(p).name=='public-dev-metadata-v1.json':return dict(datasets={'openalex-denseon':dict(groups=fixture_bind('fixture-groups'))})
        if Path(p).name=='gate.json':return dict(records=[dict(arm='halving8to4',gate_passed=True)])
        return real_read(p)
    fake_scaling=SimpleNamespace(array=lambda b:fake_groups,load=load_score,models=scaling.models,draws=scaling.draws)
    with patch.multiple(study,validate=lambda:None,bind=fixture_bind,read=fixture_read,scaling=fake_scaling,
            immutable=lambda p,v:generated.append((p,v))):
        study.forecast();assert len(generated)==1;fixture_forecast=generated[0][1]
        assert len(loads)==9 and all(n in study.INITIAL for n,_ in loads)
        for r in fixture_forecast['records']:
            expected=.6+list(study.METHODS).index(r['arm'])*.01-.06+np.arange(6)*.01+.0035
            np.testing.assert_allclose(r['models']['linear_prediction_unbounded'],expected,rtol=0,atol=2e-15)
        study.check();assert len(generated)==2
        for r in generated[1][1]['records']:
            np.testing.assert_allclose(r['errors']['linear']['observed_minus_predicted'],0.,rtol=0,atol=2e-15)
            np.testing.assert_allclose(r['four_to_eight_change'],-.02,rtol=0,atol=2e-15)
    immutable(study.QUAL,dict(status='passed',source=bind(__file__),producer=bind(study.__file__),intent=bind(study.INTENT),
        bound_sources=[bind(x) for x in [parent.__file__,parent.core.__file__,parent.qualification.__file__,shards.__file__,
            study.ladder.__file__,scaling.__file__,parent.scorer.__file__,parent.tile_pair.__file__,
            REPO/'experiments/openalex_windows_20261024/scale_geometry.py']],
        inherited_batch_qualification=bind(shards.QUAL),source_inputs=inputs,
        exact_existing_source_input_adapter_replays=rows.tolist(),existing_worker_queries_replayed=len(rows),worker_arms=3,
        full4096_original_publication_all_array_hash_replay=True,all_four_nested_id_and_owner_prefixes_and_common_queries_verified=True,
        same_original2m_teacher_verified=True,existing_initial_proxy_scalar_replays=existing_proxy_replays,
        virtual_jobs=len(jobs),virtual_shards=32,virtual_gpu_scores=12,no_missing_virtual_dependencies=True,
        rejected_advancement_writes_no_jobs=True,all_new8m_placements_and_scores_depend_on_forecast=True,
        synthetic_three_scale_six_budget_forecast_and_paired8m_errors_replayed=True,
        no_new_ladder_search_or_retrieval_outcomes_generated=True,no_real_jobs_or_original_results_changed=True,completed_utc=now()))
    print('Nested R30 qualified: full existing publication replay, four prefix identities,91virtual jobs and prospective forecasting.',flush=True)


if __name__=='__main__':run()
