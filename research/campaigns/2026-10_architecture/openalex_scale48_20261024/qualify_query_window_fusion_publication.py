"""Check R47 metadata-only enrichment and unchanged bounded dispatch."""
from .common import *
from . import query_window_fusion_publication as adapter
from . import query_window_fusion as original
from .query_window_fusion_checks import rejected
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import copy


def run():
    original.validate();assert not original.MASTER.exists()
    # A fixture binding stands in for the qualification currently being built.
    def fixture_bind(path):
        if Path(path)==adapter.QUAL:return dict(path=str(path),sha256='qualification-fixture')
        return bind(path)
    enrich=injected(adapter.enrich,bind=fixture_bind)
    checked=0;contexts={};cases=[]
    for s,n in original.CASES:
        c=original.case(s,n);control=read(c['fine_control']);x=original.context(s,n)
        assert original.inputs.array(x['inputs']['reference_coordinates']).shape==(n,2)
        contexts[(s,n)]=x;cases.append(dict(key=c['key'],context=x))
        for policy in original.core.POLICIES:
            identity=dict(x['identity'],view='frozen_window_with_query_ranking',window_policy=policy['window'],
                query_ranking_policy=policy['arm'],source_support_rows=s*1000000,fitted_reference_count=n)
            value=dict(identity=identity,ranking_policy=policy,arm=policy['arm'],reference_count=n,
                means=[0.,.125,.5,.75,1.,1.],arrays={'fixture':{'path':'unchanged','sha256':'unchanged'}},
                order_key_semantics='generic fixture',reference_coordinates=['unchanged'],query_coordinates=['unchanged'])
            before=copy.deepcopy(value);out=enrich(value,control);assert value==before
            assert set(out)-set(value)=={'publication_adapter','publication_qualification'}
            assert all(out[k]==v for k,v in value.items() if k!='identity')
            assert all(out['identity'][k]==v for k,v in identity.items())
            assert all(out['identity'][k]==control['identity'][k] for k in adapter.INHERITED)
            assert out['identity']['dimension']==2
            assert out['identity']['placement']=='query_window_fusion_'+policy['arm']
            checked+=1
        def publication(path,value):pass
        f=injected(original.score,immutable=publication)
        assert f.__code__ is original.score.__code__
        assert all(f.__globals__[k] is v for k,v in original.score.__globals__.items() if k!='immutable')
    for field in adapter.SHARED+['source_support_rows','fitted_reference_count']:
        bad=copy.deepcopy(value);bad['identity'][field]='mismatched';rejected(lambda:enrich(bad,control))
    badcontrol=copy.deepcopy(control);del badcontrol['identity']['dataset'];rejected(lambda:enrich(value,badcontrol))
    stored={};jobs={};master=dict(cases=cases,registered_utc=now())
    def fake_bind(path):
        key=str(path)
        if key==str(original.MASTER):v=master
        elif key in stored:v=stored[key]
        elif Path(path).exists():return bind(path)
        else:return dict(path=key,sha256='fixture-'+hashlib.sha256(key.encode()).hexdigest())
        return dict(path=key,sha256=hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest())
    def fake_read(path):
        if Path(path)==original.MASTER:return master
        if Path(path)==original.BASE/'transfer-admitted.json':return dict(transfer_admitted=True,registration=fake_bind(original.MASTER))
        return stored[str(path)] if str(path) in stored else read(path)
    def publish(path,value):assert str(path) not in stored;stored[str(path)]=value
    def capture(identifier,argv,**kwargs):
        assert argv[2]==MODULE+'.query_window_fusion_publication'
        assert adapter.QUAL in kwargs['dependencies']
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));assert identifier not in jobs;jobs[identifier]=spec
    class Original:
        job=staticmethod(capture)
    modified_job=injected(adapter.adapted_job,original=Original)
    stage=injected(original.stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,
        job=modified_job,context=lambda s,n:contexts[(int(s),int(n))])
    for s,n in original.CASES:stage(s,n)
    assert len(jobs)==17
    outputs=[p for j in jobs.values() for p in j['expected_outputs']];assert len(outputs)==len(set(outputs))
    before=(len(stored),len(jobs))
    def closed(path):
        if Path(path)==original.BASE/'transfer-admitted.json':return dict(transfer_admitted=False)
        return fake_read(path)
    rejected(lambda:injected(stage,read=closed)(4,1000000));assert before==(len(stored),len(jobs))
    immutable(adapter.QUAL,dict(status='passed',source=bind(__file__),adapter=bind(adapter.__file__),
        original_scorer=bind(original.__file__),original_qualification=bind(original.QUAL),
        all_four_actual_control_identities_checked=True,dimension_verified_from_all_four_reference_arrays=True,
        metadata_fixtures=checked,numerical_fields_and_input_objects_unchanged=True,
        mismatches_rejected=7,scorer_code_and_all_other_globals_unchanged=True,virtual_jobs=len(jobs),
        false_transfer_has_no_writes=True,no_new_experiment_outcomes_opened=True,no_queue_written=True,completed_utc=now()))
    print('R47 publication adapter qualified: 24 metadata fixtures, seven rejections and 17 unchanged bounded jobs.',flush=True)


if __name__=='__main__':run()
