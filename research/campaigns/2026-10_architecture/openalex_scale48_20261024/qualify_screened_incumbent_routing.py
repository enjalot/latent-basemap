"""Independent rational bounds and full-pipeline integration checks for R45."""
from .common import *
from . import screened_incumbent_routing as experiment
from . import screened_incumbent_routing_core as core
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from fractions import Fraction
import itertools
import numpy as np


def rejected(function):
    try:function()
    except (AssertionError,ValueError,IndexError,OverflowError):return
    raise AssertionError('Invalid fixture accepted.')


def bound_oracles():
    rng=np.random.default_rng(45025);checked=decisions=0
    for trial in range(48):
        cells=8;parent=np.repeat(np.arange(cells),[1+(i+trial)%4 for i in range(cells)])
        pop=rng.integers(1,30,cells,dtype=np.int64);owner=np.arange(cells,dtype=np.int32)//2
        # Include exact dyadic values and neighboring floats on rounding edges.
        scores=rng.integers(0,50,len(parent)).astype(float)/2048
        if trial%3==0:scores=np.nextafter(scores,np.inf)
        if trial%3==1:scores=np.nextafter(scores,0)
        scores/=max(1.,float(scores.sum()))
        optional=np.flatnonzero(owner!=0);remaining=int(rng.integers(0,int(pop[optional].sum())+1))
        bound=core.coarse_bound(scores,parent,pop,owner,0,remaining);upper=Fraction(bound['numerator'],bound['denominator'])
        np.testing.assert_equal(bound,core.coarse_bound(scores,parent,pop.astype(np.uint64),owner,0,remaining))
        for bits in itertools.product([0,1],repeat=len(optional)):
            selected_coarse=np.r_[np.flatnonzero(owner==0),optional[np.array(bits,bool)]]
            if int(pop[optional[np.array(bits,bool)]].sum())>remaining:continue
            selected=np.flatnonzero(np.isin(parent,selected_coarse))
            exact=sum((Fraction.from_float(float(scores[i])) for i in selected),Fraction(0))
            actual=Fraction.from_float(core.utility(selected,scores))
            assert exact<=upper and actual<=upper
            assert not core.strictly_exceeds(float(actual),bound);checked+=1
        # Direct exact-rational comparison checks strict tie retention.
        for value in [0.,.5,1.,np.nextafter(1.,np.inf)]:
            expected=Fraction.from_float(float(value))>upper
            assert core.strictly_exceeds(value,bound)==expected;decisions+=1
    # Maximum declared dimensions and nearly integral dyadic boundaries.
    n=16384;parent=np.arange(n,dtype=np.int32)%1024;owner=np.arange(1024,dtype=np.int32)//4
    pop=np.full(1024,3906,np.int64);scores=np.full(n,1/n,np.float64)
    for direction in [0.,np.inf]:
        scores=np.nextafter(scores,direction);bound=core.coarse_bound(scores,parent,pop,owner,0,3000000)
        selected_coarse=np.arange(768);selected=np.flatnonzero(np.isin(parent,selected_coarse))
        actual=Fraction.from_float(core.utility(selected,scores))
        assert actual<=Fraction(bound['numerator'],bound['denominator']);checked+=1
    for bad in [dict(scores=np.full(n,np.nan)),dict(scores=-scores),dict(scores=np.ones(n)),
        dict(scores=scores.astype(np.float32)),dict(coarse_pop=np.zeros_like(pop)),
        dict(coarse_pop=pop*2),dict(remaining=-1),dict(remaining=4000001),
        dict(cell_parent=parent+1024),dict(query_owner=1024)]:
        args=dict(scores=scores,cell_parent=parent,coarse_pop=pop,coarse_owner=owner,query_owner=0,remaining=3000000);args.update(bad)
        rejected(lambda:core.coarse_bound(**args))
    assert not core.strictly_exceeds(.5,dict(numerator=1,denominator=2))
    assert core.strictly_exceeds(np.nextafter(.5,np.inf),dict(numerator=1,denominator=2))
    return dict(exhaustive_feasible_coarse_unions=checked,independent_rational_decisions=decisions,
        unsigned_population_conversion_replayed=True,maximum_dimension_rounding_fixtures=2,
        invalid_fixtures_rejected=10,strict_tie_and_next_float_checked=True,
        exact_dyadic_and_adjacent_float_rounding_edges=True)


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);experiment.parent.validate();experiment.inherited.validate()
    intent=read(experiment.INTENT);assert intent['gates']==experiment.GATES and intent['algorithms']==experiment.ALGORITHMS
    independent=bound_oracles();cases=[];contexts={};witnesses=[]
    for support,count in experiment.CASES:
        data=experiment.context(support,count);c=experiment.case(support,count)
        contexts[(support,count)]=dict(inputs=data['inputs'])
        cases.append(dict(key=c['key'],support_rows=support*1000000,reference_rows=count,inputs=data['inputs']))
        if (support,count)==experiment.CASES[0]:
            x=data['algorithm_inputs'];assert not any(k in x for k in ['masks','expected','reg'])
            for row in [0,2048,4095]:
                first,_=core.pipeline(x,row,False);second,detail=core.pipeline(x,row,True)
                experiment.verify(first,data['expected'],row);experiment.verify(second,data['expected'],row)
                third,replayed=core.pipeline(x,row,True);assert detail==replayed
                for key in second:np.testing.assert_array_equal(second[key],third[key])
                witnesses.append(dict(row=row,branch=detail['branch'],remaining_payload=detail['remaining_payload']))
            # Reversed independent request order must reproduce every scalar and cell.
            for row in [4095,2048,0]:
                result,_=core.pipeline(x,row,True);experiment.verify(result,data['expected'],row)
    fixed=np.sort(np.random.default_rng(20261024).choice(4096,512,replace=False))
    np.testing.assert_array_equal(intent['sampling']['rows'],fixed)
    timing=np.ones((3,512,2,2));timing[:,:,1,:]=.5
    summary=experiment.describe(timing)
    assert summary['total_cpu_ratio']==summary['p95_query_median_cpu_ratio']==.5
    assert summary['each_pass_total_cpu_ratios']==[.5]*3 and all(experiment.checks(summary,True).values())
    for bad in [np.zeros_like(timing),np.full_like(timing,np.nan),timing[:2]]:rejected(lambda:experiment.describe(bad))
    boundary=dict(summary,total_cpu_ratio=.8,each_pass_total_cpu_ratios=[.9]*3,p95_query_median_cpu_ratio=1.1)
    assert all(experiment.checks(boundary,True).values())
    for key,value in [('total_cpu_ratio',.800001),('each_pass_total_cpu_ratios',[.9,.900001,.9]),('p95_query_median_cpu_ratio',1.100001)]:
        assert not all(experiment.checks(dict(boundary,**{key:value}),True).values())
    assert not all(experiment.checks(boundary,False).values())
    stored={};jobs={};master=dict(cases=cases)
    def fake_bind(path):
        if Path(path).exists():return bind(path)
        return dict(path=str(path),sha256='fixture')
    def fake_read(path):
        if Path(path)==experiment.MASTER:return master
        if Path(path)==experiment.BASE/'transfer-admitted.json':return dict(transfer_admitted=True,master=fake_bind(experiment.MASTER))
        return read(path)
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));assert identifier not in jobs
        jobs[identifier]=dict(spec=spec,dependencies=list(map(str,kwargs['dependencies'])))
    stage=injected(experiment.stage,validate=lambda:None,read=fake_read,bind=fake_bind,
        context=lambda s,n:contexts[(int(s),int(n))],immutable=lambda p,v:stored.setdefault(str(p),v),job=capture)
    for support,count in experiment.CASES:stage(support,count)
    assert len(jobs)==5 and len(stored)==4
    for support,count in experiment.CASES:
        c=experiment.case(support,count);job=jobs['r45-'+c['key']]
        assert str(c['source_index']) in job['dependencies'] and str(c['routes']) in job['dependencies']
        assert not job['spec']['gpu'] and not job['spec']['is_fit'] and job['spec']['seconds']==600
    def denied(path):
        if Path(path)==experiment.BASE/'transfer-admitted.json':return dict(transfer_admitted=False)
        return fake_read(path)
    before=(len(stored),len(jobs));rejected(lambda:injected(stage,read=denied)(4,1000000));assert before==(len(stored),len(jobs))
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),
        intent=bind(experiment.INTENT),bound_sources=[bind(p) for p in experiment.numerical_sources()],cases=cases,
        independent_bound_checks=independent,actual_initial_fixed_witnesses=witnesses,
        both_full_pipeline_outputs_and_reverse_requests_match_frozen_production=True,
        stored_incumbent_masks_excluded_from_algorithm_inputs=True,
        fixed_sample_and_literal_timing_summaries_verified=True,invalid_timing_fixtures_rejected=3,
        all_cost_gate_boundaries_checked=True,virtual_jobs=len(jobs),false_transfer_makes_no_writes=True,
        no_new_evaluation_truth_or_score_opened=True,no_production_timing_or_queue_written=True,completed_utc=now()))
    print('R45 qualified: exact rational bounds, full original pipeline replay and five virtual jobs.',flush=True)


if __name__=='__main__':run()
