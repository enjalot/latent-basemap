"""R30 control replay, full synthetic pilot path, and bounded R36 dispatch."""
from .common import *
from . import spatial_branch_search_pilot as study
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import numpy as np
import tempfile


def run():
    study.racing.validate();q=read(study.qualification.QUAL)
    assert q['status']=='passed' and q['core']==bind(study.core.__file__)
    decision=read(study.racing.BASE/'transfer-admitted.json')
    assert decision['transfer_admitted'] and 'halving8to4' in decision['passing_candidates']
    source=study.source_inputs(study.ROWS);assert source['selected_rows']==study.ROWS.tolist()
    actual_replays=[]
    for args in source['tasks']:
        rows,points,positive,initial,expected,proxy,radii,lower,upper=args
        for i,row in enumerate(rows):
            if row not in [0,2048,4080]:continue
            value=study.racing.core.optimize(points,positive[i],initial[i],radii[i],lower[i],upper[i],'halving8to4')
            np.testing.assert_array_equal(value['coordinates'],expected[i]);np.testing.assert_equal(value['proxy'],proxy[i])
            actual_replays.append(int(row))
    assert sorted(actual_replays)==[0,2048,4080]
    assert np.bincount([study.rotation(row) for row in study.ROWS],minlength=4).tolist()==[64]*4
    assert all(study.gate(.005,.02,1.,900.).values())
    for j in range(5):
        args=[.005,.02,1.,900.,0];args[j]+=(-1e-8 if j<2 else 1e-8)
        assert not all(study.gate(*args).values())
    rng=np.random.default_rng(362025);fixtures=[];synthetic_rows=[0,16,2048,4080]
    for block,rows in enumerate([synthetic_rows[:2],synthetic_rows[2:]]):
        lo=np.array([.1+block*.7,.15]);hi=lo+np.array([.35,.6]);points=lo+rng.uniform(.01,.99,(80,2))*(hi-lo)
        positive=np.array([points[rng.choice(len(points),15,replace=False)] for _ in rows]);initial=np.array([v.mean(0) for v in positive]);radii=np.full(2,.12)
        expected=[];proxy=[]
        for i in range(2):
            value=study.racing.core.optimize(points,positive[i],initial[i],radii[i],lo,hi,'halving8to4')
            expected.append(value['coordinates']);proxy.append(value['proxy'])
        fixtures.append((np.asarray(rows,np.int64),points,positive,initial,np.asarray(expected),np.asarray(proxy),radii,
            np.repeat(lo[None],2,axis=0),np.repeat(hi[None],2,axis=0)))
    records=[record for args in fixtures for record in study.task(args)]
    arrays,result=study.aggregate(records,synthetic_rows)
    reordered=[]
    for args in fixtures[::-1]:
        reversed_args=(args[0][::-1],args[1],*[v[::-1] for v in args[2:]])
        reordered.extend(study.task(reversed_args))
    other,other_result=study.aggregate(reordered,synthetic_rows)
    for arm in study.ARMS:
        np.testing.assert_array_equal(arrays[arm]['coordinates'],other[arm]['coordinates'])
        keep=[i for i,k in enumerate(study.STAT_KEYS) if k not in ['cpu_seconds','wall_seconds']]
        np.testing.assert_array_equal(arrays[arm]['statistics'][:,keep],other[arm]['statistics'][:,keep])
    assert result['metrics']['race8to4_replay']['mean_counters']['frontier_proxy_gap'] is None
    with tempfile.TemporaryDirectory(prefix='r36-pilot-qualification-',dir=ROOT/'data') as temp:
        folder=Path(temp);master=folder/'registration.json';base=folder/'outputs';out=base/'summary.json'
        baseline=folder/'baseline.json';immutable(baseline,dict(status='synthetic_fixture'))
        temporary_qualification=folder/'qualification.json';immutable(temporary_qualification,dict(status='synthetic_fixture'))
        fixture=dict(case=source['case'],tasks=fixtures,inputs=[],baseline_placement=bind(baseline),selected_rows=synthetic_rows)
        immutable(master,dict(rows=synthetic_rows,inputs=[]))
        function=injected(study.run,validate=lambda:None,source_inputs=lambda rows:fixture,MASTER=master,BASE=base,OUT=out,QUAL=temporary_qualification)
        function();full=read(out);assert full['query_count']==4 and full['ownership_violations']==0
        assert full['all_replayed_racing_coordinates_and_proxies_bitwise_equal'] and not full['new_global_evaluation_truth_opened']
        with np.load(full['arrays']['path']) as a:
            np.testing.assert_array_equal(a['rows'],synthetic_rows)
            for arm in study.ARMS:
                np.testing.assert_array_equal(a[arm+'_coordinates'],arrays[arm]['coordinates'])
                np.testing.assert_array_equal(a[arm+'_statistics'][:,keep],arrays[arm]['statistics'][:,keep])
    stored={};jobs=[];qualification=dict(inputs=source['inputs'],baseline_placement=source['baseline_placement'])
    def reader(path):return qualification if Path(path)==study.QUAL else read(path)
    def binder(path):return dict(path=str(path),sha256='fixture') if str(path) in stored or not Path(path).exists() else bind(path)
    def publish(path,value):
        assert str(path) not in stored;stored[str(path)]=json.loads(json.dumps(value,allow_nan=False))
    def capture(identifier,argv,**kw):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kw['seconds'],threads=kw['threads'],
            memory_gib=kw['memory'],disk_gib=kw['disk'],expected_outputs=list(map(str,kw['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(spec)
    injected(study.stage,validate=lambda:None,read=reader,bind=binder,immutable=publish,job=capture)()
    assert len(jobs)==1 and jobs[0]['seconds']==600 and stored[str(study.MASTER)]['rows']==study.ROWS.tolist()
    immutable(study.QUAL,dict(status='passed',source=bind(Path(__file__)),producer=bind(study.__file__),
        core_qualification=bind(study.qualification.QUAL),intent=bind(study.INTENT),inputs=source['inputs'],
        baseline_placement=source['baseline_placement'],source_case=source['case']['key'],
        prior_racing_control_bitwise_query_replays=sorted(actual_replays),all256_input_rows_have_original_owner_anchors=True,
        four_arm_timing_order_balanced64_each=True,all_five_pilot_gate_boundaries_verified=True,
        synthetic_independent_reverse_and_spawned_worker_replays=True,complete_synthetic_pilot_output_and_aggregation_replayed=True,
        inapplicable_counter_missingness_retained=True,one_valid_bounded_virtual_job=True,
        no_new_actual_branch_coordinate_or_evaluation_truth_opened=True,no_real_queue_written=True,completed_utc=now()))
    print('R36 pilot qualified:3 actual parent replays, full synthetic spawned pipeline, balanced order and bounded dispatch.',flush=True)


if __name__=='__main__':run()
