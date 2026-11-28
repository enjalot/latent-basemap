"""R35 ten-arm all-owner replication with explicit available-control replay."""
from .common import *
from . import composed_density_transport_probe as probe
from . import linear_density_flow_full as linear_full
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import multiprocessing as mp
import numpy as np
import time
import sys
import tempfile

MASTER=ROOT/'registrations/round35-composed-density-transport-full-v1.json'
QUAL=ROOT/'reports/composed-density-transport-full-qualification-v1.json'
BASE=ROOT/'data/composed-density-transport-full'
OUT=ROOT/'reports/round35-composed-density-transport-full-source-v1.json'
ASSEMBLED=BASE/'assembled.json'
ARMS=[a for a in probe.ARMS if a.startswith('composed')]
NAMES={a:'support2m-reference1m-direct512-'+a for a in ARMS}
METHODS=linear_full.heat_full.METHODS


def validate():
    probe.validate();linear_full.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for key in ['probe_source','probe_result','probe_registration','linear_full_registration','scatter_source']:
        assert bind(q[key]['path'])==q[key]
    assert read(probe.OUT)['full_owner_replication_admitted']
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['intent']==bind(probe.INTENT) and r['owners']==q['owners'] and r['query_methods']==METHODS


def worker(owner):
    return full_worker(owner)



def full_worker(owner):
    from threadpoolctl import threadpool_limits
    start=time.monotonic();cpu_start=time.process_time();reg=read(MASTER)
    row=next(v for v in reg['owners'] if v['owner']==owner);i=read(row['input']['path']);control=read(row['linear_fit']['path'])
    for b in [row['input'],row['linear_fit'],i['arrays'],control['arrays']]:assert bind(b['path'])==b
    assert control['input']==row['input'] and i['population']==control['population'] and i['owner']==control['owner']==owner
    with np.load(i['arrays']['path']) as a:
        world=a['world'];h=a['source_radius'];l=a['map_radius'];lo=a['lower'];hi=a['upper'];positive=a['positives'];rows=a['rows']
    with np.load(control['arrays']['path']) as a:expected={arm:a[arm] for arm in probe.ARMS[:2]}
    prior_binding=row.get('triangular_fit')
    if prior_binding is not None:
        prior=read(prior_binding['path']);assert bind(prior_binding['path'])==prior_binding
        assert prior['owner']==owner and prior['field_details']==control['field_details']
        prior_input=read(prior['input']['path']);assert bind(prior['input']['path'])==prior['input']
        for b in [prior_input['arrays'],prior['arrays']]:assert bind(b['path'])==b
        with np.load(i['arrays']['path']) as current,np.load(prior_input['arrays']['path']) as old:
            assert current.files==old.files
            for key in current.files:np.testing.assert_array_equal(current[key],old[key])
        with np.load(prior['arrays']['path']) as a:
            for arm in probe.previous.ARMS:
                if arm in expected:np.testing.assert_array_equal(a[arm],expected[arm])
                expected[arm]=a[arm]
    density={};field_details={};field_cpu={};outputs={};details={};cpu=np.empty((len(probe.ARMS),3));wall=np.empty_like(cpu)
    with threadpool_limits(1):
        for target in ['source','uniform']:
            begin=time.process_time();density[target],field_details[target]=probe.fields.density_field((world-lo)/(hi-lo),h,l,
                target=target,strength=.25,size=48,sigma=1.5);field_cpu[target]=time.process_time()-begin
        assert field_details==control['field_details']
        for repetition in range(3):
            order=np.roll(np.arange(len(probe.ARMS)),-((int(owner)+repetition)%len(probe.ARMS)))
            for index in order:
                arm=probe.ARMS[index];begin=time.monotonic();bcpu=time.process_time()
                value,receipt=probe.world_transform(world,lo,hi,density[probe.TARGETS[arm]],arm)
                cpu[index,repetition]=time.process_time()-bcpu;wall[index,repetition]=time.monotonic()-begin
                if repetition==0:outputs[arm]=value;details[arm]=receipt
                else:np.testing.assert_array_equal(value,outputs[arm]);assert receipt==details[arm]
                if arm in expected:np.testing.assert_array_equal(value,expected[arm])
        metrics={};radii={};readout_cpu=time.process_time()
        for arm,value in outputs.items():
            radii[arm]=probe.fields.map_radius(value);metrics[arm]=dict(source_recall_sum=float(probe.recall(value,positive).sum()),
                movement_over_native_map15_radius_quantiles=np.quantile(np.linalg.norm(value-world,axis=1)/np.maximum(l,1e-12),[0,.5,.95,1]).tolist())
        readout_cpu=time.process_time()-readout_cpu
    folder=BASE/'owners'/f'{owner:04d}';folder.mkdir(parents=True)
    path=folder/'outputs.npz';assert not path.exists();np.savez(path,rows=rows,**outputs,**{k+'_map_radius':v for k,v in radii.items()})
    rp=folder/'receipt.json';immutable(rp,dict(status='complete',owner=owner,population=len(world),registration=bind(MASTER),
        input=row['input'],original_linear_fit=row['linear_fit'],original_triangular_fit=prior_binding,arrays=bind(path),
        field_details=field_details,field_cpu_seconds=field_cpu,transport_cpu_seconds=cpu.tolist(),transport_wall_seconds=wall.tolist(),
        timing_arm_order=probe.ARMS,timing_repetitions=3,details=details,metrics=metrics,
        linear_coordinates_replayed_bitwise=True,prior_controls_replayed_bitwise=list(expected),all_six_prior_coordinates_replayed_bitwise=len(expected)==6,repeated_transport_outputs_bitwise_equal=True,
        source_readout_cpu_seconds=readout_cpu,total_worker_cpu_seconds=time.process_time()-cpu_start,
        ownership_violations=0,query_rows_read_or_fitted=0,source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    return bind(rp)


def fit():
    validate();start=time.monotonic()
    with mp.get_context('spawn').Pool(4) as pool:records=pool.map(worker,range(512),chunksize=1)
    immutable(BASE/'fits.json',dict(status='complete',registration=bind(MASTER),owners=records,
        source=bind(Path(__file__)),original_control_worker=bind(probe.__file__),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def summarize():
    validate();return injected(probe.summarize,validate=validate,MASTER=MASTER,BASE=BASE,OUT=OUT)()


def assembler():
    def publish(path,value):
        value=dict(value,source=bind(Path(__file__)),original_scatter_source=bind(linear_full.__file__))
        if Path(path).name=='fit.json':
            value.update(reference_postprocess='Half triangular displacement followed by an opposite-order residual-CDF map inside unchanged native owners.',
                worker_seconds_scope='Shared ten-arm source screen,three timing repeats; source readout included. Incremental transport CPU timers are separate.',
                query_methods=METHODS)
        if Path(path)==ASSEMBLED:
            source=read(OUT);value['source_passing_radius_arms']=[r['arm'] for r in source['candidates'] if r['source_gate_passed']]
        immutable(path,value)
    return injected(linear_full.assemble,validate=validate,MASTER=MASTER,BASE=BASE,OUT=OUT,ASSEMBLED=ASSEMBLED,
        ARMS=ARMS,NAMES=NAMES,immutable=publish)


def assemble():
    function=assembler();assert function.__code__ is linear_full.assemble.__code__;function()


def qualify():
    probe.validate();linear_full.validate();screen=read(probe.OUT)
    assert screen['full_owner_replication_admitted'] and any(v['source_gate_passed'] for v in screen['candidates'])
    linear_reg=read(linear_full.MASTER);fits=read(linear_full.BASE/'fits.json')
    assert fits['registration']==bind(linear_full.MASTER)
    p=read(linear_reg['partition']['path']);native_owner=np.load(p['owner']['path'],mmap_mode='r')[:1000000]
    owners=[];seen=np.zeros(1000000,bool);initial={v['owner']:v for v in read(probe.MASTER)['owners']};initial_replays=0
    for fb in fits['owners']:
        f=read(fb['path']);ib=f['input'];i=read(ib['path'])
        for b in [ib,fb,i['arrays'],f['arrays']]:assert bind(b['path'])==b
        assert f['registration']==bind(linear_full.MASTER) and i['owner']==f['owner']
        with np.load(i['arrays']['path']) as a:
            rows=a['rows'];assert ((rows>=0)&(rows<1000000)).all() and not seen[rows].any();seen[rows]=True
            assert len(rows)==i['population'] and (native_owner[rows]==i['owner']).all()
        row=dict(owner=i['owner'],population=i['population'],input=ib,linear_fit=fb)
        if i['owner'] in initial:
            prior_input=read(initial[i['owner']]['input']['path'])
            with np.load(i['arrays']['path']) as current,np.load(prior_input['arrays']['path']) as old:
                assert current.files==old.files
                for key in current.files:np.testing.assert_array_equal(current[key],old[key])
            row['triangular_fit']=initial[i['owner']]['triangular_fit'];initial_replays+=1
        owners.append(row)
    assert seen.all() and [v['owner'] for v in owners]==list(range(512))
    assert initial_replays==16
    initial_fits={read(b['path'])['owner']:b for b in read(probe.BASE/'fits.json')['owners']}
    replayed=[]
    with tempfile.TemporaryDirectory(prefix='r35-full-worker-replay-',dir=ROOT/'data') as temp:
        folder=Path(temp);master=folder/'registration.json';base=folder/'outputs';fixtures=[]
        selected=[v for v in owners if v['owner'] in initial][:2]
        for index,row in enumerate(selected):
            fixture=dict(row)
            if index==1:fixture.pop('triangular_fit')
            fixtures.append(fixture)
        immutable(master,dict(owners=fixtures))
        routine=injected(full_worker,MASTER=master,BASE=base)
        records=[routine(v['owner']) for v in fixtures]
        for index,b in enumerate(records):
            actual=read(b['path']);previous=read(initial_fits[actual['owner']]['path'])
            with np.load(actual['arrays']['path']) as a,np.load(previous['arrays']['path']) as expected:
                assert a.files==expected.files
                for key in a.files:np.testing.assert_array_equal(a[key],expected[key])
            assert actual['details']==previous['details'] and actual['metrics']==previous['metrics']
            assert actual['field_details']==previous['field_details']
            assert actual['prior_controls_replayed_bitwise']==(probe.previous.ARMS if index==0 else probe.ARMS[:2])
            assert np.asarray(actual['transport_cpu_seconds']).shape==(10,3)
            replayed.append(dict(owner=actual['owner'],all_ten_arrays_and_radii_equal=True,
                actual_existing_control_replays=len(actual['prior_controls_replayed_bitwise'])))
        immutable(base/'fits.json',dict(status='complete',registration=bind(master),owners=records))
        out=folder/'summary.json'
        injected(probe.summarize,validate=lambda:None,MASTER=master,BASE=base,OUT=out)()
        value=read(out);assert value['reference_rows']==sum(v['population'] for v in fixtures)
        assert len(value['candidates'])==2 and len(value['owners'])==2
    assert injected(probe.summarize,MASTER=MASTER,BASE=BASE,OUT=OUT).__code__ is probe.summarize.__code__
    function=assembler();assert function.__code__ is linear_full.assemble.__code__
    changed={'validate','MASTER','BASE','OUT','ASSEMBLED','ARMS','NAMES','immutable'}
    assert all(function.__globals__[k] is v for k,v in linear_full.assemble.__globals__.items() if k not in changed)
    for name in NAMES.values():assert not (ROOT/'fits'/name/'fit.json').exists()
    stored={};jobs=[]
    qualification=dict(owners=owners)
    def fake_read(path):
        if Path(path)==QUAL:return qualification
        return read(path)
    def fake_bind(path):
        if str(path) in stored:return dict(path=str(path),sha256='fixture')
        return bind(path) if Path(path).exists() else dict(path=str(path),sha256='fixture')
    def publish(path,value):stored[str(path)]=json.loads(json.dumps(value,allow_nan=False))
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=kwargs.get('fit',False),seconds=kwargs['seconds'],
            threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));jobs.append(dict(spec=spec,dependencies=list(map(str,kwargs['dependencies']))))
    injected(stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=publish,job=capture)()
    assert len(jobs)==3 and stored[str(MASTER)]['query_methods']==METHODS
    assert sum(j['spec']['disk_gib'] for j in jobs)<=.4000001
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),probe_source=bind(probe.__file__),
        probe_result=bind(probe.OUT),probe_registration=bind(probe.MASTER),linear_full_registration=bind(linear_full.MASTER),
        scatter_source=bind(linear_full.__file__),owners=owners,all_reference_rows_exactly_once_in_original_owners=True,
        summary_and_scatter_code_objects_unchanged=True,
        worker_change='Same ten-arm timing/readout with linear controls on512owners and six existing controls on16owners; missing old controls are not fabricated.',
        initial_owner_worker_replays=replayed,worker_optional_control_paths_and_full_summary_replayed=True,
        scatter_numerical_globals_unchanged_only_output_labels_metadata_and_roster_adapted=True,
        all_ten_arms_and_three_repetitions_preserved=True,all_four_candidate_maps_retained_on_admission=True,
        full_registration_and_fit_method_list_preserved=True,three_valid_persisted_virtual_jobs=True,
        no_real_queue_written=True,no_new_full_source_or_query_outcome_opened=True,completed_utc=now()))
    print('R35 full source replication qualified:512owners,1M rows,unchanged scatter,3 bounded jobs.',flush=True)


def stage():
    validate();q=read(QUAL);intent=read(probe.INTENT);parent=read(linear_full.MASTER)
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),intent=bind(probe.INTENT),
        probe_admission=bind(probe.OUT),owners=q['owners'],names=NAMES,parent_fit=parent['parent_fit'],partition=parent['partition'],
        graph=parent['graph'],query_methods=METHODS,source_support_rows=2000000,reference_count=1000000,reference_role='ref_heldout',
        source_screen_gate=intent['source_screen_gate'],prospective_query_gate=intent['query_gate'],
        prospective_scale_policy=intent['scale_policy'],query_evaluation_registered=False,registered_utc=now()))
    for action,seconds,threads,memory,disk,fit_flag,out,deps in [
        ('fit',600,4,8,.28,True,BASE/'fits.json',[MASTER,QUAL]),
        ('summarize',300,2,6,.01,False,OUT,[BASE/'fits.json']),
        ('assemble',300,2,8,.07,False,ASSEMBLED,[OUT])]:
        job('r35-composed-density-full-'+action,[PYTHON,'-m',MODULE+'.composed_density_transport_full',action],
            seconds=seconds,threads=threads,memory=memory,fit=fit_flag,disk=disk,outputs=[out],dependencies=deps,priority=38 if fit_flag else 35)
    print('R35 all-owner source replication queued; no query or4M job yet.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
