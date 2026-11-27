"""Resume both complete coordinate optimizer states with fresh restart/time checks."""
import gc
import importlib.metadata
import pickle
import signal
from threadpoolctl import threadpool_limits
from dose_common import *

def run():
    from openTSNE import OptimizationInterrupt
    started=time.monotonic();plan=qualify();w=window();deadline=w['fit_deadline_timestamp']
    assert importlib.metadata.version('openTSNE')=='1.0.4'
    out=STUDY/'fits';out.mkdir(exist_ok=False)
    stopped=False
    def stop(*unused):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def check():
        guard(deadline)
        if stopped:raise InterruptedError('Coordinate dose interrupted')
    with (AFFINITY_PARENT/'state.pkl').open('rb') as f:large=pickle.load(f)
    assert large['completed_iterations']==2250 and large['binding']==read(AFFINITY_PARENT/'contract.json')
    aff=large['embedding'].affinities;del large;gc.collect()
    assert aff.P.shape==(2000000,2000000) and aff.P.nnz==924809226
    fingerprints={n:array_sha(getattr(aff.P,n)) for n in ['data','indices','indptr']}
    assert fingerprints==plan['affinity_fingerprints']
    parents={};bindings={};qualifications=[]
    for d in [2,3]:
        check();p=paths(d);folder=out/f'{d}d';folder.mkdir()
        with (p['snapshot']/'state.pkl').open('rb') as f:parent=pickle.load(f)
        assert parent['completed_updates']==START[d] and parent['binding']==read(p['prior']/'fit/contract.json')
        np.testing.assert_array_equal(parent['coordinates'],np.load(p['snapshot']/'anchors.f64.npy'))
        assert parent['coordinates'].shape==(2000000,d)
        assert parent['gradient_descent_params']['negative_gradient_method']==('fft' if d==2 else 'bh')
        assert parent['gradient_descent_params']['n_jobs']==16
        parents[d]=parent
        binding={'contract_sha256':sha256(STUDY/'contract.json'),'window_sha256':sha256(STUDY/'window.json'),
            'dimension':d,'parent_state_sha256':sha256(p['snapshot']/'state.pkl'),'parent_binding':parent['binding'],
            'start_updates':START[d],'target_updates':TARGET[d],'affinity_fingerprints':fingerprints,
            'affinity_parent_sha256':plan['input_sha256'][str(AFFINITY_PARENT/'state.pkl')],
            'initialization_sha256':plan['input_sha256'][str(p['prior']/'initialization.f64.npy')],
            'scale':read(p['prior']/'contract.json')['scale'],'worker_sha256':sha256(Path(__file__)),
            'openTSNE_version':'1.0.4','numpy_version':np.__version__,'normal_phase_only':True,'final_test_queries_used':False}
        bindings[d]=binding
        qstart=time.monotonic();reference=restore(parent,aff,parent['binding']);tick=time.monotonic()
        reference.optimize(4,exaggeration=1,momentum=.8,learning_rate='auto',inplace=True)
        ref_seconds=time.monotonic()-tick;expected=capture(reference,START[d]+4,binding)
        split=restore(parent,aff,parent['binding']);split.optimize(2,exaggeration=1,momentum=.8,learning_rate='auto',inplace=True)
        middle=capture(split,START[d]+2,binding);save(folder/'qualification-middle.pkl',middle)
        with (folder/'qualification-middle.pkl').open('rb') as f:loaded=pickle.load(f)
        same(middle,loaded);split=restore(loaded,aff,binding)
        split.optimize(2,exaggeration=1,momentum=.8,learning_rate='auto',inplace=True)
        error=same(expected,capture(split,START[d]+4,binding),kl_atol=1e-10)
        same(middle,loaded)
        with (p['snapshot']/'state.pkl').open('rb') as f:original=pickle.load(f)
        same(parent,original)
        qualified={'status':'passed','dimension':d,'binding':binding,'reference_four_steps_seconds':ref_seconds,
            'four_vs_two_disk_two_arrays_exact':True,'caller_and_serialized_state_unchanged':True,
            'KL_absolute_error':error,'KL_scalar_tolerance':1e-10,'qualification_updates_discarded':True,
            'seconds':time.monotonic()-qstart,'completed_utc':now()}
        write_json(folder/'full-restart-qualification.json',qualified);qualifications.append(qualified)
        write_json(folder/'contract.json',binding)
        del reference,split,expected,middle,loaded,original;gc.collect();check()
    for n,h in fingerprints.items():assert array_sha(getattr(aff.P,n))==h
    predicted=sum(q['reference_four_steps_seconds']/4*(TARGET[q['dimension']]-START[q['dimension']]) for q in qualifications)
    margin=predicted*1.5+240
    write_json(STUDY/'full-restart-qualification.json',{'status':'passed','qualifications':qualifications,
        'predicted_fit_seconds':predicted,'forecast_with_50pct_plus240_seconds':margin,
        'remaining_fit_window_seconds':deadline-time.time(),'affinity_fingerprints_unchanged':True,'completed_utc':now(),
        'final_test_queries_used':False})
    if time.time()+margin>deadline:raise TimeoutError('Measured continuation speed does not fit remaining fit window')
    write_json(STUDY/'fit-admission.json',{'status':'admitted_after_both_full_restart_and_timing_checks',
        'qualification_sha256':sha256(STUDY/'full-restart-qualification.json'),'forecast_with_margin_seconds':margin,
        'admitted_utc':now(),'final_test_queries_used':False})
    fit_results=[]
    for d in [2,3]:
        check();folder=out/f'{d}d';binding=bindings[d];parent=parents[d]
        embedding=restore(parent,aff,parent['binding']);completed=START[d];last_actual=completed
        fit_started=time.monotonic();interrupted=None
        def callback(iteration,error,points):
            nonlocal last_actual,interrupted
            last_actual=completed+iteration-1
            try:check()
            except (InterruptedError,TimeoutError,MemoryError,RuntimeError) as exc:interrupted=repr(exc)
            write_json(folder/'progress.json',{'status':'optimizing','dimension':d,'pid':os.getpid(),
                'completed_block_updates':completed,'actual_updates_at_callback':last_actual,
                'iteration_about_to_update':completed+iteration,'target':TARGET[d],
                'fit_seconds':time.monotonic()-fit_started,'KL':float(error),'updated_utc':now()})
            return interrupted is not None
        while completed<TARGET[d]:
            check();count=min(50,TARGET[d]-completed)
            try:
                embedding.optimize(count,exaggeration=1,momentum=.8,learning_rate='auto',inplace=True,
                    propagate_exception=True,callbacks=callback,callbacks_every_iters=5)
                completed+=count
            except OptimizationInterrupt as exc:
                embedding=exc.final_embedding;completed=last_actual
            payload=capture(embedding,completed,binding);save(folder/'state.pkl',payload)
            if interrupted:break
        if completed==TARGET[d] and interrupted is None:
            snapshot=folder/f'i{completed:05d}';snapshot.mkdir()
            os.link(folder/'state.pkl',snapshot/'state.pkl');np.save(snapshot/'anchors.f64.npy',payload['coordinates'])
            write_json(snapshot/'complete.json',{'status':'complete','binding':binding,'completed_updates':completed,
                'checkpoint_sha256':sha256(snapshot/'state.pkl'),'coordinate_sha256':sha256(snapshot/'anchors.f64.npy'),
                'fit_seconds':time.monotonic()-fit_started,'KL':float(embedding.kl_divergence),
                'qualification_sha256':sha256(folder/'full-restart-qualification.json'),'completed_utc':now(),'final_test_queries_used':False})
        result={'status':'complete' if completed==TARGET[d] else 'incomplete','dimension':d,'completed_updates':completed,
            'start_updates':START[d],'additional_updates':completed-START[d],'fit_seconds':time.monotonic()-fit_started,
            'interruption':interrupted,'completed_utc':now(),'final_test_queries_used':False}
        write_json(folder/'terminal.json',result);fit_results.append(result)
        if completed!=TARGET[d]:raise RuntimeError('Incomplete coordinate-dose fit')
        checked(paths(d)['snapshot']/'state.pkl',binding['parent_state_sha256'])
        del embedding,payload;gc.collect()
    for n,h in fingerprints.items():assert array_sha(getattr(aff.P,n))==h
    checked(AFFINITY_PARENT/'state.pkl',plan['input_sha256'][str(AFFINITY_PARENT/'state.pkl')])
    write_json(out/'terminal.json',{'status':'complete','fits':fit_results,'total_seconds':time.monotonic()-started,
        'affinity_fingerprints_unchanged':True,'completed_utc':now(),'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):run()
