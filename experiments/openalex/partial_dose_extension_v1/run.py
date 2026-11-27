"""Resume fixed parent placements to the four prospectively registered endpoints."""
import gc
import signal
import traceback
from threadpoolctl import threadpool_limits
from partial_core import *
from analysis import export_map,run_analysis
from qualify import frame_check,parent_state


def run():
    started=time.monotonic();check_binding(inputs=True)
    decision=read(STUDY/'decision.json');qualification=read(STUDY/'qualification-complete.json')
    assert decision['status']=='admit_fixed_four_partial_extension_candidates'
    assert decision['contract_sha256']==sha(STUDY/'contract.json')
    assert decision['manifest_sha256']==sha(CODE/'manifest.json')
    assert decision['qualification_sha256']==sha(STUDY/'qualification-complete.json')
    assert qualification['status']=='passed' and qualification['fits_remaining_window']
    assert time.time()+qualification['fit_forecast_with50percent_margin_plus600']<FIT_DEADLINE
    assert time.time()+qualification['whole_forecast_with1200evaluation_and300wrap']<DEADLINE
    assert not (STUDY/'window.json').exists()
    write(STUDY/'window.json',{'utc':now(),'fit_deadline_timestamp':FIT_DEADLINE,
        'whole_deadline_timestamp':DEADLINE,'decision_sha256':sha(STUDY/'decision.json')})
    matrix=probabilities();records={}
    for d in [2,3]:
        guard(FIT_DEADLINE);begin=time.monotonic()
        reference,shift,center,scale=frame_check(d);fixed_hash=array_sha(reference)
        partial,steps=restore(parent_state(d),reference,matrix);assert steps==STARTS[d]
        folder=STUDY/'fits'/f'{d}d';folder.mkdir(parents=True)
        for completed in range(STARTS[d]+5,TARGETS[d][-1]+1,5):
            guard(FIT_DEADLINE);optimize(partial,5);guard(FIT_DEADLINE)
            assert np.isfinite(partial).all() and array_sha(reference)==fixed_hash
            save_state(folder/'rolling.npz',partial,completed)
            write(folder/'rolling.json',{'utc':now(),'updates':completed,'state_sha256':sha(folder/'rolling.npz'),
                'contract_sha256':sha(STUDY/'contract.json'),'fixed_reference_sha256':fixed_hash,
                'parent_state_sha256':sha(parent_state(d))})
            write(STUDY/'progress.json',{'status':'optimizing','utc':now(),'dimension':d,
                'completed_updates':completed,'additional_updates':completed-STARTS[d],
                'seconds_this_dimension':time.monotonic()-begin,'pid':os.getpid()})
            if completed in TARGETS[d]:
                save_state(folder/f'i{completed:05d}.npz',partial,completed)
                export_map(partial,shift,center,scale,d,completed,fixed_hash)
        for fn,h in read(PARENT/'affinities/complete.json')['files'].items():assert sha(PARENT/'affinities'/fn)==h
        records[str(d)]={'status':'complete','utc':now(),'updates':TARGETS[d][-1],
            'parent_updates':STARTS[d],'additional_updates':TARGETS[d][-1]-STARTS[d],
            'seconds':time.monotonic()-begin,'fixed_reference_unchanged':True,
            'stored_affinities_unchanged':True,'qualification_updates_reused':False}
        write(folder/'complete.json',records[str(d)])
        del partial,reference;gc.collect()
    write(STUDY/'fit-complete.json',{'status':'complete','utc':now(),'dimensions':records,
        'seconds':time.monotonic()-started,'final_test_queries_used':False})
    run_analysis(DEADLINE)
    write(STUDY/'complete.json',{'status':'complete','utc':now(),'summary_sha256':sha(STUDY/'summary.json'),
        'result_audit_sha256':sha(STUDY/'result-audit.json'),'seconds':time.monotonic()-started,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'final_test_queries_used':False,'GPU_used':False})


if __name__=='__main__':
    def interrupted(*unused):raise InterruptedError('Extension stopped; preserve committed states')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        with threadpool_limits(limits=4):run()
    except BaseException:
        write(STUDY/'failure.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
            'partial_outputs_retained':True,'final_test_queries_used':False})
        raise
