"""Execute the fixed10/50 placement endpoints, then score the full family."""
import gc
import signal
import traceback
from threadpoolctl import threadpool_limits
from partial_core import *
from analysis import export_map, run_analysis

def run():
    started=time.monotonic();plan=check_binding()
    decision=read(STUDY/'decision.json');q=read(STUDY/'qualification-complete.json')
    assert decision['status']=='admit_fixed_four_partial_placement_candidates'
    assert decision['contract_sha256']==sha(STUDY/'contract.json')
    assert decision['manifest_sha256']==sha(CODE/'manifest.json')
    assert decision['qualification_sha256']==sha(STUDY/'qualification-complete.json')
    assert q['status']=='passed' and q['fits_remaining_window']
    assert q['forecast_with50percent_margin20min_scoring5min_wrap_seconds']<DEADLINE-time.time()
    assert not (STUDY/'window.json').exists()
    fit_deadline=min(time.time()+6000,DEADLINE-1500)
    write(STUDY/'window.json',{'utc':now(),'fit_deadline_timestamp':fit_deadline,
        'whole_deadline_timestamp':DEADLINE,'decision_sha256':sha(STUDY/'decision.json')})
    matrix=probabilities();receipts={}
    for n,value in read(STUDY/'affinities/complete.json')['files'].items():assert sha(STUDY/'affinities'/n)==value
    for d in [2,3]:
        guard(fit_deadline);begin=time.monotonic()
        reference,shift,center,scale,initial=frame(d);fixed_hash=array_sha(reference)
        assert fixed_hash==read(STUDY/'qualification-first.json')['dimensions'][str(d)]['fixed_reference_sha256']
        partial=new_partial(initial,reference,matrix);folder=STUDY/'fits'/f'{d}d';folder.mkdir(parents=True)
        for completed in range(5,51,5):
            guard(fit_deadline);optimize(partial,5);guard(fit_deadline)
            assert np.isfinite(partial).all() and array_sha(reference)==fixed_hash
            save_state(folder/'rolling.npz',partial,completed)
            write(folder/'rolling.json',{'utc':now(),'updates':completed,'state_sha256':sha(folder/'rolling.npz'),
                'contract_sha256':sha(STUDY/'contract.json'),'fixed_reference_sha256':fixed_hash,
                'affinities_receipt_sha256':sha(STUDY/'affinities/complete.json')})
            write(STUDY/'progress.json',{'status':'optimizing','utc':now(),'dimension':d,
                'completed_updates':completed,'seconds_this_dimension':time.monotonic()-begin,'pid':os.getpid()})
            if completed in [10,50]:
                save_state(folder/f'i{completed:05d}.npz',partial,completed)
                export_map(partial,shift,center,scale,d,completed,fixed_hash)
        assert array_sha(reference)==fixed_hash
        for n,value in read(STUDY/'affinities/complete.json')['files'].items():assert sha(STUDY/'affinities'/n)==value
        receipts[str(d)]={'status':'complete','utc':now(),'updates':50,'seconds':time.monotonic()-begin,
            'fixed_reference_unchanged':True,'stored_affinities_unchanged':True,'qualification_updates_reused':False}
        write(folder/'complete.json',receipts[str(d)])
        del partial,reference,initial;gc.collect()
    write(STUDY/'fit-complete.json',{'status':'complete','utc':now(),'dimensions':receipts,
        'seconds':time.monotonic()-started,'final_test_queries_used':False})
    run_analysis(DEADLINE)
    write(STUDY/'complete.json',{'status':'complete','utc':now(),'summary_sha256':sha(STUDY/'summary.json'),
        'result_audit_sha256':sha(STUDY/'result-audit.json'),'seconds':time.monotonic()-started,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'final_test_queries_used':False,'GPU_used':False})

if __name__=='__main__':
    def interrupted(*unused):raise InterruptedError('Partial placement stopped; preserve all outputs')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        with threadpool_limits(limits=4):run()
    except BaseException:
        write(STUDY/'failure.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
            'partial_outputs_retained':True,'final_test_queries_used':False})
        raise
