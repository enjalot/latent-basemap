"""No-quality numerical, actual-shape timing and separate-process resume gates."""
import gc
import math
import sys
import traceback
from threadpoolctl import threadpool_limits
from partial_core import *

def build_probabilities():
    folder=STUDY/'affinities';folder.mkdir()
    nearest=np.load(SEARCH/'nearest.u32.npy',mmap_mode='r')
    cosine=np.load(SEARCH/'cosine.f32.npy',mmap_mode='r')
    assert nearest.shape==cosine.shape and nearest.shape[0]==2005000 and nearest.shape[1]>=30
    n=2005000;k=30
    data=np.lib.format.open_memmap(folder/'data.npy',mode='w+',dtype=np.float64,shape=(n*k,))
    indices=np.lib.format.open_memmap(folder/'indices.npy',mode='w+',dtype=np.int32,shape=(n*k,))
    indptr=np.arange(0,(n+1)*k,k,dtype=np.int32);np.save(folder/'indptr.npy',indptr)
    maximum=0.
    for begin in range(0,n,8192):
        guard();end=min(begin+8192,n)
        ids=np.asarray(nearest[begin:end,:30]);v=np.asarray(cosine[begin:end,:30],dtype=np.float64)
        assert np.all(ids<4000000) and np.all(np.isfinite(v))
        assert np.all(np.diff(np.sort(ids,axis=1),axis=1)>0)
        w=np.exp((v-v.max(1,keepdims=True))/.05);w/=w.sum(1,keepdims=True)
        assert np.all(w>=0) and np.isfinite(w).all()
        maximum=max(maximum,float(np.max(abs(w.sum(1)-1))))
        data[begin*k:end*k]=w.ravel();indices[begin*k:end*k]=ids.ravel()
    data.flush();indices.flush();assert maximum<1e-12
    witnesses=[0,1,249999,1999999] # reference rows only
    error=0.
    for row in witnesses:
        values=[float(v) for v in cosine[row,:30]]
        raw=[math.exp((v-max(values))/.05) for v in values]
        expected=np.array([v/sum(raw) for v in raw])
        error=max(error,float(np.max(abs(data[row*k:(row+1)*k]-expected))))
        np.testing.assert_allclose(data[row*k:(row+1)*k],expected,atol=2e-16,rtol=1e-14)
    record={'status':'passed','shape':[n,4000000],'neighbors_per_row':30,'row_sum_max_error':maximum,
        'scalar_witness_rows':witnesses,'maximum_scalar_weight_error':error,
        'files':{p.name:sha(p) for p in folder.glob('*.npy')},'final_test_queries_used':False}
    write(folder/'complete.json',record)

def first():
    started=time.monotonic();deadline=min(DEADLINE,time.time()+1200)
    write(STUDY/'qualification-window.json',{'utc':now(),'deadline_timestamp':deadline,'pid':os.getpid()})
    check_binding(inputs=True);math_checks=scalar_force_fixture();build_probabilities()
    matrix=probabilities();records={}
    for d in [2,3]:
        guard(deadline);begin=time.monotonic()
        reference,shift,center,scale,initial=frame(d)
        fixed_hash=array_sha(reference)
        native=np.load(paths(d)['native'],mmap_mode='r')
        original=np.load(paths(d)['initial'],mmap_mode='r')
        np.testing.assert_allclose(original/scale+center,native,atol=1e-12,rtol=0)
        assert np.isfinite(reference).all() and np.isfinite(initial).all()
        setup_seconds=time.monotonic()-begin
        small=initial[:256];P=matrix[:256]
        full=new_partial(small,reference,P);optimize(full,4)
        chunks=[]
        for a,b in [(0,128),(128,256)]:
            part=new_partial(small[a:b],reference,P[a:b]);optimize(part,4);chunks.append(np.array(part))
        reversed_=new_partial(small[::-1],reference,P[::-1]);optimize(reversed_,4)
        np.testing.assert_allclose(full,np.concatenate(chunks),atol=1e-10,rtol=1e-12)
        np.testing.assert_allclose(full,reversed_[::-1],atol=1e-10,rtol=1e-12)
        branch=new_partial(small,reference,P);optimize(branch,2)
        save_state(STUDY/f'qualification-{d}d-u2.npz',branch,2)
        optimize(branch,2);same(full,branch)
        save_state(STUDY/f'qualification-{d}d-u4.npz',full,4)
        guard(deadline)
        pilot=new_partial(initial,reference,matrix)
        begin=time.monotonic();optimize(pilot,2);seconds=time.monotonic()-begin
        assert np.isfinite(pilot).all()
        assert array_sha(reference)==fixed_hash
        assert all(sha(STUDY/'affinities'/n)==v for n,v in read(STUDY/'affinities/complete.json')['files'].items())
        records[str(d)]={'full_row_count':len(pilot),'completed_updates':2,
            'seconds_two_updates_including_final_error_evaluation':seconds,'setup_seconds':setup_seconds,
            'fixed_reference_sha256':fixed_hash,'shift':shift.tolist(),'center':center.tolist(),'scale':scale,
            'frame_inversion_all4M_rows_passed':True,'reference_unchanged':True,
            'split_batch_and_reversed_order_passed':True,'same_process4_vs2plus2_exact':True,
            'full_input_pilot_updates_discarded':True}
        write(STUDY/'qualification-progress.json',{'utc':now(),'completed_dimension':d,'records':records})
        del reference,initial,pilot,full,chunks,reversed_,branch,part,native,original;gc.collect()
    guard(deadline)
    write(STUDY/'qualification-first.json',{'status':'passed','utc':now(),'math_checks':math_checks,
        'dimensions':records,'seconds':time.monotonic()-started,'pid':os.getpid(),
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'contract_sha256':sha(STUDY/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json'),
        'quality_scores_computed':False,'final_test_queries_used':False})

def second():
    started=time.monotonic();check_binding();first=read(STUDY/'qualification-first.json')
    assert os.getpid()!=first['pid'];matrix=probabilities();results={}
    deadline=read(STUDY/'qualification-window.json')['deadline_timestamp']
    for d in [2,3]:
        guard(deadline);reference,shift,center,scale,initial=frame(d,256)
        assert array_sha(reference)==first['dimensions'][str(d)]['fixed_reference_sha256']
        partial,steps=restore(STUDY/f'qualification-{d}d-u2.npz',reference,matrix[:256]);assert steps==2
        optimize(partial,2)
        expected,steps=restore(STUDY/f'qualification-{d}d-u4.npz',reference,matrix[:256]);assert steps==4
        same(partial,expected)
        assert array_sha(reference)==first['dimensions'][str(d)]['fixed_reference_sha256']
        results[str(d)]={'separate_process2plus2_equals_uninterrupted4_coordinates_gains_momentum':True,
                        'fixed_reference_unchanged':True}
        del reference,partial,expected;gc.collect()
    raw=sum(v['seconds_two_updates_including_final_error_evaluation']*25+v['setup_seconds']
            for v in first['dimensions'].values())
    # Two-step calls include an extra force evaluation; this is conservative for 5-step chunks.
    forecast=1.5*raw+1200+300
    remaining=DEADLINE-time.time()
    write(STUDY/'qualification-complete.json',{'status':'passed','utc':now(),'pid':os.getpid(),
        'first_receipt_sha256':sha(STUDY/'qualification-first.json'),'resume_checks':results,
        'contract_sha256':sha(STUDY/'contract.json'),'manifest_sha256':sha(CODE/'manifest.json'),
        'affinities_receipt_sha256':sha(STUDY/'affinities/complete.json'),
        'raw_full50_step_both_dimensions_forecast_seconds':raw,
        'forecast_with50percent_margin20min_scoring5min_wrap_seconds':forecast,
        'remaining_seconds':remaining,'fits_remaining_window':forecast<remaining and raw*1.5<6000,
        'seconds':time.monotonic()-started,'quality_scores_computed':False,'final_test_queries_used':False})
    print(json.dumps(read(STUDY/'qualification-complete.json')),flush=True)

if __name__=='__main__':
    try:
        with threadpool_limits(limits=4):
            (first if sys.argv[1]=='first' else second)()
    except BaseException:
        write(STUDY/f'qualification-{sys.argv[1]}-failure.json',{'utc':now(),'traceback':traceback.format_exc()})
        raise
