"""Warm optimizer restart canaries and exact replay of both incumbent maps."""
import pickle
from threadpoolctl import threadpool_limits
from openTSNE import TSNE,affinity,nearest_neighbors
from dose_common import *

def run():
    started=time.monotonic();plan=qualify(False);deadline=min(time.time()+600,1792283127)
    check=lambda:guard(deadline,8)
    out=STUDY/'preparation-checks';out.mkdir(exist_ok=False)
    for p in [SEARCH/'nearest.u32.npy',SEARCH/'cosine.f32.npy']:
        checked(p,plan['input_sha256'][str(p)])
    nn=np.load(SEARCH/'nearest.u32.npy',mmap_mode='r');sim=np.load(SEARCH/'cosine.f32.npy',mmap_mode='r')
    witnesses=np.array([0,271,192942,249999,250000,465892,553972,655290,791874,1372274,1515735,1800093,1807298,1999999,2000000,2000271,2004999])
    results=[]
    for d in [2,3]:
        p=paths(d);base=np.load(p['direct']);incumbent=np.load(p['incumbent_map']);native,motion=geometry(d);math=math_module(d)
        zero=np.zeros_like(motion)
        for begin in range(0,len(base),8192):
            check();end=min(begin+8192,len(base))
            point,_=math.affine_displacement(base[begin:end],native,motion,nn[begin:end],sim[begin:end],.1)
            point,_=totalcap(base[begin:end],point)
            np.testing.assert_array_equal(point.view(np.uint32),incumbent[begin:end].view(np.uint32))
            identity,_=math.affine_displacement(base[begin:end],native,zero,nn[begin:end],sim[begin:end],.1)
            identity,_=totalcap(base[begin:end],identity)
            np.testing.assert_array_equal(identity.view(np.uint32),base[begin:end].view(np.uint32))
        expected=math.scalar_lstsq(base[witnesses],native,motion,nn[witnesses],sim[witnesses],.1)
        expected=scalar_cap(base[witnesses],expected)
        np.testing.assert_allclose(expected,incumbent[witnesses],atol=2e-6,rtol=1e-7)
        results.append({'dimension':d,'all2005000_incumbent_positions_bit_identical':True,
            'all2005000_zero_motion_positions_bit_identical':True,'scalar_max_error':float(abs(expected-incumbent[witnesses]).max()),
            'scalar_witness_indices':witnesses.tolist()})
    x=np.asarray(np.load(C/'large-tsne-2m-v1/graph/anchor-vectors.f32.npy',mmap_mode='r')[:512],dtype=np.float64)
    distances=np.maximum(0,np.sum(x*x,axis=1)[:,None]+np.sum(x*x,axis=1)[None]-2*x@x.T)
    np.fill_diagonal(distances,np.inf);neighbors=np.argsort(distances,axis=1)[:,:90]
    distances=np.sqrt(np.take_along_axis(distances,neighbors,axis=1))
    original=affinity.PerplexityBasedNN(perplexity=30,knn_index=nearest_neighbors.PrecomputedNeighbors(neighbors,distances),n_jobs=4,random_state=0)
    aff=affinity.PrecomputedAffinities(original.P,normalize=False)
    fingerprints={n:array_sha(getattr(aff.P,n)) for n in ['data','indices','indptr']}
    restarts=[]
    for d in [2,3]:
        check();native=np.asarray(np.load(paths(d)['native'])[:512],dtype=np.float64);initial=native-native.mean(axis=0)
        model=TSNE(n_components=d,perplexity=30,initial_momentum=.8,final_momentum=.8,learning_rate='auto',
            negative_gradient_method='fft' if d==2 else 'bh',theta=.5,dof=1,max_step_norm=5,n_jobs=16,random_state=0)
        warm=model.prepare_initial(affinities=aff,initialization=initial)
        warm.optimize(8,exaggeration=1,momentum=.8,learning_rate='auto',inplace=True)
        parent_binding={'scope':'discarded512warmparent','dimension':d};child_binding={'scope':'discarded512warmcontinuation','dimension':d}
        parent=capture(warm,8,parent_binding);caller=pickle.dumps(parent,protocol=pickle.HIGHEST_PROTOCOL)
        reference=restore(parent,aff,parent_binding);reference.optimize(4,exaggeration=1,momentum=.8,learning_rate='auto',inplace=True)
        split=restore(parent,aff,parent_binding);split.optimize(2,exaggeration=1,momentum=.8,learning_rate='auto',inplace=True)
        middle=capture(split,10,child_binding);save(out/f'middle-{d}d.pkl',middle)
        with (out/f'middle-{d}d.pkl').open('rb') as f:loaded=pickle.load(f)
        same(middle,loaded);split=restore(loaded,aff,child_binding)
        split.optimize(2,exaggeration=1,momentum=.8,learning_rate='auto',inplace=True)
        kl=same(capture(reference,12,child_binding),capture(split,12,child_binding),kl_atol=1e-10)
        same(middle,loaded);assert pickle.dumps(parent,protocol=pickle.HIGHEST_PROTOCOL)==caller
        for n,h in fingerprints.items():assert array_sha(getattr(aff.P,n))==h
        restarts.append({'dimension':d,'warm4_vs2_disk2_arrays_exact':True,'parent_middle_and_affinities_unchanged':True,'KL_absolute_error':kl})
    write_json(out/'complete.json',{'status':'passed_incumbent_replay_and_warm_restart_canaries','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'map_replays':results,'warm512_restarts':restarts,
        'full2M_restart_pending':True,'all_canary_updates_discarded':True,'new_quality_scores_computed':False,
        'seconds':time.monotonic()-started,'GPU_used':False,'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4,user_api='blas'):run()
