"""Qualify the cap without any new quality score."""
from threadpoolctl import threadpool_limits
from totalcap_common import *
from totalcap import totalcap, scalar_cap

def run():
    started=time.monotonic();qualify()
    if (STUDY/'math-qualification.json').exists():raise FileExistsError('Preserve qualification')
    rng=np.random.default_rng(2026101777);fixtures=[]
    for dimension in [2,3]:
        for scale in [1.,1e6]:
            base=(rng.normal(size=(1000,dimension))*scale).astype(np.float32)
            base[0,0]=-0.
            proposed=(base.astype(np.float64)+rng.normal(size=base.shape)*4).astype(np.float32)
            actual,active=totalcap(base,proposed)
            expected=scalar_cap(base,proposed)
            np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=1e-7)
            np.testing.assert_array_equal(actual[~active].view(np.uint32),proposed[~active].view(np.uint32))
            zero,_=totalcap(base,base)
            np.testing.assert_array_equal(zero.view(np.uint32),base.view(np.uint32))
            fixtures.append({'dimension':dimension,'origin_scale':scale,'active':int(active.sum()),'scalar_max_error':float(abs(actual-expected).max())})
    base=np.zeros((3,3),dtype=np.float32);proposed=np.array([[3,4,0],[3,4.0000005,0],[0,0,-0.]],dtype=np.float32)
    actual,active=totalcap(base,proposed)
    np.testing.assert_array_equal(active,[False,True,False])
    np.testing.assert_array_equal(actual[[0,2]].view(np.uint32),proposed[[0,2]].view(np.uint32))
    base=np.load(DIRECT);raw=np.load(RAW)
    lengths=np.linalg.norm(raw.astype(np.float64)-base,axis=1)
    selected=np.flatnonzero(lengths>5)
    assert len(selected)==8 and np.all(selected<2000000)
    witnesses=np.unique(np.r_[selected,[0,271,249999,250000,1999999,2000000,2004999]])
    actual,active=totalcap(base[witnesses],raw[witnesses])
    expected=scalar_cap(base[witnesses],raw[witnesses])
    np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=1e-7)
    zero,_=totalcap(base,base)
    np.testing.assert_array_equal(zero.view(np.uint32),base.view(np.uint32))
    write_json(STUDY/'math-qualification.json',{'status':'passed','completed_utc':now(),
        'fixtures':fixtures,'boundary_and_signed_zero_passed':True,'all_rows_zero_identity_passed':True,
        'raw_overlimit_indices':selected.tolist(),'raw_overlimit_distances':lengths[selected].tolist(),
        'all_overlimit_rows_are_references':True,'scalar_witness_indices':witnesses.tolist(),
        'scalar_witness_max_error':float(abs(actual-expected).max()),'contract_sha256':sha256(STUDY/'contract.json'),
        'seconds':time.monotonic()-started,'new_quality_scores_computed':False,'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
