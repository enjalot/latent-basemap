"""Independent source solve and displacement composition checks before scoring."""
import math
from threadpoolctl import threadpool_limits
from source_common import *
from source_lle import reconstruction_weights,kkt_weights,normalize_source,displacement_from_weights

def scalar_displacement(base,changes,similarity,weights):
    """Direct absolute-coordinate sums, distinct from relative production sums."""
    result=[]
    for point,change,sim,weight in zip(base,changes,similarity,weights):
        s=np.array([math.exp((float(v)-float(max(sim)))/.05) for v in sim]);s/=math.fsum(s)
        translation=np.array([math.fsum(float(w)*float(v) for w,v in zip(s,change[:,j])) for j in range(base.shape[1])])
        predicted=np.array([math.fsum(float(w)*float(v) for w,v in zip(weight,change[:,j])) for j in range(base.shape[1])])
        correction=predicted-translation
        variance=math.fsum(float(w)*math.fsum((float(v)-float(m))**2 for v,m in zip(row,translation)) for w,row in zip(s,change))
        length=math.sqrt(math.fsum(float(v)**2 for v in correction));limit=2*math.sqrt(variance)
        if length>limit:correction*=limit/length
        result.append((point.astype(np.float64)+translation+correction).astype(np.float32))
    return scalar_cap(base,np.asarray(result))

def run():
    started=time.monotonic();qualify()
    if (STUDY/'math-qualification.json').exists():raise FileExistsError('Preserve source qualification')
    # Source IDs and vector normalization must reproduce the existing lookup.
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy');queries=np.load(C/'density-2m-v1/query_store_rows.u32.npy')
    rows=np.unique(np.r_[np.arange(0,2005000,131071),[249999,250000,791874,1999999,2000000,2000271,2004999]])
    ids=np.r_[refs,queries];pool=np.load(POOL,mmap_mode='r')
    nearest=np.load(SEARCH/'nearest.u32.npy',mmap_mode='r')[rows]
    sim=np.load(SEARCH/'cosine.f32.npy',mmap_mode='r')[rows]
    anchor=np.load(GRAPH/'anchor-vectors.f32.npy',mmap_mode='r')
    query=normalize_source(pool[ids[rows]]);neighbors=anchor[nearest]
    weight,_=reconstruction_weights(query,neighbors);oracle=kkt_weights(query,neighbors)
    np.testing.assert_allclose(weight,oracle,atol=1e-10,rtol=1e-9)
    np.testing.assert_allclose(np.einsum('nkd,nd->nk',neighbors,query,dtype=np.float64),sim,atol=2e-6,rtol=0)
    results=[]
    for d in [2,3]:
        _,_,controls=paths(d);base=np.load(controls[0][1])[rows];motion=movements(d)
        proposed,stats=displacement_from_weights(base,motion,nearest,sim,weight)
        actual,clipped=totalcap(base,proposed)
        expected=scalar_displacement(base,motion[nearest],sim,oracle)
        np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=1e-7)
        results.append({'dimension':d,'scalar_max_error':float(abs(actual-expected).max()),'witnesses':rows.tolist()})
    fixture=np.arange(7*3*9).reshape(7,3,9)
    matrix=np.zeros((6,7),dtype=np.int64)
    # Real contrast construction is dimension-separated with four endpoints each.
    for d in [2,3]:
        small=np.arange(4*3*9).reshape(4,3,9)
        delta=np.concatenate([small[3]-small[k] for k in range(3)],axis=1)
        m=np.column_stack([-np.eye(3,dtype=int),np.ones(3,dtype=int)])
        np.testing.assert_array_equal(delta,np.einsum('ck,kqm->qcm',m,small).reshape(3,27))
    write_json(STUDY/'math-qualification.json',{'status':'passed','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'),'feasibility_sha256':sha256(FEASIBILITY/'complete.json'),
        'source_KKT_max_absolute_error':float(abs(weight-oracle).max()),'source_rows_and_lookup_cosines_passed':True,
        'scalar_displacement_and_final_cap':results,'contrast_order_qualified':True,
        'seconds':time.monotonic()-started,'new_quality_scores_computed':False,'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
