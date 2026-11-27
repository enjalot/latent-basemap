"""H33 native-chart locality targets at fixed support, routing and insertion."""
from .common import *
from . import local_affine_v2 as context_parent,locality_target_kernel as kernel
from experiments.benchmark_20261019 import truth
import numpy as np
import time,sys

teacher=context_parent.teacher
REG=ROOT/'registrations/hierarchy-locality-target-v1.json'
QUAL=ROOT/'reports/hierarchy-locality-target-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-locality-target-enrollment-v1.json'
EXPERIMENT='UC-B2-H33-locality-target-v1'
MODELS=('fixed64','radius64')
POPULATIONS=context_parent.POPULATIONS


def directory(ds):return ROOT/'hierarchy'/ds/'locality-target-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def context(ds,load_source=False):
    r=registry();old=context_parent.context(ds,load_source)
    return (r,r['inputs'][ds],directory(ds),*old[3:])


def unresolved(out,name,reason):
    immutable(out/name,dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason=reason,completed_utc=now()))


def degrees(distances,radius):return np.clip((distances<=radius[:,None]).sum(1),15,64).astype(np.uint8)


def qualify():
    from scipy import sparse
    r=registry();start=time.monotonic();rng=np.random.default_rng(301033);records=[]
    for b in r['inherited_qualifications']:assert read(checked(b))['status']=='passed'
    for kind in ('random','duplicates','identical_nonzero'):
        x=rng.normal(size=(1024,23)).astype(np.float32)
        if kind=='duplicates':x[:72]=x[0]
        if kind=='identical_nonzero':x[:]=0;x[:,0]=1
        ids=rng.permutation(np.arange(len(x),dtype=np.int64)*17+3);ix=np.arange(65)
        nn,dd=kernel.nearest64(x[ix],x,ids[ix],ids)
        old,dist=teacher.geometry.nearest(x[ix],x,ids[ix],ids,k=64)
        assert np.array_equal(nn,old) and np.array_equal(dd,dist) and not np.any(ids[nn]==ids[ix,None])
        for rows in (np.array([0]),np.arange(64,-1,-1),np.r_[32:64,0:32,0]):
            a,b=kernel.nearest64(x[ix[rows]],x,ids[ix[rows]],ids)
            assert np.array_equal(a,nn[rows]) and np.array_equal(b,dd[rows])
        records.append(dict(kind=kind,fullsort_stable_id_ties_exact=True,self_excluded=True,canonical_requests_exact=True))
    x=rng.normal(size=(256,23)).astype(np.float32);ids=np.arange(len(x),dtype=np.int64);nn,dd=kernel.nearest64(x,x,ids,ids)
    umap,module=kernel.native_modules()
    for count in (15,64):
        ni,di=nn[:,:count],dd[:,:count];degree=np.full(len(x),count,np.uint8);ki,kd=kernel.adapted(ni,di)
        custom,ss,rr=kernel.fuzzy_graph(ni,di,degree)
        standard,s0,r0,_=module.fuzzy_simplicial_set(x,count+1,np.random.RandomState(42),'cosine',knn_indices=ki,knn_dists=kd,return_dists=False)
        assert kernel.sparse_identity(custom)==kernel.sparse_identity(standard)
        assert np.array_equal(ss,s0) and np.array_equal(rr,r0)
        a,ai,ar=kernel.fit_layout(x,ni,di,degree,False,epochs=12)
        b,bi,br=kernel.fit_layout(x,ni,di,degree,True,epochs=12)
        assert np.array_equal(a,b) and np.array_equal(ai,bi)
        records.append(dict(uniform_degree=count,standard_fuzzy_graph_exact=True,standard_native_optimizer_coordinates_and_initialization_exact=True))
    radius=dd[np.arange(len(x)),np.arange(len(x))%50+14]
    degree=degrees(dd,radius);assert np.array_equal(degree,np.arange(len(x))%50+15)
    graph,ss,rr=kernel.fuzzy_graph(nn,dd,degree);assert graph.shape==(len(x),len(x)) and (np.asarray(graph.getnnz(axis=1))>=15).all()
    # Independent explicit directed weights using the production grouped sigmas/rhos.
    row=[];col=[];vals=[]
    for i in range(len(x)):
        for j in range(int(degree[i])):
            distance=float(dd[i,j])-float(rr[i]);w=1. if distance<=0 or ss[i]==0 else np.exp(-distance/float(ss[i]))
            row.append(i);col.append(int(nn[i,j]));vals.append(w)
    directed=sparse.coo_matrix((np.array(vals,np.float32),(row,col)),shape=graph.shape).tocsr();oracle=directed+directed.T-directed.multiply(directed.T)
    difference=(graph-oracle).data
    assert not len(difference) or np.abs(difference).max()<3e-7
    immutable(QUAL,dict(status='passed',registration=bind(REG),checks=records,variable_degree_explicit_weight_oracle_tolerance=3e-7,
        bounded_radius_degree_rule_exact=True,scope='Implementation qualification on synthetic inputs; uniform graph controls reproduce standard pinned UMAP exactly.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def run(ds):
    from . import locality_target_evaluate as evaluation
    from experiments.benchmark_20261019.methods import umap_source_identity
    from threadpoolctl import threadpool_limits
    start=time.monotonic();r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status']!='passed':unresolved(out,'run-attempt.json','Numerical qualification did not pass');return
    r,inp,out,pre,state,role,rp,cohort,q,pos,source,support,x,oldlayout=context(ds,True)
    kernel.native_modules();assert umap_source_identity()==r['native_source_identity']
    owner=state['training_owner'];g15=np.load(checked(inp['graph_arrays']));ids=np.asarray(support.ids,np.int64)
    layouts={m:np.empty((len(x),3),np.float32) for m in MODELS}
    counts=np.bincount(owner,minlength=16);labels=sorted(range(16),key=lambda i:(-int(counts[i]),i));records=[];target_records=[];targets={};graph_seconds=fit_seconds=0.
    for step,label in enumerate(labels):
        tick=time.monotonic();rows=np.flatnonzero(owner==label);xx=np.ascontiguousarray(x[rows]);ii=ids[rows]
        a,b=kernel.nearest64(xx,xx,ii,ii)
        assert np.array_equal(rows[a[:,:15]],g15['indices'][rows]) and np.array_equal(b[:,:15],g15['distances'][rows])
        witnesses=np.array([0,len(rows)-1]);wn,wd=teacher.geometry.nearest(xx[witnesses],xx,ii[witnesses],ii,k=64)
        assert np.array_equal(a[witnesses],wn) and np.array_equal(b[witnesses],wd)
        old=rows[rows<65536];_,old_distance=teacher.fast.nearest(xx,x[old],ii,ids[old]);radius=old_distance[:,-1];degree=degrees(b,radius)
        gs=time.monotonic()-tick;graph_seconds+=gs;targets[label]=(rows,a,b,degree)
        record=dict(owner=int(label),rows=len(rows),old_anchor_rows=len(old),source_indices_sha256=truth.array_sha256(a),source_distances_sha256=truth.array_sha256(b),
            radius_sha256=truth.array_sha256(radius),degree_sha256=truth.array_sha256(degree),degree_histogram=np.bincount(degree,minlength=65).tolist(),
            radius_quantiles=np.quantile(radius,[0,.1,.5,.9,.99,1]).tolist(),fixed15_radius_quantiles=np.quantile(b[:,14],[0,.1,.5,.9,.99,1]).tolist(),
            fixed64_radius_quantiles=np.quantile(b[:,-1],[0,.1,.5,.9,.99,1]).tolist(),
            bounded_target_radius_quantiles=np.quantile(b[np.arange(len(rows)),degree-1],[0,.1,.5,.9,.99,1]).tolist(),
            zero_old_radius_rows=int(np.sum(radius==0)),
            fixed15_to_old_radius_quantiles=(np.quantile(b[radius>0,14]/radius[radius>0],[0,.1,.5,.9,.99,1]).tolist() if np.any(radius>0) else None),
            fixed64_to_old_radius_quantiles=(np.quantile(b[radius>0,-1]/radius[radius>0],[0,.1,.5,.9,.99,1]).tolist() if np.any(radius>0) else None),
            cap_rows=int(np.sum(b[:,-1]<=radius)),floor_rows=int(np.sum((b<=radius[:,None]).sum(1)<15)),
            first15_graph_exact=True,fullsort_witness_rows=rows[witnesses].tolist(),witness_indices=rows[a[witnesses]].tolist(),
            witness_distances=b[witnesses].tolist(),witness_old_radius=radius[witnesses].tolist(),graph_seconds=gs)
        target_records.append(record)
        if step==0:
            forecast=4*gs*15+1800;remaining=3600-(time.monotonic()-start)
            immutable(out/'graph-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),largest_leaf=label,
                pilot_rows=len(rows),pilot_seconds=gs,forecast_remaining_seconds=forecast,available_seconds=remaining,
                formula='4*largest-leaf source64 and old-radius construction seconds*15remaining leaves+1800fit/projection/scoring reserve',created_utc=now()))
            if forecast>=remaining:source.close();unresolved(out,'run-attempt.json','Registered target construction cost gate before any native fit');return
    immutable(out/'targets.json',dict(status='complete',registration=bind(REG),dataset=ds,windows=target_records,
        all_source_neighborhoods_radii_and_degrees_frozen_before_first_native_fit=True,graph_seconds=graph_seconds,completed_utc=now()))
    for step,label in enumerate(labels):
        tick=time.monotonic();rows,a,b,degree=targets[label];xx=np.ascontiguousarray(x[rows]);native=[]
        for model in MODELS:
            deg=np.full(len(rows),64,np.uint8) if model=='fixed64' else degree
            with threadpool_limits(limits=2):z,init,receipt=kernel.fit_layout(xx,a,b,deg,model=='radius64')
            expected=np.load(checked(inp['initializations'][str(label)]));assert np.array_equal(init,expected)
            layouts[model][rows]=z;fit_seconds+=receipt['fit_seconds'];native.append(dict(model=model,receipt=receipt,exact_initialization=inp['initializations'][str(label)]))
        records.append(dict(owner=int(label),rows=len(rows),native=native))
        write(out/'fit-live.json',dict(status='running',completed_windows=len(records),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
        if step==0:
            elapsed=time.monotonic()-tick;forecast=4*elapsed*15+1200;remaining=3600-(time.monotonic()-start)
            immutable(out/'fit-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),largest_leaf=label,
                pilot_rows=len(rows),pilot_two_fit_seconds=elapsed,forecast_remaining_seconds=forecast,available_seconds=remaining,
                formula='4*largest-leaf two native-fit seconds*15remaining leaves+1200projection/scoring reserve; pilot fits retained in final maps.',created_utc=now()))
            if forecast>=remaining:
                partial=out/'partial-first-leaf.npz';np.savez_compressed(partial,training_positions=rows,
                    **{m+'_coordinates':layouts[m][rows] for m in MODELS})
                immutable(out/'partial-fit.json',dict(status='resource_limited',registration=bind(REG),completed_windows=records,arrays=bind(partial),reason='First largest-leaf full-work gate'));source.close();unresolved(out,'run-attempt.json','Registered native graph/fit cost gate');return
    arrays={m+'_coordinates':layouts[m] for m in MODELS}
    path=out/'native-atlas.npz';np.savez_compressed(path,**arrays)
    immutable(out/'fit.json',dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(path),windows=records,
        source_support=inp['prepare'],targets=bind(out/'targets.json'),source_identity=umap_source_identity(),old_initializations_exact=True,
        reused_initializations=inp['initializations'],graph_seconds=graph_seconds,fit_seconds=fit_seconds,
        graph_storage='Complete64-neighbor indices/distances and variable-degree fuzzy graphs were constructed in bounded RAM. Full hashes, degree/radius/weight/connectivity profiles and full-sort witnesses retained; no complete new graph archive claimed.',completed_utc=now()))
    qx=q['vectors'][pos];qi=np.asarray(role['query_ids'],np.int64);qo=rp['query_owner']
    def request(v,point_ids,owners):
        nn,dd=teacher.base.local_search(x,v,ids,point_ids,owner,owners)
        return {m:teacher.kernel.place(layouts[m],nn,dd,owners,state['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.)[0] for m in MODELS}
    nn,dd=teacher.base.local_search(x,qx,ids,qi,owner,qo)
    old_queries,_=teacher.kernel.place(oldlayout,nn,dd,qo,state['negative_candidates'],r['kernel']['a'],r['kernel']['b'],0.)
    with np.load(checked(inp['teacher_arrays'])) as old:assert np.array_equal(old_queries,old['queries_dense'])
    queries=request(qx,qi,qo);sibling=request(qx,qi,qo^1)
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        zz=request(qx[ix],qi[ix],qo[ix]);assert all(np.array_equal(zz[m],queries[m][ix]) for m in MODELS)
    bulk=np.tile(np.arange(4096,5120),16);times=[]
    for _ in range(2):
        tick=time.monotonic();zz=request(qx[bulk],qi[bulk],qo[bulk]);times.append(time.monotonic()-tick)
        assert all(np.array_equal(zz[m],queries[m][bulk]) for m in MODELS)
    oldio=read(checked(inp['teacher_projection']))['source_read_seconds'];forecast=4*times[-1]*4000000/len(bulk)+2*oldio+600
    remaining=3600-(time.monotonic()-start)
    immutable(out/'projection-cost.json',dict(status='admitted' if forecast<remaining else 'resource_limited',registration=bind(REG),
        warm_seconds=times[-1],forecast_remaining_seconds=forecast,available_seconds=remaining,
        formula='4*warm16384both-arrival-functions*4M/16384+2*old4MsourceIO+600dependentCPUscore reserve',created_utc=now()))
    if forecast>=remaining:source.close();unresolved(out,'run-attempt.json','Registered projection cost gate after valid native fits');return
    ref=source.role('reference_clean',4000000);assert np.array_equal(ref.ids,role['reference_ids'])
    coords={m:np.empty((4000000,3),np.float32) for m in MODELS};load_s=placement_s=0.;digest=hashlib.sha256();prefix={}
    for lower,upper in ((0,1000000),(1000000,4000000)):
        segment=np.arange(lower,upper);order=segment[np.argsort(ref.rows[segment],kind='stable')]
        for begin in range(0,len(order),20000):
            ix=order[begin:begin+20000];tick=time.monotonic();v=ref[ix];load_s+=time.monotonic()-tick;digest.update(ix.tobytes());digest.update(v.tobytes());tick=time.monotonic()
            z=request(v,ref.ids[ix],rp['reference_owner'][ix]);placement_s+=time.monotonic()-tick
            for m in MODELS:coords[m][ix]=z[m]
            if begin%200000==0:write(out/'projection-live.json',dict(status='running',rows=lower+begin+len(ix),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
        if upper==1000000:prefix={m:teacher.atlas.sha_bytes(coords[m][:1000000]) for m in MODELS}
    assert all(teacher.atlas.sha_bytes(coords[m][:1000000])==prefix[m] for m in MODELS)
    ix=np.array([0,999999,1000000,3999999,0]);z=request(ref[ix],ref.ids[ix],rp['reference_owner'][ix])
    assert all(np.array_equal(z[m],coords[m][ix]) for m in MODELS)
    retained={**{'queries_'+m:queries[m] for m in MODELS},**{'queries_'+m+'_sibling':sibling[m] for m in MODELS}}
    frames={}
    root=np.c_[state['root_training'][:65536],np.zeros(65536,np.float32)]
    for m in MODELS:
        _,frames[m]=teacher.geometry.align_charts(layouts[m][:65536],root,owner[:65536])
        retained.update({m+'_alignment_'+k:v for k,v in frames[m].items()})
    p=out/'queries-and-frames.npz';np.savez_compressed(p,**retained)
    projection=out/'projection.json';immutable(projection,dict(status='complete',registration=bind(REG),dataset=ds,arrays=bind(p),fit=bind(out/'fit.json'),
        reference_coordinates_retained=False,coordinate_hashes={m:teacher.atlas.sha_bytes(coords[m]) for m in MODELS},first1m_hashes=prefix,
        first1m_unchanged_after_additional3m=True,canonical_query_and_boundary_requests_exact=True,old_teacher_queries_exact=True,
        source_stream_sha256=digest.hexdigest(),source_read_seconds=load_s,placement_seconds=placement_s,
        source_pca_verified_rows=source.verified_rows,scope='Native fits and query/frame arrays retained;1M/4M reference arrays were ordinary RAM only. Density comparisons share exact prefix coordinates.',completed_utc=now()))
    done=[]
    for population in POPULATIONS:
        n=1000000 if population=='1000000' else 4000000
        for model in MODELS:done.append(evaluation.score_arrays(ds,population,model,queries[model],coords[model][:n],bind(projection),3600,start))
    immutable(out/'run-attempt.json',dict(status='complete',scientific_status='complete' if all(done) else 'partial',registration=bind(REG),
        full_gpu_lease_includes_dependent_cpu_fit_and_scoring=True,reason=None if all(done) else 'One or more original score gates resource limited',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
