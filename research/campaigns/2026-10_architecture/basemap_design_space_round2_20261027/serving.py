"""Actual FAISS indexes, separately measured codec/search loss and native display bytes."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS,normalized
import sys,time,resource,gc
import numpy as np
REG=ROOT/'registrations/serving-v1.json'
TRUTH={
 'openalex-denseon':BENCH/'truth-4m-public-v1/openalex-denseon/dev/openalex-denseon/dev_queries__ref-heldout/truth.json',
 'jina-fineweb-en':BENCH/'truth-rowwise-v2/fineweb-512k-dev-core/jina-fineweb-en/dev_queries__ref-heldout/truth.json',
 'monet-dino-full':BENCH/'truth-rowwise-v2/dino-full-rowwise-v3-512k-dev-core/monet-dino-full/dev_queries__ref-heldout/truth.json'}
ENDPOINTS=['flat-fp32','flat-sq8','ivf-fp32','ivf-sq8']

def register():
    import faiss
    from experiments.benchmark_20261019 import density_curve_score_v4,metrics,truth
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-serving-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),truths={d:bind(p) for d,p in TRUTH.items()},truth_loader=bind(density_curve_score_v4.__file__),metric=bind(metrics.__file__),faiss_version=faiss.__version__,
      hypothesis='A compact search code plus bitwise unchanged native display may deliver actual serving value. Separate scalar quantization loss from IVF candidate restriction rather than equating75% payload savings with total index savings.',
      roster='Existing shared1024 exposed dev queries, full1M heldout references, all three datasets. PCA32/96 normalized prefixes. Reuse phase1 MONET PCA96 mean/basis and frozen prefix-specific training calibration data where appropriate; for FineWeb/OpenAlex fit96-component covariance PCA on the frozen65,536 training support. Native2 reference cache remains exactly inherited.',
      codecs='FAISS trained per-channel8bit scalar quantizer, a new asymmetric codec distinct from phase1 symmetric int8. Calibrate on training codes only. FlatSQ and IVFSQ share identical SQ ranges; neither normalizes after decoding. Compare each against the same fullFP32 PCA codes.',
      index='Exactly FlatFP32, FlatSQ8, IVFFlatFP32 and IVFSQ8. Shared per-width coarse1024-centroid training,20 iterations, seed2026102796, nprobe32. IVFSQ by_residual=False isolates codec from coarse search. No ANN parameter sweep. Retain IVFSQ index; other serialization byte counts measured in memory.',
      quality='All six budgets15/250/2000 and100/1000/10000. Retrieve16384 for quality to audit complete boundary ties; stableID ordering and fractional map-distance tie credit, source complete fractional cutoff ties. Candidate misses get zero. If a requested budget reaches returned tail tie, validity stops instead of silently truncating. Report zero tails, source-density cohorts, source excess, candidates missed and inverse recovery censored at10k. Eligibility1M; search candidate coverage is separate.',
      latency='128 fixed evenly spaced queries;16 warmup and three timed single-query passes, fourCPUthreads, request4096 candidates for tie-complete B2000. Separately report batched quality cost. No I/O/browser/client/rendering latency claim. Peak jobRSS and per-buildRSS increments, build seconds, serialized index bytes, model/coarse/scales/IDs/native-display bytes.',
      gates='SQ-minusFP32 B15/B250 allowance-.005 separately exact andIVF; IVF-minusexact allowance-.01 atB15/B250. Paired99.5833% family intervals across12 tests per dataset. Useful serving requires measured>=20% complete-bundle byte saving and>=20% p95 latency improvement versusFlatFP32 while passing quality allowances. Tradeoffs still useful if a gate fails. No promotion.',
      qualification='Self IDs/family/source roles verified by shared audit; inherited truth hashes/query/reference identities checked. SQ range equality, serialized reload exact search parity on16queries, flat32/96 ranks compared with canonicalFP64 on4 complete-reference witnesses and report numerical turnovers. Native cache hash rechecked. Same physical reference order everywhere.',
      forecast=dict(projection_cpu_wall_each=1200,index_cpu_wall_each_width=1200,threads=4,host_gib=14,gpu_h=0,cpu_h_upper=15,new_disk_gib=2.2),stopping='One index configuration and two widths per dataset. Invalid completeness/range/role stops endpoint. One bounded new-identity diagnostic for meaningful failure; noopen-ended index sweep.'))
    sources=[__file__,density_curve_score_v4.__file__,truth.__file__,metrics.__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('substrate.py')]
    for ds in DATASETS:
        out=ROOT/'data'/ds/'serving.json';common=dict(card='P5',experiment='BDS-R2-serving-v1',registration=REG,sources=sources)
        enqueue(spec('09-serving-project-'+ds,MODULE+'.serving',['prepare',ds],threads=4,memory=14,seconds=1200,disk=.52,outputs=[out],**common),[dict(path=str(ROOT/'data'/ds/'audit.json'),status='complete')])
        for width in [32,96]:
            enqueue(spec(f'10-serving-index-{ds}-{width}',MODULE+'.serving',['index',ds,str(width)],threads=4,memory=14,seconds=1200,disk=.2,outputs=[ROOT/'scores'/f'serving-{ds}-{width}.json'],**common),[dict(path=str(out),status='complete')])

def prepare(ds):
    from scipy.linalg import eigh
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');source=Source(ds);entry=a['artifacts']['train_2m'];x=normalized(np.load(checked(entry['raw'])));qpos=np.load(checked(a['artifacts']['dev_queries']['roles']))['positions'];meta,t=_load_truth_panel(checked(read(REG)['truths'][ds]).parent)
    qi=source.arrays('dev_queries')[1];ri=source.arrays('ref_heldout')[1];assert meta['query_ids_sha256']==array_sha256(qi.astype(np.int64));assert meta['reference_ids_set_sha256']==array_sha256(np.sort(ri.astype(np.int64)));assert not meta.get('test_query_vectors_opened',False)
    with threadpool_limits(limits=4):
        if ds=='monet-dino-full':
            path=PHASE1/'targets/code-prefix-precision-v1/model96.npz';m=np.load(path);mean,basis=m['mean'],m['basis'];model_origin=bind(path)
        else:
            mean=x.mean(0);center=x-mean;values,basis=eigh(center.T@center/len(x),subset_by_index=[x.shape[1]-96,x.shape[1]-1]);basis=basis[:,::-1].astype(np.float32);model_origin='PCA fit on registered65,536 training support'
        p=folder/'serving-pca.npz';np.savez(p,mean=mean,basis=basis);outputs={}
        for w in [32,96]:
            f=folder/f'serving{w}.f32.npy';mm=np.lib.format.open_memmap(f,mode='w+',dtype=np.float32,shape=(1000000,w));outputs[str(w)]=dict(reference=bind(p))
            tick=time.monotonic()
            for begin in range(0,1000000,8192):
                raw=source.vectors('ref_heldout',slice(begin,min(begin+8192,1000000)),normalize=True);z=(raw-mean)@basis[:,:w];z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-20);mm[begin:begin+len(z)]=z
            mm.flush();del mm
            z=(x-mean)@basis[:,:w];z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-20);q=source.vectors('dev_queries',qpos,normalize=True);q=(q-mean)@basis[:,:w];q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-20)
            zpath=folder/f'serving{w}-training-query.npz';np.savez(zpath,training=z.astype(np.float32),query=q.astype(np.float32),query_positions=qpos)
            outputs[str(w)]=dict(reference=bind(f),training_query=bind(zpath),projection_seconds=time.monotonic()-tick)
    source.close();immutable(folder/'serving.json',dict(status='complete',experiment_id='BDS-R2-serving-v1',registration=bind(REG),artifacts=outputs,model=bind(p),model_origin=model_origin,truth=read(REG)['truths'][ds],native_coordinates=a['native_coordinates'],elapsed_seconds=time.monotonic()-started,completed_utc=now()))

def rss():
    return int(Path('/proc/self/statm').read_text().split()[1])*4096

def quality(D,I,source,positions,meta,t):
    from experiments.benchmark_20261019 import metrics
    ri=source.arrays('ref_heldout')[1];ordered=np.argsort(ri);budgets=np.array([15,250,2000,100,1000,10000]);rec=[];candidate=[];inverse=[];top=[];cut=t['cutoff'][positions]
    for row,qp in enumerate(positions):
        distance=D[row];indices=I[row];assert np.all(indices[:10000]>=0);assert distance[9999]<distance[-1], 'incomplete boundary tie'
        valid=indices>=0;distance=distance[valid];indices=indices[valid];lo,hi=t['offsets'][qp:qp+2];truthids=t['ids'][lo:hi];weights=t['weights'][lo:hi];truthpos=ordered[np.searchsorted(ri[ordered],truthids)];order=np.argsort(indices);where=np.searchsorted(indices[order],truthpos);inside=where<len(indices);lookup=np.minimum(where,len(indices)-1);found=inside & (indices[order[lookup]]==truthpos);rank=np.full(len(truthpos),np.inf);ties=np.ones(len(truthpos));d=distance[order[lookup[found]]];rank[found]=np.searchsorted(distance,d,side='left');ties[found]=np.searchsorted(distance,d,side='right')-rank[found]
        credit=np.clip((budgets[:,None]-rank)/ties,0,1)@weights/15;rec.append(credit);candidate.append(float(weights[found].sum()/15));iv=[]
        for threshold in [.5,.9,1.]:
            low,high=0,10001
            while low+1<high:
                mid=(low+high)//2;mass=float(np.clip((mid-rank)/ties,0,1)@weights/15)
                if mass>=threshold-1e-10:high=mid
                else:low=mid
            iv.append(high)
        inverse.append(iv);stable=np.lexsort((ri[indices],distance))[:15];top.append(indices[stable])
    qraw=source.vectors('dev_queries',positions);excess,receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],qraw,dict(map_top15_reference_positions=np.asarray(top)),cut,'cosine')
    return dict(recall=np.asarray(rec),candidate_truth_mass=np.asarray(candidate),inverse=np.asarray(inverse),top15=np.asarray(top),source_excess=excess),receipt

def index(ds,width):
    import faiss
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019 import metrics
    from experiments.basemap_design_space_20261027.code_learning_screen import interval
    from threadpoolctl import threadpool_limits
    started=time.monotonic();width=int(width);faiss.omp_set_num_threads(4);folder=ROOT/'data'/ds;prep=read(folder/'serving.json');entry=prep['artifacts'][str(width)];codes=np.load(checked(entry['reference']),mmap_mode='r');trainq=np.load(checked(entry['training_query']));train=trainq['training'];q=trainq['query'];qpos=trainq['query_positions'];source=Source(ds);meta,t=_load_truth_panel(checked(prep['truth']).parent)
    a=read(folder/'audit.json');groups=np.load(checked(a['query_components']))[qpos];ri=source.arrays('ref_heldout')[1];result={};arrays={};dest=ROOT/'scores'/f'serving-{ds}-{width}';dest.mkdir(exist_ok=True)
    with threadpool_limits(limits=4):
        tick=time.monotonic();km=faiss.Kmeans(width,1024,niter=20,seed=2026102796,verbose=False);km.train(train);coarse_seconds=time.monotonic()-tick
        sq=faiss.IndexScalarQuantizer(width,faiss.ScalarQuantizer.QT_8bit,faiss.METRIC_L2);sq.train(train);codec=faiss.vector_to_array(sq.sq.trained).copy()
        for endpoint in ENDPOINTS:
            before=rss();tick=time.monotonic()
            if endpoint=='flat-fp32':idx=faiss.IndexFlatL2(width)
            elif endpoint=='flat-sq8':idx=faiss.IndexScalarQuantizer(width,faiss.ScalarQuantizer.QT_8bit,faiss.METRIC_L2);idx.train(train);np.testing.assert_array_equal(faiss.vector_to_array(idx.sq.trained),codec)
            else:
                coarse=faiss.IndexFlatL2(width);coarse.add(km.centroids)
                if endpoint=='ivf-fp32':idx=faiss.IndexIVFFlat(coarse,width,1024,faiss.METRIC_L2)
                else:
                    idx=faiss.IndexIVFScalarQuantizer(coarse,width,1024,faiss.ScalarQuantizer.QT_8bit,faiss.METRIC_L2,False)
                idx.train(train);idx.nprobe=32
                if endpoint=='ivf-sq8':np.testing.assert_array_equal(faiss.vector_to_array(idx.sq.trained),codec)
            for start in range(0,len(codes),16384):idx.add(np.asarray(codes[start:start+16384]))
            build=time.monotonic()-tick;assert idx.ntotal==1000000;after=rss();serialized=faiss.serialize_index(idx);bytecount=len(serialized);reloaded=faiss.deserialize_index(serialized);d1,i1=idx.search(q[:16],64);d2,i2=reloaded.search(q[:16],64);np.testing.assert_array_equal(d1,d2);np.testing.assert_array_equal(i1,i2);del reloaded,serialized
            if endpoint=='ivf-sq8':faiss.write_index(idx,str(dest/'index.faiss'))
            queries=np.linspace(0,len(q)-1,128,dtype=int)
            for j in queries[:16]:idx.search(q[j:j+1],4096)
            lat=[]
            for repeat in range(3):
                for j in queries:
                    tick=time.perf_counter();idx.search(q[j:j+1],4096);lat.append(time.perf_counter()-tick)
            tick=time.monotonic();D,I=idx.search(q,16384);search_seconds=time.monotonic()-tick;scored,receipt=quality(D,I,source,qpos,meta,t);arrays[endpoint]=scored;path=dest/(endpoint+'.npz');np.savez(path,**scored);density=np.digitize(t['cutoff'][qpos],np.quantile(t['cutoff'][qpos],[.25,.5,.75]));r=scored['recall'];iv=scored['inverse']
            result[endpoint]=dict(arrays=bind(path),means=r.mean(0).tolist(),interval=interval(r,groups,.05/12),zero_fraction=(r==0).mean(0).tolist(),zero_interval=interval((r==0).astype(float),groups,.05/12),recall_quantiles=np.quantile(r,[0,.05,.5,.95,1],axis=0).tolist(),candidate_truth_mass=float(scored['candidate_truth_mass'].mean()),inverse=dict(quantiles=np.quantile(iv,[.5,.9,.95,1],axis=0).tolist(),censored_above10000=(iv>10000).mean(0).tolist()),source_excess=metrics._distance_excess_summary(scored['source_excess']),source_read=receipt,
              source_density={str(k):dict(rows=int((density==k).sum()),means=r[density==k].mean(0).tolist(),zero_fraction=(r[density==k]==0).mean(0).tolist()) for k in np.unique(density)},
              latency=dict(query_count=128,repeats=3,threads=4,request_candidates=4096,p50_ms=float(np.quantile(lat,.5)*1000),p95_ms=float(np.quantile(lat,.95)*1000),p99_ms=float(np.quantile(lat,.99)*1000)),
              build_seconds=build,coarse_training_seconds=coarse_seconds if endpoint.startswith('ivf') else 0,quality_batch_seconds=search_seconds,serialized_index_bytes=bytecount,rss_increase_bytes=max(0,after-before),peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
              bundle_bytes=bytecount+ri.nbytes+1000000*8+Path(prep['model']['path']).stat().st_size,native_display_movement=0,exact_reload=True)
            del idx,D,I;gc.collect()
    contrasts={}
    for left,right in [('flat-sq8','flat-fp32'),('ivf-sq8','ivf-fp32'),('ivf-fp32','flat-fp32'),('ivf-sq8','flat-sq8')]:contrasts[left+'--'+right]=interval(arrays[left]['recall']-arrays[right]['recall'],groups,.05/12)
    for b in prep['native_coordinates'].values():checked(b)
    source.close();immutable(ROOT/'scores'/f'serving-{ds}-{width}.json',dict(status='complete',experiment_id='BDS-R2-serving-v1',registration=bind(REG),dataset=ds,width=width,queries=1024,references=1000000,results=result,contrasts=contrasts,retained_index=bind(dest/'index.faiss'),native_cache_bitwise_unchanged=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
