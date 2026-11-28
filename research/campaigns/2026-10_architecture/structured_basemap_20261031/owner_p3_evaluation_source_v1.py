"""Freeze original P3 cosine-truth panels and exact Philox near/far witnesses."""
from pathlib import Path
import sys,time,traceback
from .durable_common import bind,checked,read,write


def prepare(spec,out,np,torch):
    from .owner_r4_assets_v1 import save_array
    from .owner_r4_truth_v1 import bundle
    from .architecture_rank_v1 import validate_architecture_truth,truth_identity
    from experiments.benchmark_20261019.truth import array_sha256
    from .philox_events_v1 import philox4x32
    science=read(checked(spec['scientific']));producer=read(checked(spec['source_result']))['result'];cache=read(checked(producer['source_cache_result']))['result'];pack_meta=read(checked(science['data']['evaluation_pack']));original=read(checked(science['data']['truth']));folder=Path(science['data']['truth']['path']).parent
    if pack_meta['roles']!=science['data']['roles_manifest'] or original['metric']!='cosine' or original['distance_arithmetic']!=science['data']['truth_distance_arithmetic']:raise ValueError('Original P3 source truth identity differs')
    pack=np.load(checked(pack_meta['queries']),allow_pickle=False);ids=pack['ids'].astype(np.int64);families=pack['families'].astype(np.int64);vectors=pack['vectors']
    if array_sha256(ids)!=original['query_ids_sha256']:raise ValueError('Original complete evaluation-pack ID order differs')
    arrays={}
    for filename,key in [('offsets.i64.npy','offsets'),('ids.i64.npy','ids'),('weights.f64.npy','weights'),('eligible-counts.i64.npy','eligible_counts'),('source-cutoff.f32.npy','cutoff')]:
        arrays[key]=np.load(checked(dict(path=str(folder/filename),sha256=original['files_sha256'][filename])),allow_pickle=False)
    ref=cache['roles']['reference_clean'];ri=np.load(checked(ref['ids']),allow_pickle=False).astype(np.int64);rf=np.load(checked(ref['families']),allow_pickle=False).astype(np.int64)
    if len(ri)!=1000000 or array_sha256(ri)!=original['reference_ids_sha256']:raise ValueError('Original complete clean1M reference order differs')
    known=np.load(checked(cache['canonical']['dev']),allow_pickle=False);known_ids=np.load(checked(cache['roles']['dev']['ids']),allow_pickle=False)
    if not np.array_equal(vectors[:len(known)].view(np.uint32),known.view(np.uint32)) or not np.array_equal(ids[:len(known)],known_ids):raise ValueError('Original evaluation vectors differ from qualified source cache')
    source_roles={'reference':dict(ids=ref['ids'],families=ref['families'],canonical_parent=cache['canonical']['reference_clean'],rows=1000000,source_role=ref['parent'])};panels={};key=(271030,{'openalex':0,'monet':1}[science['dataset']]);reference_order=np.argsort(ri,kind='stable');sorted_ids=ri[reference_order]
    for name,(first,last) in [('dev',(0,4096)),('calibration',(5632,5760))]:
        positions=np.arange(first,last);qi=ids[positions];qf=families[positions];n=len(qi)
        if np.intersect1d(qf,rf).size:raise ValueError('Original P3 clean-reference family disjointness differs')
        role=dict(ids=save_array(out/'retained'/f'{name}-ids.npy',qi),families=save_array(out/'retained'/f'{name}-families.npy',qf),canonical_parent=save_array(out/'retained'/f'{name}-canonical.npy',np.array(vectors[positions],np.float32,copy=True)),evaluation_pack_positions=save_array(out/'retained'/f'{name}-positions.npy',positions),rows=n);source_roles[name]=role
        offsets=[0];near=[];weights=[]
        for row in positions:
            lo,hi=arrays['offsets'][row:row+2];near.append(arrays['ids'][lo:hi]);weights.append(arrays['weights'][lo:hi]);offsets.append(offsets[-1]+int(hi-lo))
        truth={k:v for k,v in original.items() if k!='files_sha256'};truth.update(offsets=np.asarray(offsets,np.int64),ids=np.concatenate(near),weights=np.concatenate(weights),eligible_counts=arrays['eligible_counts'][positions],cutoff=arrays['cutoff'][positions],query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),reference_ids_ordered_sha256=array_sha256(ri),query_families_sha256=array_sha256(qf),reference_families_sha256=array_sha256(rf),scope='current_reference',original_truth_binding=science['data']['truth'],provenance=dict(evaluation_pack=science['data']['evaluation_pack'],positions=[first,last],reference_cache=producer['source_cache_result']))
        validate_architecture_truth(truth,qi,ri,15);truth['rank_truth_identity']=truth_identity(truth);dest=out/'retained'/f'{name}-truth.json';write(dest,bundle(dest.with_suffix('.npz'),truth))
        # Original stream3: increment the same rejection word for integer and ID rejection.
        counters=torch.zeros((n*15,4),dtype=torch.int64);counters[:,0]=torch.as_tensor(np.repeat(positions,15));counters[:,1]=torch.arange(15).repeat(n);counters[:,2]=3;pending=np.arange(n*15);far=np.empty(n*15,np.int64);attempts=np.zeros(n*15,np.int64);limit=(1<<32)-((1<<32)%len(ri));excluded=[set(v.tolist())|{int(qi[i])} for i,v in enumerate(near)]
        for retry in range(10000):
            if not len(pending):break
            selected=torch.as_tensor(pending);counter=counters[selected].clone();counter[:,3]=retry;words=philox4x32(counter,key)[:,0].numpy();candidates=(words%len(ri)).astype(np.int64);accepted=(words<limit)
            accepted &= np.fromiter((int(ri[p]) not in excluded[int(i)//15] for i,p in zip(pending,candidates)),dtype=bool,count=len(pending));far[pending[accepted]]=ri[candidates[accepted]];attempts[pending]+=1;pending=pending[~accepted]
        if len(pending):raise RuntimeError('Frozen P3 far-pair rejection guard exhausted')
        far=far.reshape(n,15);normalized=np.concatenate([w/np.sum(w,dtype=np.float64) for w in weights]);near_positions=reference_order[np.searchsorted(sorted_ids,truth['ids'])];far_positions=reference_order[np.searchsorted(sorted_ids,far)]
        if not np.array_equal(ri[near_positions],truth['ids']) or not np.array_equal(ri[far_positions],far):raise ValueError('Pair reference identity missing')
        pairs={k:save_array(out/'retained'/f'{name}-pairs-{k}.npy',v) for k,v in dict(offsets=truth['offsets'],near_ids=truth['ids'],near_normalized_weights=normalized,near_reference_positions=near_positions,far_ids=far,far_reference_positions=far_positions,rejection_attempts=attempts.reshape(n,15)).items()}
        panels[name]=dict(truth=bind(dest),pairs=pairs,queries=n,references=1000000,query_role=name,reference_role='reference',pair_arithmetic='Allpositive-mass originalsource15 IDs, normalizedFP64weights.15withreplacement far draws; Philox(271030,dataset), counter(originalevaluationpackposition,eventindex,3,rejectionindex), bothinteger/excludedIDrejections increment samecounter. Repeatedaccepted far IDs retained.',source_density_cutoff=save_array(out/'retained'/f'{name}-source-density-cutoff.npy',truth['cutoff']))
    pack.close();return dict(dataset=science['dataset'],roles=source_roles,panels=panels,scientific=spec['scientific'],source=spec['source_result'],canonical_reference_reuse=producer['source_cache_result'],scope='Original exposeddev4096/cal128 andfirstclean1M, original completeFP32cosine truth and before-outcome near/far witnesses. No candidatequality, no source search, no protected roles, no L2truth substitution.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=prepare(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
