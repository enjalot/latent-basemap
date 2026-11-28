"""Frozen training-only P3 prototypes, temperatures and original graph arrays."""
from pathlib import Path
import hashlib
import math
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_assets_v1 import save_array


def ordered_dot64(x,u):
    value=np.zeros(len(x),np.float64)
    for column in range(768):value=value+x[:,column]*u[column]
    return value


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1)
    try:
        scientific=read(checked(spec['scientific']));ds=scientific['dataset'];cached_record=read(spec['source_cache_result']);cached=cached_record['result']
        cache_scientific=read(checked(cached_record['scientific_registration']))
        if cache_scientific['p1_source_identity']!=scientific['source_identity']:raise ValueError('Exact inherited source identity differs')
        roles=cached['roles']['train_A_1000000'];source_binding=cached['canonical']['train_A_1000000']
        if roles['parent']!=scientific['data']['training_role']:raise ValueError('Exact P3 training role differs')
        canonical=np.load(checked(source_binding),mmap_mode='r',allow_pickle=False)
        try:pool=np.array(canonical[:16384],dtype=np.float32,order='C',copy=True)
        finally:canonical._mmap.close()
        ids=np.load(checked(roles['ids']),allow_pickle=False)[:16384]
        if pool.shape!=(16384,768) or len(np.unique(ids))!=16384 or not np.isfinite(pool).all():raise ValueError('Complete fixed finite candidate pool required')
        selected=[];chosen=np.zeros(16384,bool);distance=np.full(16384,np.inf,np.float64);wide=pool.astype(np.float64);log=[];t=time.monotonic()
        next_index=int(np.argmin(ids))
        for step in range(128):
            selected.append(next_index);chosen[next_index]=True
            d=2.-2.*np.clip(ordered_dot64(wide,wide[next_index]),-1.,1.)
            distance=np.minimum(distance,d)
            log.append(dict(step=step,index=next_index,stable_id=int(ids[next_index]),maximum_remaining_distance=float(distance[~chosen].max())))
            eligible=np.flatnonzero(~chosen);best=distance[eligible].max();tied=eligible[distance[eligible]==best];next_index=int(tied[np.argmin(ids[tied])])
            if (step+1)%16==0:write(out/'progress.json',dict(selected_prototypes=step+1,required=128,elapsed_seconds=time.monotonic()-begun))
        prototype_seconds=time.monotonic()-t;indices=np.asarray(selected,np.int64);prototypes=pool[indices].copy();calibration=wide[:1024];t=time.monotonic()
        distances=np.column_stack([2.-2.*np.clip(ordered_dot64(calibration,u),-1.,1.) for u in prototypes.astype(np.float64)])
        temperatures=[];temperature_log=[]
        def entropy(m,log2tau):
            logits=-distances[:,:m]/(2.**log2tau);shifted=logits-logits.max(1,keepdims=True);exponential=np.exp(shifted)
            total=np.zeros(len(exponential),np.float64)
            for j in range(m):total=total+exponential[:,j]
            omega=.95*exponential/total[:,None]+.05/m;values=np.zeros(len(omega),np.float64)
            for j in range(m):values=values-omega[:,j]*np.log(omega[:,j])
            return math.fsum(float(v) for v in values)/len(values)
        for m,target in zip((16,64,128),(8,16,8)):
            lower,upper=-16.,8.;target_entropy=math.log(target);lower_entropy=entropy(m,lower);upper_entropy=entropy(m,upper)
            if not math.isfinite(lower_entropy+upper_entropy) or not lower_entropy<=target_entropy<=upper_entropy:
                raise ValueError(f'Training entropy target unbracketed at level{m}: {lower_entropy},{target_entropy},{upper_entropy}; prospective setup repair needed')
            steps=[]
            for step in range(40):
                middle=(lower+upper)/2.;value=entropy(m,middle);steps.append(dict(step=step,log2tau=middle,entropy=value))
                if value<target_entropy:lower=middle
                else:upper=middle
            midpoint=(lower+upper)/2.;temperature=np.float32(2.**midpoint);temperatures.append(temperature)
            temperature_log.append(dict(level=m,target_perplexity=target,target_entropy=target_entropy,initial_entropy_bracket=[lower_entropy,upper_entropy],steps=steps,
                final_log2_bracket=[lower,upper],midpoint=midpoint,temperature_fp32=float(temperature),exported_temperature_entropy=entropy(m,math.log2(float(temperature)))))
        temperature_seconds=time.monotonic()-t;assets=out/'retained/source';assets.mkdir()
        records=dict(prototypes=save_array(assets/'prototypes.npy',prototypes),prototype_ids=save_array(assets/'prototype-ids.npy',ids[indices]),
            prototype_positions=save_array(assets/'prototype-positions.npy',indices),temperatures=save_array(assets/'temperatures.npy',np.asarray(temperatures,np.float32)),
            candidate_ids=save_array(assets/'candidate-ids.npy',ids),candidate_source=save_array(assets/'candidate-source.npy',pool))
        graph=out/'retained/graph';graph.mkdir();t=time.monotonic();raw_path=spec['original_graph']
        if 'archive' in raw_path:
            from .p1_assets import restore_graph
            destination=out/'scratch/original-fuzzy-edges.npz'
            restore_graph(raw_path['archive']['path'],destination,expected_archive_sha256=raw_path['archive']['sha256'],expected_raw_sha256=raw_path['sha256'],expected_raw_bytes=raw_path['bytes'])
            raw=dict(path=str(destination),sha256=raw_path['sha256'])
        else:raw=raw_path
        with np.load(checked(raw),allow_pickle=False) as archive:
            if int(archive['n_nodes'])!=1000000:raise ValueError('Different graph support')
            left=archive['sources'];right=archive['targets'];weight=archive['weights']
            if len(weight)!=scientific['data']['original_directed_edge_rows'] or weight.dtype!=np.float32 or not np.isfinite(weight).all() or np.any((weight<0)|(weight>1)):
                raise ValueError('Exact original fuzzy edge weights required')
            graph_arrays=dict(left=save_array(graph/'left.npy',left.astype(np.int64)),right=save_array(graph/'right.npy',right.astype(np.int64)),weight=save_array(graph/'weight.npy',weight))
            graph_summary=dict(rows=len(weight),explicit_zero_weights=int(np.count_nonzero(weight==0)),self_edge_rows=int(np.count_nonzero(left==right)),weight_sum_fp64=float(weight.sum(dtype=np.float64)))
        result=dict(dataset=ds,source=records,selection_log=log,temperature_log=temperature_log,
            arithmetic=scientific['source_preparation_arithmetic'],duplicate_selected_vectors=128-len(np.unique(prototypes,axis=0)),
            graph_arrays=graph_arrays,graph_summary=graph_summary,original_graph=raw,source_cache_result=bind(spec['source_cache_result']),canonical_input=source_binding,
            roles=roles,source_identity=scientific['source_identity'],timing=dict(prototype_seconds=prototype_seconds,temperature_seconds=temperature_seconds,graph_seconds=time.monotonic()-t),
            scope='Training-only source preparation; no neural fit, development quality, graph filtering or new relationships.')
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise

if __name__=='__main__':main(sys.argv[1])
