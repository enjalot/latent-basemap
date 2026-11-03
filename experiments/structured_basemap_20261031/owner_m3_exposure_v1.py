"""Original accepted/attempted M3 exposure, including both saved endpoints."""
from pathlib import Path
import gc
import math
import sys
import time
import traceback
from .durable_common import bind,checked,read,write
from .owner_m3_final_projection_v1 import completed


def run(spec,out,np):
    from .owner_m3_profiles_v1 import description
    source=read(checked(spec['source_result']))['result']['datasets'][spec['dataset']]
    def array(binding):return np.load(checked(binding),mmap_mode='r',allow_pickle=False)
    weight=array(source['graph_arrays']['weight'])
    degree=array(source['positive_endpoint_degree'])
    families=array(source['roles']['families'])
    records={}
    try:
        positive=degree>0
        if len(weight)!=source['graph_rows'] or int(positive.sum())!=source['positive_incident_rows']:
            raise ValueError('Original positive graph population differs')
        total_weight=math.fsum(float(weight[first:first+1000000].sum(dtype=np.float64)) for first in range(0,len(weight),1000000))
        if not math.isclose(total_weight,source['graph_weight_sum_fp64'],rel_tol=1e-12,abs_tol=1e-8):
            raise ValueError('Original directed-weight denominator differs')
        for arm,producer in spec['fits'].items():
            fit,fit_binding=completed(**producer)
            if not fit['training_complete'] or fit['dataset']!=spec['dataset'] or fit['arm']!=arm:
                raise ValueError('Original completed fit required')
            endpoints={}
            for step in ('50000',str(fit['successful_updates'])):
                exposure=read(checked(fit['exports'][step]['exposure']))
                outcomes={}
                for label,prefix in [('accepted',''),('attempted','attempted_')]:
                    arrays={key:array(exposure['arrays'][prefix+key]) for key in ('edge_counts','positive_counts','negative_counts')}
                    try:
                        edges,pos,neg=(arrays[key] for key in ('edge_counts','positive_counts','negative_counts'))
                        if len(edges)!=len(weight) or pos.shape!=degree.shape or neg.shape!=degree.shape:
                            raise ValueError('Original exposure population lengths differ')
                        pairs=int(edges.sum(dtype=np.uint64));positive_occurrences=int(pos.sum(dtype=np.uint64));negative_occurrences=int(neg.sum(dtype=np.uint64))
                        if positive_occurrences!=2*pairs or negative_occurrences%2:
                            raise ValueError('Accepted/attempted pair endpoint accounting differs')
                        covered_weight=math.fsum(float(weight[first:first+1000000][edges[first:first+1000000]>0].sum(dtype=np.float64)) for first in range(0,len(weight),1000000))
                        row_fraction=int(np.count_nonzero((pos>0)&positive))/source['positive_incident_rows']
                        weight_fraction=covered_weight/total_weight
                        seen={'positive':pos>0,'negative':neg>0,'union':(pos>0)|(neg>0)}
                        outcomes[label]=dict(positive_pairs=pairs,negative_pairs=negative_occurrences//2,
                            positive_endpoint_occurrences=positive_occurrences,negative_endpoint_occurrences=negative_occurrences,
                            distinct_directed_positive_edges=int(np.count_nonzero(edges)),
                            total_directed_edges=len(edges),total_directed_weight=total_weight,covered_directed_weight=covered_weight,
                            positive_incident_rows=source['positive_incident_rows'],positive_row_fraction=row_fraction,
                            directed_weight_fraction=weight_fraction,
                            rows={k:int(v.sum()) for k,v in seen.items()},
                            families={k:int(len(np.unique(families[v]))) for k,v in seen.items()},
                            positive_endpoint_frequency=description(pos.astype(np.float64),np),
                            negative_endpoint_frequency=description(neg.astype(np.float64),np),
                            original_95pct_positive_row_floor=row_fraction>=.95,
                            original_95pct_directed_weight_floor=weight_fraction>=.95)
                    finally:
                        for value in arrays.values():value._mmap.close()
                    gc.collect()
                endpoints[step]=dict(exposure=fit['exports'][step]['exposure'],successful_updates=exposure['successful_updates'],
                    attempted_updates=exposure['attempted_updates'],skips=exposure['skips'],outcomes=outcomes)
            history=read(checked(fit['history']))
            if not history['records'] or history['records'][-1]['event']['successful']!=fit['successful_updates']:
                raise ValueError('Original final bounded history missing')
            records[arm]=dict(fit=fit_binding,endpoints=endpoints,history=fit['history'],
                history_records=len(history['records']),refreshes=fit['refreshes'],
                successful_updates=fit['successful_updates'],attempted_updates=fit['attempted_updates'],skipped_updates=fit['skipped_updates'],
                final_accepted_exposure_pass=all(endpoints[str(fit['successful_updates'])]['outcomes']['accepted'][key]
                    for key in ('original_95pct_positive_row_floor','original_95pct_directed_weight_floor')))
            write(out/'progress.json',dict(completed=list(records),records=records))
    finally:
        for value in (weight,degree,families):value._mmap.close()
    return dict(dataset=spec['dataset'],source=spec['source_result'],records=records,
        all_original_final_accepted_exposure_floors=all(v['final_accepted_exposure_pass'] for v in records.values()),
        scope='Exact original positive graph rows and directed fuzzy weights; accepted and attempted counts remain distinct, 50000/final exports separate. Negative events do not satisfy the positive exposure floor. An underexposed fit remains an exposure limitation, not a family rejection.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec);result=run(spec,out,np)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
