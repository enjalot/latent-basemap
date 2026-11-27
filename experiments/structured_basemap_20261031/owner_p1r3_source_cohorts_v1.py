"""Original P1 R3 source-only cohorts, independent of the GPU fit queue."""
from pathlib import Path
import gc,sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .architecture_truth_v1 import ordered_distances
from .architecture_rank_v1 import validate_architecture_truth
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_assets_v1 import save_array


def quartiles(values,ids):
    values=np.asarray(values,np.float64)
    if not np.isfinite(values).all():raise ValueError('Undefined source cohort statistic retained as failure, never silently dropped')
    order=np.lexsort((ids,values));result=np.empty(len(ids),np.int8);result[order]=(4*np.arange(len(ids))//len(ids)).astype(np.int8);return result


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic();guard=threadpool_limits(1)
    try:
        science=read(checked(spec['scientific']));cache=read(checked(spec['source_cache']))['result'];panels={}
        def array(b,mmap=None):return np.load(checked(b),mmap_mode=mmap,allow_pickle=False)
        for panel in science['data']['panels']:
            name=panel['id'];qr=panel['query_role'];rr=panel['reference_role'];qi=array(cache['roles'][qr]['ids']);qf=array(cache['roles'][qr]['families']);ri=array(cache['roles'][rr]['ids']);rf=array(cache['roles'][rr]['families']);truth=unbundle(science['data']['truth_reuse'][name])
            if len(qi)!=panel['queries'] or len(ri)!=panel['references']:raise ValueError('Original full panel required')
            validate_architecture_truth(truth,qi,ri,15)
            if truth['provenance']['canonical_query']['sha256']!=cache['canonical'][qr]['sha256'] or truth['provenance']['canonical_reference']['sha256']!=cache['canonical'][rr]['sha256']:raise ValueError('Exact original source truth/cache join failed')
            panels[name]=dict(query_ids=qi,query_families=qf,reference_ids=ri,reference_families=rf,cutoff=truth['cutoff'],source_radius_quartile=quartiles(truth['cutoff'],qi),truth=science['data']['truth_reuse'][name],query_role=qr,reference_role=rr)
        # Whole frozen identity universe only; no protected feature/outcome read.
        wanted=np.unique(np.concatenate([p['query_families'] for p in panels.values()]));counts=np.zeros(len(wanted),np.uint64);closure=read(checked(science['source']['family_closure']));components=array(closure['components'],'r')
        for first in range(0,len(components),1000000):
            chunk=np.asarray(components[first:first+1000000]);pos=np.searchsorted(wanted,chunk);valid=pos<len(wanted);selected=pos[valid];hit=selected[wanted[selected]==chunk[valid]];np.add.at(counts,hit,1)
        component_rows=len(components);components._mmap.close();del components;gc.collect()
        result={}
        for name,p in panels.items():
            folder=out/'retained'/name;folder.mkdir();sizes=counts[np.searchsorted(wanted,p['query_families'])]
            if not np.all(sizes>0):raise ValueError('Query identity family missing from full frozen closure')
            bins=np.select([sizes==1,(sizes>=2)&(sizes<=4),(sizes>=5)&(sizes<=16),sizes>=17],[0,1,2,3],default=-1).astype(np.int8)
            result[name]=dict(arrays={k:save_array(folder/(k+'.npy'),v) for k,v in dict(query_ids=p['query_ids'],query_families=p['query_families'],source_radius=p['cutoff'],source_radius_quartile=p['source_radius_quartile'],full_family_size=sizes,family_size_bin=bins).items()},truth=p['truth'],source_query=cache['canonical'][p['query_role']],source_reference=cache['canonical'][p['reference_role']],family_cohort_counts=[dict(bin=i,label=label,queries=int((bins==i).sum()),distinct_query_families=int(len(np.unique(p['query_families'][bins==i]))),supported=len(np.unique(p['query_families'][bins==i]))>=30) for i,label in enumerate(('singleton1','small2to4','medium5to16','large17plus'))])
        source=array(science['source']['training_canonical'],'r');train_ids=array(cache['roles']['train_A_1000000']['ids']);train_families=array(cache['roles']['train_A_1000000']['families']);p=panels['clean'];query=array(cache['canonical'][p['query_role']]);support=np.lib.format.open_memmap(out/'scratch/support-partial.npy',mode='w+',dtype=np.float64,shape=(len(query),));support[:]=np.nan;support.flush()
        for row in range(len(query)):
            if time.monotonic()-start>spec['seconds']-25:raise TimeoutError('Finite source-cohort task bound reached; partial progress retained, no family rejection')
            d=ordered_distances(query[row:row+1],source)[0];legal=(train_ids!=p['query_ids'][row])&(train_families!=p['query_families'][row]);support[row]=np.min(d[legal])
            if not np.isfinite(support[row]):raise ValueError('No finite legal support row')
            if (row+1)%64==0:
                support.flush();write(out/'progress.json',dict(completed_queries=row+1,required_queries=len(query),elapsed_seconds=time.monotonic()-start,partial_support_path=str(out/'scratch/support-partial.npy'),scientific=spec['scientific'],source_cache=spec['source_cache'],scope='Source-only full1M training support distance; no candidate outputs. Completed prefix is durably retained for a separately bounded continuation if interrupted.'))
        source._mmap.close();result['clean']['arrays']['nearest_legal_training_distance_squared']=save_array(out/'retained/clean/nearest-legal-training-distance-squared.npy',support);result['clean']['arrays']['support_distance_quartile']=save_array(out/'retained/clean/support-distance-quartile.npy',quartiles(support,p['query_ids']))
        write(out/'result.json',dict(status='complete',result=dict(panels=result,scientific=spec['scientific'],source_cache=spec['source_cache'],family_closure=science['source']['family_closure'],full_identity_universe_rows=component_rows,scope='Original clean2048 and fitted512 source15 radius and complete-universe family-size cohorts; clean2048 exact nearest legal training1M support distances. Source-only before candidate geometry. Stable(distance,ID)quartiles; no merged/removed small cohorts. Actual final router boundary/leaf cohorts remain later consumers.',protected_outcomes_opened=False),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
