"""Exact fractional map-top15 support for P3 severity; dense cases never truncated."""
from pathlib import Path
import gc,math,sys,time,traceback
from .durable_common import bind,checked,read,write


def prepare(spec,out,np,torch):
    from scipy.spatial import cKDTree
    from .architecture_rank_v1 import _expanded_radius
    from .owner_r4_profiles_v1 import unbundle
    from .owner_r4_assets_v1 import save_array
    from experiments.benchmark_20261019.metrics import _map_distance
    scores=read(spec['profiles_result'])['result'];data=read(checked(spec['evaluation_source']))['result'];ri=np.load(checked(data['roles']['reference']['ids']));rf=np.load(checked(data['roles']['reference']['families']));records={};timings={}
    for name,d in scores['profiles'].items():
        start=time.monotonic();profile=unbundle(d['profile']);a,b=d['columns'];mm=np.load(checked(d['reference_state']),mmap_mode='r');r=np.array(mm[:,a:b],dtype=np.float64,copy=True);mm._mmap.close();mm=np.load(checked(d['query_state']),mmap_mode='r');q=np.array(mm[:,a:b],dtype=np.float64,copy=True);mm._mmap.close();tree=cKDTree(r,copy_data=False);n=len(q);offset=[0];positions=[];probabilities=[];strict=np.full(n,-1,np.int64);ties=np.full(n,-1,np.int64);dense=np.zeros(n,bool);cutoff=profile['map_top15_distance_squared'][:,-1];qi=profile['query_ids'];qf=profile['query_families'];retained=0
        for row in range(n):
            k=min(15,int(profile['eligible_reference_count'][row]));top=profile['map_top15_reference_positions'][row,:k]
            if not k:offset.append(offset[-1]);strict[row]=ties[row]=0;continue
            if not np.array_equal(_map_distance(q[row],r[top]),profile['map_top15_distance_squared'][row,:k]):raise ValueError('Actual saved map cutoff differs')
            radius=_expanded_radius(math.sqrt(float(cutoff[row])),r.shape[1]);count=tree.query_ball_point(q[row],radius,workers=1,return_length=True)
            if count>4096 or retained+count>1000000:
                dense[row]=True;offset.append(offset[-1]);continue
            candidate=np.asarray(tree.query_ball_point(q[row],radius,workers=1),np.int64);candidate=np.sort(candidate);candidate=candidate[(ri[candidate]!=qi[row])&(rf[candidate]!=qf[row])];distance=_map_distance(q[row],r[candidate]);take=distance<=cutoff[row];candidate=candidate[take];distance=distance[take];s=int((distance<cutoff[row]).sum());t=int((distance==cutoff[row]).sum())
            if not s<k<=s+t:raise ValueError('Complete fractional map cutoff partition invalid')
            mass=np.where(distance<cutoff[row],1.,(k-s)/t);positions.append(candidate.astype(np.int32));probabilities.append(mass);offset.append(offset[-1]+len(candidate));retained+=len(candidate);strict[row]=s;ties[row]=t
        folder=out/'retained'/name;folder.mkdir();arrays={k:save_array(folder/(k+'.npy'),v) for k,v in dict(offsets=np.asarray(offset,np.int64),positions=np.concatenate(positions) if positions else np.empty(0,np.int32),probabilities=np.concatenate(probabilities) if probabilities else np.empty(0,np.float64),dense_fullscan_required=dense,strict_counts=strict,tie_counts=ties,map_cutoffs=cutoff,eligible_counts=profile['eligible_reference_count']).items()}
        records[name]=dict(arrays=arrays,profile=d,queries=n,sparse_support_rows=retained,dense_queries=int(dense.sum()),scope='All exactmap-top15boundarymembers. TreeexpandedradiusandCPUorderedFP64recheck. Above4096perqueryor1Mperprofilesparsecapacity markexactfullscanrequired; nevertruncate/reweight/drop. DenseGPUconsumer mustfinish beforeclaim.')
        timings[name]=time.monotonic()-start;write(out/'progress.json',dict(completed=list(records),timings=timings));del tree,r,q,profile;gc.collect()
    return dict(dataset=scores['dataset'],profiles=records,timings=timings,evaluation_source=spec['evaluation_source'],profiles_result=bind(spec['profiles_result']),scope='Mapcutoff support only; originalsourcecosine reduction remains separateGPUconsumer. All16profiles required.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=prepare(spec,out,np,torch);write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
