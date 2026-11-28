"""P1 complete-reference payload, serialized index and exact top15 serving costs."""
from pathlib import Path
import gc
import hashlib
import pickle
import sys
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_profiles_v1 import unbundle
from .architecture_rank_v1 import _expanded_radius


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);begun=time.monotonic();guard=threadpool_limits(1)
    try:
        cached=read(spec['source_cache_result'])['result'];projection=read(spec['projection_result'])['result'];scoring=read(checked(spec['scoring']));records={}
        def array(b):return np.load(checked(b),allow_pickle=False)
        for panel,role,n in [('clean','reference_clean',2048),('unseen_fitted','train_A_1000000',512)]:
            reference_ids=array(cached['roles'][role]['ids']);reference_families=array(cached['roles'][role]['families']);query_ids=array(cached['roles']['dev']['ids'])[:n];query_families=array(cached['roles']['dev']['families'])[:n]
            profiles=read(spec['profile_results'][panel])['result']['profiles']
            for definition in scoring['maps']:
                name=definition['id'];ident=name+'--'+panel;membership=definition['membership'];key='root2' if definition['coordinate']=='retained-small-A4M-root2' else definition['coordinate']
                if ident not in profiles:continue
                t=time.monotonic();reference=array(projection['coordinates'][role][key]);query=array(projection['coordinates']['dev'][key])[:n]
                rc=np.zeros(len(reference),np.int32) if membership is None else array(projection['memberships'][membership][role]);qc=np.zeros(n,np.int32) if membership is None else array(projection['memberships'][membership]['dev'])[:n];load=time.monotonic()-t
                t=time.monotonic();indices={}
                for owner in np.unique(rc):
                    positions=np.flatnonzero(rc==owner);indices[int(owner)]=(positions,cKDTree(reference[positions].astype(np.float64),leafsize=16,copy_data=True,balanced_tree=True,compact_nodes=True))
                build=time.monotonic()-t;path=out/'scratch/index.pkl';t=time.monotonic()
                with path.open('wb') as f:pickle.dump(indices,f,protocol=5)
                serialized_seconds=time.monotonic()-t;serialized=bind(path);serialized['bytes']=path.stat().st_size;del indices;gc.collect();t=time.monotonic()
                with path.open('rb') as f:indices=pickle.load(f)
                reload=time.monotonic()-t;expected=unbundle(profiles[ident]['profile'])['map_top15_reference_ids'];top=np.full((n,15),-1,np.int64);times=np.empty(n,np.float64);payload=np.zeros(n,np.int64);lookup={}
                for owner,(positions,tree) in indices.items():
                    fam,counts=np.unique(reference_families[positions],return_counts=True);lookup[owner]=dict(zip(fam.tolist(),counts.tolist()))
                for row in range(n):
                    start=time.monotonic();owner=int(qc[row])
                    if owner in indices:
                        positions,tree=indices[owner];excluded=lookup[owner].get(int(query_families[row]),0);payload[row]=len(positions)-excluded;k=min(15+excluded,len(positions))
                        if k:
                            distance,_=tree.query(query[row].astype(np.float64),k=k,workers=1);radius=float(np.atleast_1d(distance)[-1]);candidates=tree.query_ball_point(query[row].astype(np.float64),_expanded_radius(radius,2),workers=1);global_rows=positions[np.asarray(candidates,np.int64)]
                            legal=(reference_ids[global_rows]!=query_ids[row])&(reference_families[global_rows]!=query_families[row]);global_rows=global_rows[legal];delta=reference[global_rows].astype(np.float64)-query[row].astype(np.float64);squared=delta[:,0]*delta[:,0]+delta[:,1]*delta[:,1];order=np.lexsort((reference_ids[global_rows],squared))[:15];selected=global_rows[order];top[row,:len(selected)]=reference_ids[selected]
                    times[row]=time.monotonic()-start
                if not np.array_equal(top,expected):raise ValueError('Serialized exact top15 lookup differs from frozen full profile: '+ident)
                record=dict(map=definition,queries=n,references=len(reference),reference_array_load_seconds=load,index_build_seconds=build,index_serialize_seconds=serialized_seconds,index_reload_seconds=reload,serialized_index=serialized,repeatable_index_retired=True,
                    query_total_seconds=float(times.sum()),query_seconds_quantiles={str(q):float(np.quantile(times,q,method='higher')) for q in (.5,.9,.95,.99,1)},payload_rows_quantiles={str(q):float(np.quantile(payload,q,method='higher')) for q in (0,.5,.9,.95,.99,1)},payload_rows_mean=float(payload.mean()),
                    fp32_coordinate_bytes=reference.nbytes,membership_bytes=0 if membership is None else rc.nbytes,stable_id_bytes=reference_ids.nbytes,family_metadata_bytes=reference_families.nbytes,reference_coordinates=projection['coordinates'][role][key],profile=profiles[ident]['profile'],exact_all_query_top15_profile_parity=True,
                    scope='Prototype cached2D index serving on full declared reference population; exactFP64distance/stableIDordering andfamily exclusion, ownerfilter. Onequery chooses onefixed2Dmap. Timings exclude inputplacement, reported separately bycompleteoverview+detailserving. OSpagecache uncontrolled; serialized index regeneratedfromretainedcoords andretired aftermeasurement.')
                records[ident]=record;write(out/'progress.json',dict(completed=list(records),elapsed_seconds=time.monotonic()-begun));path.unlink();del indices,reference,query,rc,qc,expected;gc.collect()
        write(out/'result.json',dict(status='complete',result=dict(cases=records,scoring=spec['scoring'],projection=bind(spec['projection_result']),elapsed_seconds=time.monotonic()-begun,scope='Allavailable20mapdefinitions x2reference populations. Report permap bytes; do notsumsharedarrays asnewstorage. Coldprocess/inputplacement separately measured; this consumer supplies cachedindexbuild/serialization/load/search andactualpayload.')))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-begun));raise


if __name__=='__main__':main(sys.argv[1])
