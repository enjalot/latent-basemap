"""CPU-only original P2 complete source/rank/code-geometry liveness costs."""
from pathlib import Path
import gc,sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .architecture_truth_v1 import build_truth,ordered_distances
from . import architecture_profiles_v1 as profiles,architecture_tail_profiles_v1 as tails,p2r1_geometry_v1 as geometry
from .owner_r4_truth_v1 import bundle


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic();guard=threadpool_limits(1)
    try:
        fixture=geometry.qualify();cache=read(spec['source_cache_result'])['result'];prepared=read(spec['preparation_result'])['result']
        def array(b,mmap=None):return np.load(checked(b),mmap_mode=mmap,allow_pickle=False)
        source=array(prepared['canonical_cache'],'r');ids=array(cache['roles']['train_A_1000000']['ids']);families=array(cache['roles']['train_A_1000000']['families']);cases={};truths={}
        for N,Q in ((65536,128),(1000000,2)):
            begin=time.monotonic();query=np.array(source[:Q],copy=True);truth=build_truth(query,source[:N],ids[:Q],ids[:N],families[:Q],families[:N],provenance=dict(cost_only=True,scientific=spec['scientific'],rows='Training-only firstQ versus firstN in inherited role order; synthetic geometry'),query_batch_rows=32,reference_chunk_rows=20000,maximum_tied_entries=2000000);truths[str(N)]=dict(queries=Q,seconds=time.monotonic()-begin)
            write(out/'retained'/('truth-'+str(N)+'.json'),bundle(out/'retained'/('truth-'+str(N)+'.npz'),truth))
            for shape in ('source_first3','clustered_256','all_tied'):
                coords=np.array(source[:N,:3],copy=True) if shape=='source_first3' else np.zeros((N,3),np.float32)
                if shape=='clustered_256':coords[:,0]=np.arange(N)%256
                begin=time.monotonic();rank=profiles.point_window_rank(coords[:Q],coords,ids[:Q],ids[:N],truth,query_families=families[:Q],reference_families=families[:N]);rank_seconds=time.monotonic()-begin
                begin=time.monotonic();profile,summary=tails.complete_current_profile(query,source[:N],ids[:Q],ids[:N],truth,rank,query_families=families[:Q],reference_families=families[:N],root_regions=np.arange(Q)%16,budget_rounding_rule='ceil');tail_seconds=time.monotonic()-begin
                name=shape+'-N'+str(N);folder=out/'retained'/name;folder.mkdir();write(folder/'profile.json',bundle(folder/'profile.npz',profile));cases[name]=dict(queries=Q,references=N,rank_seconds=rank_seconds,tail_seconds=tail_seconds,profile=bind(folder/'profile.json'));del coords,rank,profile,summary;gc.collect();write(out/'progress.json',dict(completed=list(cases),elapsed_seconds=time.monotonic()-start))
        N=16384;Q=128;reference=np.array(source[:N],copy=True);query=np.array(source[:Q],copy=True);begin=time.monotonic();ds=ordered_distances(query,reference);source_geometry_seconds=time.monotonic()-begin;geometries={}
        for dim in (3,32):
            for shape in ('source_prefix','all_tied'):
                coords=np.array(reference[:,:dim],copy=True) if shape=='source_prefix' else np.zeros((N,dim),np.float32);begin=time.monotonic();dm=ordered_distances(coords[:Q],coords);rows=[]
                for row in range(Q):
                    legal=(ids[:N]!=ids[row])&(families[:N]!=families[row]);rows.append(geometry.row(ds[row,legal],dm[row,legal]))
                geometries[shape+'-D'+str(dim)]=dict(seconds=time.monotonic()-begin,queries=Q,references=N,dimension=dim,all_original_K=geometry.KS.tolist(),undefined_rows=sum(not np.isfinite(x['metrics']).all() for x in rows));del dm,coords,rows;gc.collect()
        source._mmap.close();write(out/'result.json',dict(status='complete',result=dict(source_truth_costs=truths,rank_and_tail_cases=cases,source_geometry128x16384_seconds=source_geometry_seconds,code_geometry_cases=geometries,geometry_qualification=fixture,source=bind(spec['preparation_result']),scientific=spec['scientific'],production_authorized=False,scope='Training-only liveness at actual1M reference count plus128x65536 costs, finite clustered/all-tied synthetic geometry and actual16384reference 3D/32D exact rank geometry. Every originalK and complete ties retained. Synthetic source-prefix maps are engineering stress cases, not model outcomes, source selection or scientific comparison.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
