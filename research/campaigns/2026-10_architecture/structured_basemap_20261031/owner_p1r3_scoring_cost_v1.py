"""Training-only R3 cost measurement; never selects a scientific endpoint."""
from pathlib import Path
import gc, sys, time, traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .architecture_truth_v1 import build_truth, ordered_distances
from . import architecture_profiles_v1 as profiles, architecture_tail_profiles_v1 as tails
from .owner_r4_truth_v1 import bundle


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    start=time.monotonic();guard=threadpool_limits(1)
    try:
        science=read(checked(spec['scientific']));cost=read(checked(spec['pilot_result']))['result'];graph=read(checked(spec['graph_result']))['result']
        def array(b,mmap=None):return np.load(checked(b),mmap_mode=mmap,allow_pickle=False)
        original=array(science['source']['training_canonical'],'r');reference=np.array(original[:65536],copy=True);query=reference[:128].copy()
        ids=array(graph['roles']['ids'])[:65536];families=array(graph['roles']['families'])[:65536]
        t=time.monotonic();truth=build_truth(query,reference,ids[:128],ids,families[:128],families,provenance=dict(cost_only=True,scientific=spec['scientific'],pilot=spec['pilot_result'],rows='training first128 queries against training first65536'),query_batch_rows=32,reference_chunk_rows=20000,maximum_tied_entries=1000000);truth_seconds=time.monotonic()-t
        write(out/'retained/truth.json',bundle(out/'retained/truth.npz',truth))
        # Same actual million-row source arithmetic, two training-only rows.
        scans=[]
        for pos in (0,999999):
            t=time.monotonic();dist=ordered_distances(np.array(original[pos:pos+1],copy=True),original)[0];np.partition(dist,15)
            if dist[pos]!=0 or not np.isfinite(dist).all():raise AssertionError('Full-source liveness')
            scans.append(time.monotonic()-t)
        original._mmap.close();root=array(cost['canonical_source']['root'],'r');cases={};definitions=[('root',np.array(root[:65536],copy=True),None)];root._mmap.close()
        for arm,entry in cost['exports'].items():
            membership=array(entry['path'])
            for mode in ('raw','compiled'):
                coordinates=array(entry[mode])
                for depth in range(4):definitions.append((f'arm{arm}-{mode}-depth{depth+1}',coordinates[:,depth],membership[:,depth]))
        for name,values,charts in definitions:
            t=time.monotonic();rank=profiles.point_window_rank(values[:128],values,ids[:128],ids,truth,query_families=families[:128],reference_families=families,query_charts=None if charts is None else charts[:128],reference_charts=charts);rank_seconds=time.monotonic()-t
            t=time.monotonic();profile,summary=tails.complete_current_profile(query,reference,ids[:128],ids,truth,rank,query_families=families[:128],reference_families=families,root_regions=np.arange(128,dtype=np.int64)%16,query_charts=None if charts is None else charts[:128],reference_charts=charts,budget_rounding_rule='half_up');tail_seconds=time.monotonic()-t
            # Dummy region labels are solely a cost exercise; no cohort inference.
            directory=out/'retained'/name;directory.mkdir();write(directory/'profile.json',bundle(directory/'profile.npz',profile))
            cases[name]=dict(rank_seconds=rank_seconds,tail_seconds=tail_seconds,profile=bind(directory/'profile.json'),queries=128,references=65536)
            write(out/'progress.json',dict(completed=list(cases),elapsed_seconds=time.monotonic()-start));del rank,profile,summary;gc.collect()
        write(out/'result.json',dict(status='complete',result=dict(truth128x65536_seconds=truth_seconds,source1M_query_seconds=scans,cases=cases,pilot=spec['pilot_result'],scientific=spec['scientific'],scope='Training-only cost, not scientific quality. Seventeen actual pilot3D root/raw/compiled depth cases; complete128x65536 source truth and tails, legal self/family exclusions. Synthetic cyclic region labels exercise summary cost only. All production profiles and their cohorts remain exactly registered.',production_authorized=False),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
