"""Synthetic full-million rank/tie liveness from training-only pilot coordinates."""
from pathlib import Path
import sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.spatial import cKDTree
from .durable_common import bind,checked,read,write
from .architecture_truth_v1 import ordered_distances


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1)
    try:
        results={}
        for dataset,bindings in spec['training_readouts'].items():
            for arm,binding in bindings.items():
                pilot=np.load(checked(binding),allow_pickle=False)
                if pilot.shape!=(4096,35):raise ValueError('Exact fixed training4096 readout required')
                for space,columns in [('display3',slice(32,35)),('hidden32',slice(0,32))]:
                    values=np.ascontiguousarray(pilot[:,columns]);reference=np.tile(values,(245,1))[:1000000].copy();query=values[:4]
                    before=time.monotonic();tree=cKDTree(reference.astype(np.float64),copy_data=True);build=time.monotonic()-before
                    scans=[];searches=[];ranks=[]
                    for row in range(4):
                        before=time.monotonic();dist=ordered_distances(query[row:row+1],reference)[0]
                        # Real full-reference finite distance/rank reductions and entire cutoff ties.
                        cutoff=np.partition(dist,14)[14];strict=int((dist<cutoff).sum());ties=int((dist==cutoff).sum());scans.append(time.monotonic()-before)
                        before=time.monotonic();d,p=tree.query(query[row].astype(np.float64),k=10000,workers=1);candidates=tree.query_ball_point(query[row].astype(np.float64),float(np.atleast_1d(d)[-1])+1e-12,workers=1);searches.append(time.monotonic()-before)
                        ranks.append(dict(strict=strict,cutoff_ties=ties,fetch_rows=len(candidates)))
                    zero=np.zeros_like(reference,dtype=np.float64);before=time.monotonic();collapsed=cKDTree(zero);collapsed_build=time.monotonic()-before;before=time.monotonic();all_rows=collapsed.query_ball_point(np.zeros(zero.shape[1]),0,workers=1);collapsed_search=time.monotonic()-before
                    if len(all_rows)!=1000000:raise AssertionError('Collapsed fulltie liveness failed')
                    results[f'{dataset}-{arm}-{space}']=dict(build_seconds=build,full_distance_rank_seconds=scans,budget10000_search_seconds=searches,rank_tie_stress=ranks,collapsed_build_seconds=collapsed_build,collapsed_full_tie_seconds=collapsed_search,source=binding,reference_rows=1000000,
                        policy='Synthetic stress: repeat fixed training4096 pilot rows to exactly1M. Distinct records deliberately collide. No scientific quality or family inference; rank/tie/sourcegather memory and liveness only.')
        write(out/'result.json',dict(status='complete',result=dict(cases=results,cost_tranche=spec['cost_tranche'],scope='Allsameoriginal3D/hidden32 spaces, repeated/clustered andfullycollapsed1M stress. Complete scientific source-cosine truth/fractional severity remain separate originaloperator obligations.'),elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-begun));raise


if __name__=='__main__':main(sys.argv[1])
