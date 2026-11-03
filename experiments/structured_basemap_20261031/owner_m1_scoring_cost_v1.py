"""Training-only full-million source, native geometry and display scorer liveness."""
from pathlib import Path
import sys,time,traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write


def main(path):
    import torch
    from scipy.spatial import cKDTree
    from .architecture_truth_v1 import ordered_distances
    from . import m1_geometry_batched_v1 as geometry
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    started=time.monotonic();guard=threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    try:
        source=read(spec['source_result'])['result'];projection=read(spec['projection_result'])['result'];head=read(spec['head_cost_result'])['result']
        def array(b):return np.load(checked(b),allow_pickle=False)
        original=np.load(checked(source['canonical_input']),allow_pickle=False,mmap_mode='r');source_times=[]
        # Same real full1M population and768D exact arithmetic, training rows only.
        for position in (0,999999):
            t=time.monotonic();squared=ordered_distances(np.array(original[position:position+1],copy=True),original)[0]
            if not np.isfinite(squared).all() or squared[position]!=0:raise AssertionError('Source liveness invalid')
            np.partition(squared,15);source_times.append(time.monotonic()-t)
        original._mmap.close();native={};feature={};display={}
        for arm,assets in projection['projection'].items():
            e=array(assets['e']).astype(np.float64);v=array(assets['v']);scalar=torch.tensor(assets['scalar'],dtype=torch.float64);times=[]
            for position in (0,999999):
                t=time.monotonic();out_distance=np.empty(1000000,np.float64)
                for first in range(0,1000000,32768):
                    count=min(32768,1000000-first);ev=torch.from_numpy(e[first:first+count]);vv=torch.from_numpy(v[first:first+count]);ep=torch.from_numpy(e[position]).expand(count,16);vp=torch.from_numpy(v[position]).expand(count,16)
                    with geometry.batch_checks():distance,_=geometry.hidden_squared(ep,vp,ev,vv,scalar,arm)
                    out_distance[first:first+count]=distance.numpy()
                if not np.isfinite(out_distance).all() or out_distance[position]!=0:raise AssertionError('Native geometry liveness invalid')
                np.partition(out_distance,15);times.append(time.monotonic()-t)
            native[arm]=times
        for name,binding in projection['features'].items():
            values=array(binding);times=[]
            for position in (0,999999):
                t=time.monotonic();distance=ordered_distances(values[position:position+1],values)[0];np.partition(distance,15);times.append(time.monotonic()-t)
            feature[name]=times
        # Real full1M KD trees and collapsed/tied worst-case enumeration.
        for name,binding in [('root',projection['projection']['E32-scale']['root']),('chart',head['full1M_raw_heads']['H_log'])]:
            values=array(binding);t=time.monotonic();tree=cKDTree(values.astype(np.float64));build=time.monotonic()-t
            t=time.monotonic();distance,index=tree.query(values[:32].astype(np.float64),k=10000,workers=1);normal=time.monotonic()-t
            if index.shape!=(32,10000):raise AssertionError('Fullbudget liveness missing')
            tied=np.zeros((1000000,3),np.float64);t=time.monotonic();collapsed=cKDTree(tied);cbuild=time.monotonic()-t;t=time.monotonic();all_indices=collapsed.query_ball_point(np.zeros(3),0,workers=1);tie_seconds=time.monotonic()-t
            if len(all_indices)!=1000000:raise AssertionError('Fulltie enumeration incomplete')
            display[name]=dict(build_seconds=build,queries32_budget10000_seconds=normal,collapsed_build_seconds=cbuild,full1M_tie_enumeration_seconds=tie_seconds)
        result=dict(source_full1M_query_seconds=source_times,native_full1M_query_seconds=native,feature_full1M_query_seconds=feature,display=display,
            source_full_required_8704_query_forecast_seconds=1.25*8704*max(source_times),
            native_three_metrics_full_required_5120_query_forecast_seconds=1.25*5120*sum(max(v) for v in native.values()),
            feature_eight_views_full1M_conservative_5120_query_forecast_seconds=1.25*5120*2*sum(max(v) for v in feature.values()),
            scope='Cost only on two fixed training queries per fullreference native/source path and32 training displayqueries; no scientific scoring. Native all/common windows share computed distance rows. Eight feature views pessimistically priced at full1M although actualcommonwindow profiles use smaller payload. Trained geometry index drift remains protected by reservedCPU and bounded fulltie fallback; allframed/top2/observer costs remain explicit forecast entries.')
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
