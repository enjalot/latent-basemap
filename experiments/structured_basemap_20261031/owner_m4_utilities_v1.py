"""Complete training-only M4 utilities, fixed-view tables and W release choice."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_r4_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_r4_assets_v1 import save_array
from .architecture_profiles_v1 import point_window_rank,score_from_rank


def choices(values,owners):
    counts=np.bincount(owners,minlength=16);totals=np.zeros((16,values.shape[1]),np.float64)
    np.add.at(totals,owners,values);means=totals/np.maximum(counts,1)[:,None]
    return dict(selected=means.argmax(axis=1).tolist(),counts=counts.tolist(),means=means.tolist(),ties='lowest index; zero-count owner chooses0')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    started=time.monotonic();guard=threadpool_limits(1)
    try:
        source=read(checked(spec['source_result']))['result'];projection=read(spec['projection_result'])['result'];source_truth=read(spec['truth_result'])['result'];roles=source['roles'];truth=unbundle(source_truth['truth'])
        def array(binding):return np.load(checked(binding),allow_pickle=False)
        qi=array(roles['S']['ids']);qf=array(roles['S']['families']);ri=array(roles['R_s']['ids']);rf=array(roles['R_s']['families']);qo=array(roles['S']['owners']);ro=array(roles['R_s']['owners']);fit=array(roles['S']['fit_positions']);cal=array(roles['S']['calibration_positions'])
        if len(qi)!=16384 or len(ri)!=65536:raise ValueError('Complete S/Rs training panels required')
        utility={};profile_records={};costs={};arrays={};coverage=None
        for name in ('W0','W+','I','D'):
            qm=array(projection['maps'][name]['S']);rm=array(projection['maps'][name]['R_s']);values=[];begun=time.monotonic()
            for view in range(qm.shape[1]):
                label=name+'-view'+str(view)
                rank=point_window_rank(qm[:,view],rm[:,view],qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qo,reference_charts=ro)
                profile=score_from_rank(qi,ri,truth,rank,query_families=qf,reference_families=rf,query_charts=qo,reference_charts=ro,budget_rounding_rule='ceil')
                if coverage is None:coverage=profile['coverage'].copy()
                elif not np.array_equal(coverage,profile['coverage']):raise ValueError('Fixed ownership coverage differs across M4 views')
                values.append(profile['recall'][:,:3]@np.asarray([.5,.3,.2],np.float64))
                destination=out/'retained'/f'{label}-profile.json';write(destination,bundle(destination.with_suffix('.npz'),profile));profile_records[label]=bind(destination)
                write(out/'progress.json',dict(completed=list(profile_records),elapsed_seconds=time.monotonic()-started))
            arrays[name]=np.stack(values,axis=1);utility[name]=save_array(out/'retained'/f'{name}-utility-f64.npy',arrays[name]);costs[name]=time.monotonic()-begun
        fixed={name:choices(arrays[name][fit],qo[fit]) for name in ('I','D')}
        wide=choices(np.c_[arrays['W0'][cal,0],arrays['W+'][cal,0]],qo[cal])
        write(out/'result.json',dict(status='complete',result=dict(utility=utility,profiles=profile_records,fixed=fixed,wide_release=wide,coverage=save_array(out/'retained/coverage.npy',coverage),fit_positions=roles['S']['fit_positions'],calibration_positions=roles['S']['calibration_positions'],projection=bind(spec['projection_result']),truth=source_truth['truth'],scientific=spec['scientific'],costs=costs,scope='All16384S queries retained with full six-budget profiles. I/D m0 uses12288fit only, W choice4096calibration only; zero coverage remains in denominators. No development outcomes enter any choice.'),elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
