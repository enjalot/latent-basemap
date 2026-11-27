"""Source-only diagnosis of finite-CDF representability; no fit or event change."""
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import read,write,bind,checked


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic();guard=threadpool_limits(1)
    try:
        scientific=read(checked(spec['scientific']));roles=read(checked(scientific['source_identity']['roles']))
        ids=np.load(checked(roles['records']['train_A_1000000']['ids']),allow_pickle=False)
        order=np.argsort(ids,kind='stable');inverse=np.empty(len(ids),np.uint32);inverse[order]=np.arange(len(ids),dtype=np.uint32)
        with np.load(checked(spec['restored_raw']),allow_pickle=False) as raw:
            a=inverse[raw['sources']];b=inverse[raw['targets']];weights=raw['weights'];sorting=np.lexsort((b,a));w=weights[sorting]
        cdf=np.cumsum(w,dtype=np.float64);total=float(cdf[-1]);cdf/=total;cdf[-1]=1.
        previous=np.r_[0.,cdf[:-1]];delta=cdf-previous;grid=np.ceil(cdf*2.**53)-np.ceil(previous*2.**53)
        plateau=delta==0;unreachable=grid==0;weight_total=float(w.sum(dtype=np.float64));exact_rounded_prob=w.astype(np.float64)/weight_total
        diagnostics=dict(original_edges=len(w),all_original_weights_positive_finite=bool(np.isfinite(w).all() and np.all(w>0)),
            minimum_original_weight=float(w.min()),maximum_original_weight=float(w.max()),fp64_cumsum_total=total,fp64_pairwise_weight_sum=weight_total,
            negative_cdf_increments=int(np.count_nonzero(delta<0)),zero_cdf_increments=int(plateau.sum()),
            zero_increment_original_weight=float(w[plateau].sum(dtype=np.float64)),zero_increment_original_weight_fraction=float(w[plateau].sum(dtype=np.float64)/weight_total),
            unreachable_on_registered_53bit_grid=int(unreachable.sum()),unreachable_original_weight_fraction=float(w[unreachable].sum(dtype=np.float64)/weight_total),
            discrete_grid_total_variation_from_fp64_normalized_original_weights=float(np.abs(grid/2.**53-exact_rounded_prob).sum(dtype=np.float64)/2),
            minimum_positive_finite_cdf_increment=float(delta[delta>0].min()),grid_mass_units=float(grid.sum()),required_grid_mass_units=2.**53,
            canonicalization='Exact registered stable-ID/edge permutation; original positive FP32 weights retained.',
            interpretation='Finite53bit inverse-CDF law has representability limits. This source-only observation is not an architecture result or permission to change the event law.',
            source=spec['restored_raw'],scientific=spec['scientific'])
        write(out/'retained/diagnostic.json',diagnostics)
        write(out/'result.json',dict(status='complete',result=diagnostics,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-begun));raise

if __name__=='__main__':main(sys.argv[1])
