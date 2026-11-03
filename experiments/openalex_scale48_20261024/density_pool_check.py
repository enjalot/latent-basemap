"""Cheap density anchor-policy sensitivity using already-computed source/map radii."""
from .common import *
from experiments.metrics.density_v3 import spearman,pearson,_winsorize,DensityV3Error
import numpy as np
import sys


def run(density_path,output=None):
    p=Path(density_path);d=read(p);s=read(d['source_radii']['path']);assert bind(d['source_radii']['path'])==d['source_radii']
    for b in [s['ids'],s['radii'],d['map_radii']]:assert bind(b['path'])==b
    ids=np.load(s['ids']['path']);hd=np.load(s['radii']['path']);ld=np.load(d['map_radii']['path'])
    rng=np.random.default_rng(42);random_order=rng.choice(s['reference_count'],len(ids),replace=False)
    np.testing.assert_array_equal(np.sort(random_order),ids)
    positions=np.searchsorted(ids,random_order);records={}
    for eps in [0.,.0001,.001,.01]:
        eligible=hd>eps
        random_kept=positions[eligible[positions]][:8000]
        legacy_kept=np.flatnonzero(eligible)[:8000]
        for policy,ix in [('legacy_sorted_first8000',legacy_kept),('random_draw_order_first8000',random_kept),('all_eligible_pool',np.flatnonzero(eligible))]:
            label=f'{policy}-eps{eps}'
            try:
                sw=spearman(hd[ix],ld[ix]);hw=_winsorize(hd[ix],.001)[0];lw=_winsorize(ld[ix],.001)[0]
                records[label]=dict(status='complete',anchors=len(ix),spearman=sw,pearson_log=pearson(np.log(hw),np.log(lw)),
                    mean_role_position_fraction=float((ids[ix]/s['reference_count']).mean()),
                    maximum_role_position_fraction=float(ids[ix].max()/s['reference_count']),
                    role_quintile_counts=np.bincount(np.minimum(4,ids[ix]*5//s['reference_count']),minlength=5).tolist())
                if policy=='legacy_sorted_first8000':np.testing.assert_allclose(sw,d['density'][str(eps)]['spearman'],atol=1e-14,rtol=0)
            except DensityV3Error as e:records[label]=dict(status='undefined',reason=str(e))
    out=Path(output) if output is not None else ROOT/'reports/density-anchor-policy'/(p.stem+'.json')
    write(out,dict(status='complete',density=bind(p),records=records,
        interpretation='Legacy density-v3 sorts a10000row pool then keeps the first8000 eligible rows, favoring lower role positions. These additional source-only policies use the same already-measured pool and expose sensitivity without replacing the historical metric.',
        registration=bind(ROOT/'registrations/density-anchor-policy-v1.json'),source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
