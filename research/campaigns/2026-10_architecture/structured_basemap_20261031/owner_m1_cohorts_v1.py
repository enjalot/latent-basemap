"""Source-only M1 cohorts; full clean-reference density for fitted diagnostics."""
from pathlib import Path
import sys,time,traceback,math
import numpy as np
from threadpoolctl import threadpool_limits
from .durable_common import bind,checked,read,write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_r4_assets_v1 import save_array
from .owner_m4_truth_v1 import Rows,build
from .owner_m1_truth_v1 import canonicalize


def array(b):return np.load(checked(b),allow_pickle=False)
def quartile(x,ids):
    order=np.lexsort((ids,x));v=np.empty(len(x),np.int32);v[order]=4*np.arange(len(x))//len(x);return v

def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();guard=threadpool_limits(1)
    try:
        source=read(spec['evaluation_source_result'])['result'];truth={name:unbundle(read(spec[f'{name}_truth_result'])['result']['truth']) for name in ('clean','fitted','support')}
        qr=source['roles']['fitted_A'];rr=source['roles']['reference_clean'];q=Rows(qr);r=Rows(rr)
        try:fit_density=canonicalize(build(q,r,array(qr['ids']),array(rr['ids']),array(qr['families']),array(rr['families']),dict(scientific=spec['scientific'],purpose='Registered fitted-panel fullclean-reference source-density only')),array(qr['ids']),array(rr['ids']),array(qr['families']),array(rr['families']))
        finally:q.close();r.close()
        p=out/'retained/fitted-clean-density-truth.json';write(p,bundle(p.with_suffix('.npz'),fit_density));panels={}
        for panel,qname,n in [('clean','dev',4096),('fitted','fitted_A',512),('unseen_fitted','dev',512)]:
            ids=array(source['roles'][qname]['ids'])[:n];density=np.sqrt((fit_density if panel=='fitted' else truth['clean'])['cutoff'][:n]);t=truth['fitted' if panel=='fitted' else 'support'];support=np.sqrt(t['source_distances_squared'][t['offsets'][:n]])
            f=out/'retained'/panel;f.mkdir();panels[panel]=dict(ids=save_array(f/'ids.npy',ids),source_density=save_array(f/'source-density.npy',density),support_distance=save_array(f/'support-distance.npy',support),source_density_quartile=save_array(f/'source-density-quartile.npy',quartile(density,ids)),support_distance_quartile=save_array(f/'support-distance-quartile.npy',quartile(support,ids)))
        write(out/'result.json',dict(status='complete',result=dict(panels=panels,fitted_density_truth=bind(p),scientific=spec['scientific'],scope='Source-only fullclean-reference density and nearestlegaltraining distance, all3 declared panels. OriginalstableID quartiles; commonE boundary/chart masks added before headquality. Extra512 fitted-versus-clean source queries are a required cohort dependency, not a new evaluation role.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
if __name__=='__main__':main(sys.argv[1])
