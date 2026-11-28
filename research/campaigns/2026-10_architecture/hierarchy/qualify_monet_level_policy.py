"""Arithmetic and existing public-placement fixtures before new fits."""
import numpy as np
import numba
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import monet_level_policy as study
from umap_frozen_transform import wrapper_single

def run():
    out=H/'monet-level-policy-fixtures-v1'; out.mkdir(); cases=[]
    for sign,tag in [(1,'positive'),(-1,'negative')]:
        study.OUT=out/tag; study.OUT.mkdir()
        values={d:{w:{p:{c:np.tile(np.array([.2,.4,.6])+(sign*.03*(1+w/1000) if c.endswith('_levels') else 0),(128 if p=='regional' else 16,1)) for c in study.CASES} for p in study.PANELS} for w in range(16)} for d in [2,3]}
        summary=study.analyze(values)
        for item in summary['comparisons']:
            np.testing.assert_allclose(item['difference'],sign*.03*1.0075,atol=1e-14,rtol=0); assert item['screen_passed']==(sign==1)
        delta=np.load(study.OUT/'regional-differences.f64.npy'); boot=np.load(study.OUT/'bootstrap-regional-differences.f64.npy'); rng=np.random.default_rng(2026102011)
        for start in range(0,100000,250): np.testing.assert_allclose(delta[rng.integers(0,16,size=(250,16))].mean(1),boot[start:start+250],atol=1e-14,rtol=0)
        write(study.OUT/'summary.json',summary); cases.append({'case':tag,'all72_metrics_and100000_explicit_draws':True,'passing_screens':sum(x['screen_passed'] for x in summary['comparisons'])})
    for d in [2,3]:
        key=f'{d}d-w00'; raw=np.load(H/'monet-full-context-fits-v1'/key/'whole100/local.f32.npy'); root=H/'monet-local-graphs-v1'/key
        nn=np.load(root/'development-nearest.i32.npy'); cos=np.load(root/'development-cosine.f64.npy')
        expected=np.load(study.OLD/key/'whole100-queries-raw.f32.npy')
        np.testing.assert_array_equal(wrapper_single(raw,nn[[7]],cos[[7]]),expected[[7]])
    write(out/'summary.json',{'status':'complete','utc':now(),'cases':cases,'old_public_placement_checks':2,'new_fits_or_quality_computed':False,'prespec_sha256':sha(H/'monet-level-policy-prespec-v1.json')})

if __name__=='__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
