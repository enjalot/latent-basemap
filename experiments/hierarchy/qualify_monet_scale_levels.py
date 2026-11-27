import itertools
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H,read,write,now,sha
import monet_scale_levels as s

def run():
    out=H/'monet-scale-levels-fixtures-v1';out.mkdir();cases=[]
    for sign,tag in [(1,'positive'),(-1,'negative')]:
        s.OUT=out/tag;s.OUT.mkdir();values={d:{w:{p:{c:np.tile(np.array([.2,.4,.6])+(sign*.03*(1+w/1000) if c.endswith('_levels') else 0),(128,1)) for c in s.CASES} for p in s.PANELS} for w in s.WINDOWS} for d in [2,3]};r=s.analyze(values)
        for item in r['comparisons']:np.testing.assert_allclose(item['difference'],sign*.03*1.006,atol=1e-14,rtol=0);assert item['screen_passed']==(sign==1)
        delta=np.load(s.OUT/'regional-differences.f64.npy');boot=np.load(s.OUT/'bootstrap-exact-regional.f64.npy')
        for i,take in enumerate(itertools.product(range(4),repeat=4)):np.testing.assert_allclose(sum(delta[j] for j in take)/4,boot[i],atol=1e-15,rtol=0)
        write(s.OUT/'summary.json',r);cases.append({'case':tag,'all72metrics_and256draws':True})
    counts=[]
    for d in [2,3]:
        for w in s.WINDOWS:
            key=f'{d}d-w{w:02d}';n48=len(np.load(H/'monet-regional-roles-v1'/key/'reference-fullpos.u32.npy'));n200=len(np.load(H/'monet-scale-graphs200k-v1'/key/'reference-fullpos.u32.npy'));n1=len(np.load(H/'monet-scale-graphs1m-v1'/key/'reference-fullpos.u32.npy'));assert 200*(n48+n200+n1)<=250*n1;counts.append({'dimension':d,'window':w,'slack':250*n1-200*(n48+n200+n1)})
            for case in ['oldwhole100','whole200k','full_unit']:
                for path in [H/'monet-scale-scores1m-v1'/key/f'{case}-free-regional1m-recall.f64.npy',H/'monet-expanded-global-scores-v1'/key/f'{case}-free-recall.f64.npy']:assert np.load(path).shape==(128,3)
    write(out/'summary.json',{'status':'complete','utc':now(),'cases':cases,'all8cost_budgets_checked':counts,'existing_component_shapes':True,'newfits_or_composite_quality_computed':False,'prespec_sha256':sha(H/'monet-scale-levels-prespec-v1.json')})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
