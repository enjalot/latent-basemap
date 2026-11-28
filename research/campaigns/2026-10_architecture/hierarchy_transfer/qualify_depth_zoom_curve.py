"""Dense-budget witnesses, old-input preflight and fixed-kernel provenance."""
from pathlib import Path
import numpy as np
from common import H, read, write, sha, now
from depth_zoom_curve_math import PREFIX, BUDGETS, MAPS, PAIRS, PANELS, Inputs, inputs, cohort_labels, bytes_guard
from depth_wide_math import routed_scores, scalar_geometry
from score_math import map_recall


def run():
    out=H/(PREFIX+'qualification-v1.json');assert not out.exists();release=Path(__file__).parent
    intent=read(H/(PREFIX+'intent-v1.json'));assert intent['budgets']==BUDGETS and intent['maps']==MAPS
    assert intent['pairs']==[dict(candidate=c,control=k) for c,k in PAIRS]
    rng=np.random.default_rng(202610197100);nref,nq=65539,7
    truth=(np.arange(0,30*(nq+1),30,dtype=np.int64),np.tile(np.arange(30,dtype=np.int32),nq),np.full(30*nq,.5))
    route=np.r_[np.arange(nref)%4,[0,1,2,3,4,0,1]].astype(np.uint8);records=[]
    for dimension in [2,3]:
        for tied in [False,True]:
            points=rng.normal(size=(nref+nq,dimension)).astype(np.float32)
            if tied:points[:]=0
            local,coverage,_=routed_scores(points,route,truth,nref=nref,budgets=BUDGETS)
            local_check=scalar_geometry(points,route,truth,local,nref=nref,budgets=BUDGETS,count=nq)
            global_scores,_=map_recall(points[:nref],points[nref:],*truth,workers=2,budgets=BUDGETS)
            global_check=scalar_geometry(points,None,truth,global_scores,nref=nref,budgets=BUDGETS,count=nq)
            if tied:np.testing.assert_allclose(global_scores,np.tile(np.asarray(BUDGETS)/nref,(nq,1)),atol=1e-13,rtol=0)
            bad=global_scores.copy();bad[0,3]+=.1
            try:scalar_geometry(points,None,truth,bad,nref=nref,budgets=BUDGETS,count=nq)
            except AssertionError:rejected=True
            else:raise AssertionError('Corrupt dense score escaped scalar audit')
            records.append(dict(dimension=dimension,tied=tied,local=local_check,global_map=global_check,corrupt_score_rejected=rejected))
    a=Inputs();preflight=[]
    for name in PANELS:
        for dimension in [2,3]:
            data=inputs(a,'main',name,dimension);labels=cohort_labels(a,name,dimension)
            preflight.append(dict(name=name,dimension=dimension,map_shapes={k:list(v.shape) for k,v in data['points'].items()},cohort_axes=list(labels)))
    inherited={}
    for filename in ['depth_wide_math.py','score_math.py','scaled_math.py']:
        assert sha(release/filename)==sha(H/'code-v132'/filename);inherited[str(H/'code-v132'/filename)]=sha(release/filename)
    write(out,dict(status='passed',utc=now(),intent_sha256=sha(H/(PREFIX+'intent-v1.json')),
                   release_manifest_sha256=sha(release/'manifest.json'),dense_budget_fixtures=records,
                   independent_scalar_cells=sum(r['local']['score_cells']+r['global_map']['score_cells'] for r in records),
                   main_input_preflight=preflight,preflight_bindings=a.bindings,unchanged_kernel_bindings=inherited,
                   space_admission=bytes_guard(admission=True),main_depth_quality_previously_read=True,
                   new_curve_quality_read=False,new_fits=0,new_placements=0,new_source_searches=0,
                   scope='Full12-budget scalar fixtures including ties, empty views, cap saturation and corruption rejection. No wide or new-curve quality read.'))
    out.chmod(0o444);print(dict(status='passed',path=str(out),sha256=sha(out)),flush=True)


if __name__=='__main__':run()
