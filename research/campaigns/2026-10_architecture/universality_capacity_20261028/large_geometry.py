"""Heldout geometry for the matched large versus medium Wshort comparison."""
from .common import *
from .jobs import spec,enqueue
from . import measurement,observed_training,contrasts,large_evaluation
import numpy as np
import sys

REG=ROOT/'registrations/U2-large-geometry-v1.json'


def register():
    files=[__file__,measurement.__file__,observed_training.__file__,contrasts.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U2-large-geometry-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],parent=bind(large_evaluation.REG),
        question='At matched Wshort and1M support, how different is width4096 geometry from width2048 after separating similarity alignment from heldout displacement?',
        controls='Same separate16384alignment-fit and16384alignment-check IDs; same radius-normalized native/aligned movement, reflection/scale and panel neighbor-overlap contract as UC-U2-paired-contrasts-v1. No geometry-based model selection or seed/draw universality claim.',
        forecast=dict(each_seconds=900,threads=2,memory_gib=4,disk_gib=.01)))
    for ds in ['openalex','monet']:
        name=f'{ds}-u323102-large_width_at_1m'
        enqueue(spec('19-large-geometry-'+ds,MODULE+'.large_geometry',['run',ds],threads=2,memory=4,seconds=900,disk=.01,outputs=[ROOT/'geometry'/(name+'.json')],card='U2',experiment='UC-U2-large-geometry-v1',registration=REG,sources=files),
            [dict(path=str(ROOT/'data'/ds/'large-projections-v1/complete.json'),status='complete'),dict(path=str(ROOT/'data'/ds/'projections-n1000000-v1/complete.json'),status='complete')])


def run(ds):
    from scipy.spatial import cKDTree
    u=323102;label='large_width_at_1m';models=[];bindings=[]
    for path,w in [(ROOT/'data'/ds/'projections-n1000000-v1/complete.json',2048),(ROOT/'data'/ds/'large-projections-v1/complete.json',4096)]:
        p=path;r=read(p);models.append(r['models'][f'w{w}-u{u}']);bindings.append(bind(p))
    a,b=models
    af=np.load(checked(a['coordinates']['alignment_fit']));bf=np.load(checked(b['coordinates']['alignment_fit']))
    ac=np.load(checked(a['coordinates']['alignment_check']));bc=np.load(checked(b['coordinates']['alignment_check']))
    fit=measurement.similarity_fit(af,bf);check=measurement.alignment_check(ac,bc,fit)
    # Same heldout IDs, deterministic stable-ID tie resolution within the panel.
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');ids=np.load(checked(er['alignment']['alignment_check']))['ids']
    def neighbors(x):
        tree=cKDTree(x);d,ix=tree.query(x,k=17,workers=1);out=[]
        for i in range(len(x)):
            radius=float(np.nextafter(d[i,-1],np.inf));c=np.asarray(tree.query_ball_point(x[i],radius),np.int64);c=c[c!=i]
            dist=np.sum((x[c].astype(np.float64)-x[i].astype(np.float64))**2,axis=1);order=np.lexsort((ids[c],dist));out.append(c[order[:15]])
        return np.asarray(out)
    na,nb=neighbors(ac),neighbors(bc);overlap=np.asarray([len(np.intersect1d(x,y))/15 for x,y in zip(na,nb)])
    out=ROOT/'geometry';out.mkdir(exist_ok=True);name=f'{ds}-u{u}-{label}';arr=out/(name+'.npz')
    np.savez_compressed(arr,ids=ids,normalized_drift=check['normalized_drift'],native_normalized_drift=check['native_normalized_drift'],neighbor_overlap=overlap)
    immutable(out/(name+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,update=u,contrast=label,projections=bindings,models=[m['model'] for m in models],
        alignment=observed_training.clean(fit),normalized_rms=check['normalized_rms'],reference_rms_radius=check['reference_rms_radius'],reflection=check['reflection'],
        native_normalized_rms=float(np.sqrt(np.mean(check['native_normalized_drift']**2))),quantile_levels=[0,.1,.5,.9,.95,.99,1],
        aligned_movement_quantiles=np.quantile(check['normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist(),native_movement_quantiles=np.quantile(check['native_normalized_drift'],[0,.1,.5,.9,.95,.99,1]).tolist(),
        mean_neighbor_overlap=float(overlap.mean()),neighbor_overlap_quantiles=np.quantile(overlap,[0,.1,.5,.9,.95,.99,1]).tolist(),per_point=bind(arr),
        scope='Fixed fitted models; transform fitted on separate alignment-fit population. This is parameter/support sensitivity, not seed/draw universality.',completed_utc=now()))



if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
