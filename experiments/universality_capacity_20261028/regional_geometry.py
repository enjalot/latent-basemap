"""Separate region relocation from within-region geometric disagreement."""
from .common import *
from .jobs import spec,enqueue
from . import measurement,contrasts,observed_training
import numpy as np
import sys,time

REG=ROOT/'registrations/U1-regional-geometry-v1.json'


def register():
    files=[__file__,measurement.__file__,contrasts.__file__,observed_training.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U1-regional-geometry-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        motivation='Exposed width-at4M geometry shows large global alignment residuals despite substantial check-panel neighbor overlap. This is a new exploratory mechanism diagnostic, not an untouched confirmation.',
        question='Is geometric disagreement mostly relocation of source-defined regions, or does it persist within those regions?',
        roster='All initial width/support pairs at Wshort/Wlong in both spaces, plus both large-minus-medium Wshort pairs. No outcome-based subset of regions or models.',
        regions='The64 source centroids were fitted earlier only on calibration vectors. Assign independent alignment-fit/check source vectors by nearest squared Euclidean centroid in FP64, stable lowest-index ties. Require at least32alignment-fit and16alignment-check points per region; report unsupported coverage and compare all residuals on the identical supported subset.',
        transforms='Global reflected similarity fit on alignment-fit only. Then (a) one region translation after global alignment and (b) one independent region reflected similarity, again fitted only on alignment-fit. Evaluate both on alignment-check and normalize by the original full-check reference-map RMS radius.',
        interpretation='Region-specific transforms diagnose freedom of placement and local deformation. They are not a new continuous display or serving model; allowing more transforms is explicitly additional flexibility. Source regions are geometric, not semantic labels. Alignment-check was already exposed as development and is not confirmation.',
        controls='Synthetic region-specific rotations/scales/translations must be recovered on heldout points, and within-region permutations must retain large residual. Same-support residual masks and full coverage accounting prevent apparent gains by dropping difficult points.',
        forecast=dict(each_seconds=600,threads=2,memory_gib=4,disk_gib=.01)))
    enqueue(spec('18-regional-geometry-qualification',MODULE+'.regional_geometry',['qualify'],threads=2,memory=2,seconds=300,disk=.001,outputs=[ROOT/'reports/regional-geometry-qualification-v1.json'],card='U0',experiment='UC-U1-regional-geometry-v1',registration=REG,sources=files,category='preparation'))
    for ds in ['openalex','monet']:
        keys=[f'{ds}-u{u}-{label}' for u in [323102,650874] for label in list(contrasts.CONTRASTS)[:4]]+[f'{ds}-u323102-large_width_at_1m']
        for key in keys:
            enqueue(spec('19-regional-'+key,MODULE+'.regional_geometry',['run',key],threads=2,memory=4,seconds=600,disk=.01,outputs=[ROOT/'regional-geometry'/(key+'.json')],card='U1',experiment='UC-U1-regional-geometry-v1',registration=REG,sources=files),
                [dict(path=str(ROOT/'geometry'/(key+'.json')),status='complete'),dict(path=str(ROOT/'reports/regional-geometry-qualification-v1.json'),status='complete')])


def apply(x,fit):return (x-fit['candidate_mean'])@fit['rotation']*fit['scale']+fit['reference_mean']


def analyze(af,bf,ac,bc,lf,lc):
    af,bf,ac,bc=[np.asarray(v,np.float64) for v in [af,bf,ac,bc]]
    fit=measurement.similarity_fit(af,bf);gf=apply(bf,fit);gc=apply(bc,fit);radius=np.sqrt(np.mean(np.sum((ac-ac.mean(0))**2,axis=1)));assert radius>0
    translation=np.full_like(bc,np.nan);regional=np.full_like(bc,np.nan);mask=np.zeros(len(ac),bool);records=[]
    for label in range(64):
        fi=np.flatnonzero(lf==label);ci=np.flatnonzero(lc==label);record=dict(region=label,fit_points=len(fi),check_points=len(ci))
        if len(fi)<32 or len(ci)<16:record['status']='unsupported';records.append(record);continue
        shift=af[fi].mean(0)-gf[fi].mean(0);translation[ci]=gc[ci]+shift;local=measurement.similarity_fit(af[fi],bf[fi]);regional[ci]=apply(bc[ci],local);mask[ci]=True
        record.update(status='supported',global_rms=float(np.sqrt(np.mean(np.sum((ac[ci]-gc[ci])**2,axis=1)))/radius),
            translation_rms=float(np.sqrt(np.mean(np.sum((ac[ci]-translation[ci])**2,axis=1)))/radius),
            regional_similarity_rms=float(np.sqrt(np.mean(np.sum((ac[ci]-regional[ci])**2,axis=1)))/radius),
            learned_translation_over_radius=float(np.linalg.norm(shift)/radius),local_scale=local['scale'],local_reflection=local['reflection'])
        records.append(record)
    assert mask.any();displacement={}
    for key,v in [('global',gc),('region_translation',translation),('region_similarity',regional)]:displacement[key]=np.linalg.norm(v[mask]-ac[mask],axis=1)/radius
    return dict(supported_queries=int(mask.sum()),unsupported_queries=int((~mask).sum()),supported_fraction=float(mask.mean()),reference_full_check_rms=float(radius),
        supported_normalized_rms={k:float(np.sqrt(np.mean(v*v))) for k,v in displacement.items()},
        supported_displacement_quantiles={k:np.quantile(v,[0,.1,.5,.9,.95,.99,1]).tolist() for k,v in displacement.items()},regions=records),mask,displacement


def qualify():
    rng=np.random.default_rng(271028);labels=np.repeat(np.arange(8),128);x=rng.normal(size=(1024,2))+rng.normal(size=(8,2))[labels]*5;y=np.empty_like(x)
    for k in range(8):
        angle=.4*k;rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]);ix=labels==k;y[ix]=(x[ix]@rot)*(1+k/8)+np.array([k*2,-k])
    fit=np.arange(1024)%2==0;a,_,_=analyze(x[fit],y[fit],x[~fit],y[~fit],labels[fit],labels[~fit]);assert a['supported_normalized_rms']['region_similarity']<1e-12 and a['supported_normalized_rms']['global']>.1
    bad=y.copy()
    for k in range(8):
        ix=np.flatnonzero(labels==k);bad[ix]=bad[rng.permutation(ix)]
    b,_,_=analyze(x[fit],bad[fit],x[~fit],bad[~fit],labels[fit],labels[~fit]);assert b['supported_normalized_rms']['region_similarity']>.05
    immutable(ROOT/'reports/regional-geometry-qualification-v1.json',dict(status='complete',registration=bind(REG),heldout_piecewise_similarity_recovered=True,within_region_permutation_retains_residual=True,exact_fixture=a['supported_normalized_rms'],permuted_fixture=b['supported_normalized_rms'],completed_utc=now()))


def run(key):
    t=time.monotonic();p=ROOT/'geometry'/(key+'.json');g=read(p);ds=g['dataset'];models=[]
    for projection,model in zip(g['projections'],g['models']):
        pr=read(checked(projection));matches=[v for v in pr['models'].values() if v['model']['sha256']==model['sha256']];assert len(matches)==1;models.append(matches[0])
    sourcep=ROOT/'data'/ds/'source-regions-v1/complete.json';centers=np.load(checked(read(sourcep)['artifacts']))['centers'].astype(np.float64)
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');labels={};coords=[]
    for role in ['alignment_fit','alignment_check']:
        x=np.load(checked(er['alignment'][role]))['vectors'].astype(np.float64);dist=np.sum(x*x,axis=1)[:,None]+np.sum(centers*centers,axis=1)[None,:]-2*x@centers.T;labels[role]=np.argmin(dist,axis=1)
        coords.extend(np.load(checked(m['coordinates'][role])) for m in models)
    result,mask,displacement=analyze(*coords,labels['alignment_fit'],labels['alignment_check']);out=ROOT/'regional-geometry';out.mkdir(exist_ok=True);arr=out/(key+'.npz');np.savez_compressed(arr,source_regions=labels['alignment_check'],supported=mask,**displacement)
    immutable(out/(key+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,global_geometry=bind(p),source_regions=bind(sourcep),per_point=bind(arr),**result,
        validity='Separate alignment-fit/check IDs; all comparisons use identical supported-check points and one full reference-map radius.',
        mechanism='Region relocation versus remaining local deformation, under an explicitly more flexible diagnostic transform.',utility='No continuous map or serving transform proposed.',promotion='Not assessed; exposed development analysis.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
