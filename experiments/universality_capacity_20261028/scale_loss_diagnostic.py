"""Bounded explanation of rising relational loss alongside improving ranks."""
from .common import *
from .jobs import spec,enqueue
from . import main_fits,profiles,observed_training
import numpy as np
import sys,time

REG=ROOT/'registrations/U2-scale-loss-diagnostic-v1.json'


def register():
    files=[__file__,profiles.__file__,observed_training.__file__,main_fits.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U2-scale-loss-diagnostic-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in files],
        motivation='Six completed full fits show improving late calibration B15 while the fixed-panel balanced relation loss rises. The panel positive neighbors are defined among16384 references, unlike training graph neighbors among1M/4M. This new diagnostic was motivated by exposed calibration curves, not confirmation.',
        hypothesis='Global dilation may worsen the coarse-panel positive calibration loss while improving distance ranks. If a single scalar adjustment removes the heldout loss deterioration, raw loss alone is not evidence of declining representational ordering.',
        roster='All registered2D small/medium full fits, both native16D fits and both large Wshort prefixes. Use every saved curve, retaining each original checkpoint and raw score. No candidate selection or changed fit.',
        procedure='At each checkpoint fit one positive uniform map scale on the first128 fixed calibration queries to minimize balanced positive/negative UMAP-kernel BCE. Bounded scalar log-scale in log(.01)..log(100), at most80iterations, tolerance1e-6. Evaluate the fixed last128 calibration queries separately; also apply that same scalar to the fitted panel without refitting.',
        readouts='Raw positive/negative losses, map RMS radius, fitted scale, calibrated heldout loss, and original B15 curve. Compare75%-to100% changes when available with2000paired family bootstrap intervals. Uniform scaling preserves Euclidean rank mathematically; no modified retrieval outcome is substituted into the primary experiment.',
        limits='This diagnoses the fixed-panel loss proxy. It does not identify the full training objective, prove convergence, repair the model, or show that global scaling explains all changed neighbors. Original stopping gates remain unchanged.',
        forecast=dict(each_seconds=300,threads=2,host_gib=2,disk_gib=.01)))
    names=[c['id'] for c in read(main_fits.REG)['cells']]+[f'{ds}-A4000000-w1024-d16-s42' for ds in ['openalex','monet']]
    for name in names:
        enqueue(spec('19-scale-loss-'+name,MODULE+'.scale_loss_diagnostic',['run',name],threads=2,memory=2,seconds=300,disk=.01,
            outputs=[ROOT/'scale-diagnostics'/(name+'.json')],card='U2',experiment='UC-U2-scale-loss-diagnostic-v1',registration=REG,sources=files),
            [dict(path=str(SECONDARY/'fits'/name/'fit.json'),status='complete')])


def run(name):
    from scipy.optimize import minimize_scalar
    t=time.monotonic();r=read(REG)
    for b in r['sources']:checked(b)
    folder=SECONDARY/'fits'/name;fit=read(folder/'fit.json');ds=name.split('-')[0];panels=read(ROOT/'data'/ds/'learning-panels-v2/complete.json')['panels']
    relations={k:dict(np.load(checked(v['relations']))) for k,v in panels.items()};er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']));ca=er['query_ranges']['calibration'][0];families=q['families'][ca:ca+256]
    a=float(fit['constructor']['a']);b=float(fit['constructor']['b']);curves=[];per={}
    def losses(z,rel,log_scale):
        factor=np.exp(2*log_scale);pos=np.sum((z[rel['positive_queries']]-z[rel['positive_positions']])**2,axis=1)*factor
        neg=np.sum((z[:256,None,:]-z[rel['negative_positions']])**2,axis=2)*factor
        qp=1/(1+a*pos**b);qn=1/(1+a*neg**b)
        pl=np.bincount(rel['positive_queries'],weights=-np.log(np.clip(qp,1e-12,1))*rel['positive_weights'],minlength=256)/15
        nl=-np.log(np.clip(1-qn,1e-12,1)).mean(1);return pl,nl,(pl+nl)/2
    for p in sorted((folder/'curves').glob('u*.json')):
        c=read(p);u=c['successful_updates'];arrays={k:dict(np.load(checked(v['per_query']))) for k,v in c['panels'].items()};z=arrays['calibration']['coordinates'].astype(np.float64)
        def objective(ls):return float(losses(z,relations['calibration'],ls)[2][:128].mean())
        opt=minimize_scalar(objective,bounds=(np.log(.01),np.log(100)),method='bounded',options=dict(maxiter=80,xatol=1e-6));assert opt.success
        panels_out={}
        for label,values in arrays.items():
            zz=values['coordinates'].astype(np.float64);pl,nl,raw=losses(zz,relations[label],0);_,_,adjusted=losses(zz,relations[label],float(opt.x))
            np.testing.assert_allclose(raw,values['relation_error'],rtol=1e-12,atol=1e-12)
            radius=float(np.sqrt(np.mean(np.sum((zz-zz.mean(0))**2,axis=1))))
            panels_out[label]=dict(rms_radius=radius,raw_positive_loss=float(pl.mean()),raw_negative_loss=float(nl.mean()),raw_balanced_loss=float(raw.mean()),
                raw_heldout_half_loss=float(raw[128:].mean()),scaled_heldout_half_loss=float(adjusted[128:].mean()),original_mean_B15=float(values['recall'][:,0].mean()))
            per[f'{label}-u{u}-raw']=raw;per[f'{label}-u{u}-scaled']=adjusted
        curves.append(dict(successful_updates=u,source=bind(p),fitted_calibration_scale=float(np.exp(opt.x)),scalar_function_evaluations=int(opt.nfev),panels=panels_out))
    curves.sort(key=lambda c:c['successful_updates']);comparison=None
    if any(c['successful_updates']==488156 for c in curves) and any(c['successful_updates']==650874 for c in curves):
        raw=per['calibration-u650874-raw'][128:]-per['calibration-u488156-raw'][128:];adjusted=per['calibration-u650874-scaled'][128:]-per['calibration-u488156-scaled'][128:]
        comparison=dict(raw_late_heldout_loss_change=profiles.mean_intervals(raw[:,None],families[128:]),scale_adjusted_late_heldout_loss_change=profiles.mean_intervals(adjusted[:,None],families[128:]),
            scope='Both scalars fit only the first128calibration queries at their respective checkpoints; latter128evaluate loss. No dev, confirmation, model training or primary gate changed.')
    out=ROOT/'scale-diagnostics';out.mkdir(exist_ok=True);arr=out/(name+'.npz');np.savez_compressed(arr,**per)
    immutable(out/(name+'.json'),dict(status='complete',registration=bind(REG),fit=bind(folder/'fit.json'),dataset=ds,cell=name,curves=curves,late_comparison=comparison,per_query=bind(arr),
        validity='Recomputed raw loss matches every saved diagnostic exactly within1e-12; scalar fit/check query split fixed prospectively.',
        mechanism='Global size versus relational ordering in a coarse-panel calibration proxy.',utility='Diagnostic explanation only; fitted models and retrieval profiles unchanged.',promotion='Not assessed.',elapsed_seconds=time.monotonic()-t,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
