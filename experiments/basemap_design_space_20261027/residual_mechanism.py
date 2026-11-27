"""Bounded post-result diagnostic of residual translation and saturation."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/residual-translation-diagnostic-v1.json'
OUT=ROOT/'reports/residual-translation-diagnostic-v1.json'


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-P1-A-translation-diagnostic-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        observed_result=bind(ROOT/'reports/p1-useful-detail-v1.json'),
        projection=bind(ROOT/'reports/p1-projection-v1.json'),
        fit=bind(ROOT/'fits/p1-residual-v1/fit.json'),substrate=bind(ROOT/'reports/pilot-substrate-v1.json'),
        question='Does nearly constant displacement reflect a global translation with little deformation, and is the bounded output saturated on training or validation rows?',
        hypotheses=dict(translation='More than99% of displacement squared energy explained by its mean vector indicates a mostly translation solution; pair-distance changes must corroborate.',
            saturation='More than95% of output components with absolute tanh output>.95 supports output-bound saturation. Low saturation does not establish adequate optimization or capacity.'),
        design='Use all saved exposed queries and1M references at both checkpoints, also matched flat controls. Subtract the reference mean displacement only for the secondary deformation diagnostic; native movement remains primary. No rigid rotation/scale fit. Fixed seeded65536 reference pairs, with distance ratios reported separately from absolute changes.',
        training_probe='Final residual MLP only, on8192 evenly spaced fit rows and8192 validation rows. Same FP32 normalized cached inputs, CPU, no parent forward or updates. Measure activation spread, logit/tanh saturation and output variation.',
        stopping='One saved-artifact/CPU-forward diagnostic. No new fit, optimizer tuning or gate change; at most600s wall,4threads,0.05GiB output.',
        limits='Post-result mechanism investigation; not independent confirmation. Translation invariance of pairwise objectives does not identify why this particular optimizer reached near-constant outputs.'))
    enqueue(spec('residual-translation-diagnostic-v1',MODULE+'.residual_mechanism',['run'],threads=4,
        memory=4,seconds=600,disk=.05,outputs=[OUT],card='P1',experiment='BDS-P1-A-translation-diagnostic-v1',
        registration=REG,sources=[__file__,Path(__file__).with_name('common.py')],category='screen_diagnostic'))


def describe(x):
    return dict(mean=float(np.mean(x)),rms=float(np.sqrt(np.mean(np.square(x)))),
        quantiles=np.quantile(x,[0,.05,.5,.95,.99,1]).tolist(),levels=[0,.05,.5,.95,.99,1])


def run():
    import torch
    from torch import nn
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(REG);checked(r['source'])
    p=read(checked(r['projection']));maps=p['maps']
    base={role:np.load(checked(b)).astype(np.float64) for role,b in maps['parent'].items()}
    rng=np.random.default_rng(2026102707)
    left=rng.integers(len(base['ref_heldout']),size=65536);right=rng.integers(len(base['ref_heldout']),size=65536)
    olddist=np.linalg.norm(base['ref_heldout'][left]-base['ref_heldout'][right],axis=1)
    nonzero=olddist>0
    results={}
    for arm,bindings in maps.items():
        if arm=='parent':continue
        coords={role:np.load(checked(b)).astype(np.float64) for role,b in bindings.items()}
        delta=coords['ref_heldout']-base['ref_heldout'];mean=delta.mean(0)
        role_metrics={}
        for role,z in coords.items():
            d=z-base[role];energy=np.mean(np.sum(d*d,axis=1));centered=d-mean
            role_metrics[role]=dict(mean_displacement=d.mean(0).tolist(),native_movement=describe(np.linalg.norm(d,axis=1)),
                movement_after_reference_translation=describe(np.linalg.norm(centered,axis=1)),
                translation_explained_energy=1-float(np.mean(np.sum(centered*centered,axis=1))/energy) if energy>0 else None)
        dist=np.linalg.norm(coords['ref_heldout'][left]-coords['ref_heldout'][right],axis=1)
        results[arm]=dict(roles=role_metrics,pairs=dict(count=len(left),zero_parent_distances=int((~nonzero).sum()),
            absolute_distance_change=describe(np.abs(dist-olddist)),relative_distance_change=describe(np.abs(dist[nonzero]/olddist[nonzero]-1))))
    f=read(checked(r['fit']));artifact=torch.load(checked(f['model']),map_location='cpu',weights_only=False)
    state={k.removeprefix('residual.'):v for k,v in artifact['model_state_dict'].items() if k.startswith('residual.')}
    net=nn.Sequential(nn.Linear(768,512),nn.SiLU(),nn.Linear(512,512),nn.SiLU(),nn.Linear(512,2))
    net.load_state_dict(state);net.eval();torch.set_num_threads(4)
    substrate=read(checked(r['substrate']));probes={}
    with torch.inference_mode(),threadpool_limits(limits=4):
        for role in ['fit','validation']:
            a=np.load(checked(substrate['arrays'][role+'.vectors.f32']),mmap_mode='r')
            positions=np.linspace(0,len(a)-1,8192,dtype=np.int64);x=torch.from_numpy(np.asarray(a[positions]))
            h=net[:4](x);logit=net[4](h);out=torch.tanh(logit);d=(out*artifact['bound']).numpy()
            probes[role]=dict(rows=len(x),mean_displacement=d.mean(0).tolist(),
                mean_hidden_feature_std=float(h.std(0).mean()),hidden_feature_std_quantiles=torch.quantile(h.std(0),torch.tensor([0.,.5,.95,1.])).tolist(),
                output_std=d.std(0).tolist(),logit_abs_quantiles=np.quantile(np.abs(logit.numpy()),[0,.5,.95,.99,1]).tolist(),
                tanh_abs_quantiles=np.quantile(np.abs(out.numpy()),[0,.5,.95,.99,1]).tolist(),
                bound_saturated_component_fraction=float((out.abs()>.95).float().mean()))
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),maps=results,
        training_validation_probes=probes,decisions=dict(validity='Saved exact same-path coordinates; no new outcomes, training or alignment-dependent utility gate.',
        mechanism='Mean translation, remaining deformation and output saturation measured separately. Optimizer or loss causes are not identified by this diagnostic alone.',
        utility='Original P1 useful-margin decision unchanged.',promotion='not_assessed'),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
