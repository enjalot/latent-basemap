"""Training-only shared substrate for an identifiable two-learned-scale study."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/scale-student-data-v2.json'
OUT=ROOT/'reports/scale-student-data-v2.json'
FOLDER=ROOT/'data/scale-student-v2'


def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-P1-B-data-v2',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),supersedes_failed=bind(ROOT/'registrations/scale-student-data-v1.json'),
        repair='The v1 preparation encountered a constant parent or teacher context and propagated an undefined positive-distance median. v2 assigns zero to a fully constant context, retains every context and target, and verifies final scales/targets are finite before writing. No quality gate, architecture, schedule or optimizer changed.',
        teacher=bind(ROOT/'reports/local-teacher-quality-v1.json'),
        substrate=bind(ROOT/'reports/pilot-substrate-v1.json'),roles=bind(ROOT/'reports/data-roles-v1.json'),
        training_contexts='Only fit-anchor contexts, view0, sizes256/32. Exclude each anchor from its own teacher fit. All internal-validation families were excluded during context construction. Teacher reference IDs form the actual student supervised support, which can extend beyond the262k anchor panel.',
        heldout_contexts='View2 for the same fit and validation-anchor rosters; no loss/calibration on these targets. External quality retains the already frozen1024 exposed queries and1M references.',
        normalization='Training-only per-feature mean/std from65536 evenly spaced fit rows after FP32 unit normalization; std floor1e-4. Residual gets standardized features; frozen overview continues to receive its original unit-normalized input. This is common to every architecture and not an isolated comparison with native P1-A.',
        scales='For each size, take median of per-context median positive pair distances, separately for teacher and parent, on fit-view0 only. Huber compares teacher_distance/teacher_scale with map_distance/parent_scale; fixed scales are never recalibrated on outcomes.',
        schedule=dict(seed=2026102772,updates=16384,checkpoints=[8192,16384],pairs_per_update=512,
            levels='Alternate medium256 and fine32; one uniformly selected fit-view0 context each update, independent uniform distinct pairs with replacement.',
            anchors='512 evenly spaced fit rows;32 uniformly sampled fixed-anchor rows per update, identical across architectures.'),
        architecture_plan='Static512, independent512 per level, shared512 with32D learned scale embedding, width521 static, independent311 per level. Shared/width/independent311 total counts differ by<0.04%; exact counts and per-query cost must be reported. All residual outputs are bounded tanh and zero-initialized.',
        objective_plan='Normalized-distance Huber(delta=.1) plus.001 mean squared anchor displacement divided by bound squared. AdamW lr3e-4,weight_decay.01, cosine common16384 horizon; no AMP/TF32. Frozen overview is exact. No context encoder or eligibility filtering.',
        stopping='Fixed substrate and schedule only; qualification and forecast required before student fitting. No hyperparameter sweep.',
        forecast=dict(cpu_core_hours=.3,gpu_hours=0,hard_wall_seconds=600,threads=4,memory_gib=8,storage_gib=.8)))
    enqueue(spec('scale-student-data-v2',MODULE+'.scale_student_data_v2',['run'],threads=4,memory=8,
        seconds=600,disk=.8,outputs=[OUT],card='P1',experiment='BDS-P1-B-data-v2',registration=REG,
        sources=[__file__,Path(__file__).with_name('common.py')]))


def normalize(x):
    a=np.asarray(x,np.float32);return a/np.linalg.norm(a,axis=1,keepdims=True)


def run():
    from scipy.spatial.distance import pdist
    from threadpoolctl import threadpool_limits
    started=time.monotonic();r=read(REG);checked(r['source']);t=read(checked(r['teacher']))
    p=read(checked(r['substrate']));pr=read(checked(p['registration']));roles=read(checked(r['roles']))
    raw=np.load(checked(pr['gathered_vectors']),mmap_mode='r')
    base=np.load(checked(pr['parent_train_coordinates']),mmap_mode='r')
    fit=np.load(checked(roles['arrays']['fit.parent_positions']))
    anchors=fit[np.linspace(0,len(fit)-1,512,dtype=np.int64)]
    contexts=[];teacher_scales={32:[],256:[]};parent_scales={32:[],256:[]}
    for record in t['records']:
        if record['role']!='fit' or record['view']!=0:continue
        with np.load(checked(record['arrays'])) as a:
            rows=a['rows'][1:].astype(np.int64);z=a['teacher_reference_coordinates'].astype(np.float64)
        size=record['size'];td=pdist(z);bd=pdist(np.asarray(base[rows],np.float64))
        teacher_scales[size].append(float(np.median(td[td>0])) if np.any(td>0) else 0.)
        parent_scales[size].append(float(np.median(bd[bd>0])) if np.any(bd>0) else 0.)
        contexts.append(dict(index=record['index'],size=size,anchor=record['anchor'],rows=rows,z=z))
    assert len(contexts)==256
    constant_context_counts={str(s):dict(teacher=sum(v==0 for v in teacher_scales[s]),parent=sum(v==0 for v in parent_scales[s])) for s in [32,256]}
    teacher_scales={s:float(np.median(v)) for s,v in teacher_scales.items()}
    parent_scales={s:float(np.median(v)) for s,v in parent_scales.items()}
    assert all(np.isfinite(v) and v>0 for d in [teacher_scales,parent_scales] for v in d.values())
    union=np.unique(np.concatenate([anchors]+[c['rows'] for c in contexts]))
    validation=np.load(checked(roles['arrays']['validation.parent_positions']))
    assert not np.intersect1d(union,validation).size
    FOLDER.mkdir(parents=True,exist_ok=False)
    with threadpool_limits(limits=4):
        sample=fit[np.linspace(0,len(fit)-1,65536,dtype=np.int64)]
        x=normalize(raw[sample]);mean=x.mean(0,dtype=np.float64).astype(np.float32)
        std=np.maximum(x.std(0,dtype=np.float64),1e-4).astype(np.float32)
        data=normalize(raw[union]);standard=(data-mean)/std
    np.savez(FOLDER/'feature-transform.npz',mean=mean,std=std,fit_parent_positions=sample)
    arrays=dict(parent_positions=union,unit_features=data,standard_features=standard,
        parent_coordinates=np.asarray(base[union],np.float32),anchor_indices=np.searchsorted(union,anchors))
    for name,a in arrays.items():np.save(FOLDER/(name+'.npy'),a)
    rng=np.random.default_rng(r['schedule']['seed']);steps=r['schedule']['updates'];batch=r['schedule']['pairs_per_update']
    pairs=np.empty((steps,batch,2),np.int32);target=np.empty((steps,batch),np.float32)
    anchor_indices=np.empty((steps,32),np.int32);context_indices=np.empty(steps,np.int32)
    levels=np.empty(steps,np.int8)
    for step in range(steps):
        size=256 if step%2==0 else 32;subset=[c for c in contexts if c['size']==size];c=subset[rng.integers(len(subset))]
        n=len(c['rows']);i=rng.integers(n,size=batch);j=rng.integers(n-1,size=batch);j+=j>=i
        pairs[step,:,0]=np.searchsorted(union,c['rows'][i]);pairs[step,:,1]=np.searchsorted(union,c['rows'][j])
        target[step]=np.linalg.norm(c['z'][i]-c['z'][j],axis=1)/teacher_scales[size]
        anchor_indices[step]=arrays['anchor_indices'][rng.integers(len(anchors),size=32)]
        context_indices[step]=c['index'];levels[step]=1 if size==256 else 2
    assert np.isfinite(target).all() and np.isfinite(standard).all()
    for name,a in [('pairs',pairs),('target_distances',target),('anchor_draws',anchor_indices),('context_draws',context_indices),('levels',levels)]:
        np.save(FOLDER/(name+'.npy'),a)
    context_description=[dict(index=c['index'],size=c['size'],anchor=c['anchor'],rows=len(c['rows'])) for c in contexts]
    write(FOLDER/'contexts.json',context_description)
    artifacts={p.stem:bind(p) for p in sorted(FOLDER.iterdir()) if p.is_file()}
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),artifacts=artifacts,
        rows=len(union),constant_context_counts=constant_context_counts,training_contexts=len(contexts),training_scales=dict(teacher=teacher_scales,parent=parent_scales),
        bound=p['training_coordinate_calibration']['residual_per_axis_bound'],
        standardized_feature_summary=dict(min_std=float(std.min()),max_std=float(std.max()),
            fit_mean_abs_max=float(np.max(np.abs(((x-mean)/std).mean(0)))),
            transform_fit_rows=len(sample)),
        exact_internal_validation_exclusion=True,pairs_per_level=int(steps*batch/2),
        context_exposure='Only fit-view0 reference pairs supervise; cached parent coordinates are the historical training projection, with exact endpoint overview checked separately at serving.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
