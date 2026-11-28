"""P2B: context target ambiguity and exact two-target/consensus control."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/context-disagreement-v1.json'
OUT=ROOT/'reports/context-disagreement-v1.json'


def register():
    target=ROOT/'registrations/local-teacher-quality-v1.json'
    assert read(target)['status']=='registered'
    immutable(REG,dict(status='registered',experiment_id='BDS-P2B-context-disagreement-v1',
        created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        portfolio=bind(ROOT/'registrations/portfolio-v1.json'),teacher_registration=bind(target),
        teacher_report=str(ROOT/'reports/local-teacher-quality-v1.json'),
        hypothesis='Different source contexts can prescribe different relationships among the same fitted IDs. Quantify this before attributing a student failure to architecture or claiming that agreement adds a new signal.',
        roles='Views0/1 are target producers. View2 is a held-out context seed. Fit-anchor contexts alone calibrate scale. Validation-anchor contexts and view2 supply diagnostics, never calibration or student fitting.',
        targets='On common fitted reference IDs (exclude inserted anchor), form row-normalized1/(1+(distance/s)^2) affinities with zero diagonal. For each context size, s is the median over per-context median pairwise teacher distances using fit anchors and views0/1 only. Parent uses its analogous training-only scale.',
        primary='Paired mean JS divergence between target views0/1. Parent relationship disagreement is exactly zero at fixed shared IDs. Useful ambiguity is not implied by nonzero JS; inspect P2A teacher quality separately.',
        secondary=['relative pair-distance disagreement','similarity-aligned coordinate disagreement, secondary only',
            'held-out view2 KL to view0 versus to the exact view0/view1 mean target',
            'context-size and fit/validation split; shared-ID counts and full distributions'],
        equivalence='Average KL(p0||q) and KL(p1||q) equals KL((p0+p1)/2||q) plus a q-independent constant. Test two distinct q choices numerically. With shared deterministic pointwise outputs, self-consistency is identically zero and is not an intervention.',
        uncertainty='10000 anchor-family bootstrap draws;95% descriptive intervals. Fixed teacher optimizer seed, so this identifies context sensitivity for that recipe, not seed-independent irreducible ambiguity.',
        stopping='One target diagnostic. If optimizer sensitivity could explain conflict, one separate fixed-context/two-seed diagnostic may be admitted later; no teacher or student parameter sweep.',
        forecast=dict(gpu_hours=0,cpu_core_hours=.3,hard_wall_seconds=900,threads=2,memory_gib=6,storage_gib=.1)))
    enqueue(spec('context-disagreement-v1',MODULE+'.context_disagreement',['run'],threads=2,
        memory=6,seconds=900,disk=.1,outputs=[OUT],card='P2B',
        experiment='BDS-P2B-context-disagreement-v1',registration=REG,
        sources=[__file__,Path(__file__).with_name('common.py')]),dependencies=['local-teacher-quality-v1'])


def distances(z):
    z=np.asarray(z,np.float64)
    return np.sqrt(((z[:,None]-z[None,:])**2).sum(-1))


def scale(z):
    d=distances(z);return float(np.median(d[np.triu_indices(len(z),1)]))


def affinity(z,s):
    p=1/(1+(distances(z)/max(s,1e-12))**2)
    np.fill_diagonal(p,0)
    return p/p.sum(axis=1,keepdims=True)


def kl(p,q):
    mask=p>0
    return float(np.sum(p[mask]*np.log(p[mask]/q[mask]))/len(p))


def interval(values):
    from .local_teachers import paired_interval
    return paired_interval(values,2026102704)


def run():
    from scipy.linalg import orthogonal_procrustes
    started=time.monotonic();r=read(REG);checked(r['source']);checked(r['teacher_registration'])
    t=read(r['teacher_report']);assert t['status']=='complete'
    tr=read(checked(t['registration']));p=read(checked(tr['substrate']))
    pr=read(checked(p['registration']));parent=np.load(checked(pr['parent_train_coordinates']),mmap_mode='r')
    metadata=read(checked(p['arrays']['contexts_metadata']))
    rec={v['index']:v for v in t['records']}
    calibration={};learned={};original={}
    for size in [32,256]:
        ts=[];ps=[]
        for m in metadata:
            if m['status']!='complete' or m['role']!='fit' or m['size']!=size:continue
            for i in m['context_indices'][:2]:
                with np.load(checked(rec[i]['arrays'])) as a:
                    ts.append(scale(a['teacher_reference_coordinates']))
                    ps.append(scale(parent[a['rows'][1:]]))
        learned[size]=float(np.median(ts));original[size]=float(np.median(ps))
        calibration[str(size)]=dict(teacher_median_scale=learned[size],parent_median_scale=original[size],training_views=len(ts))
    rows=[];max_error=0.
    for m in metadata:
        if m['status']!='complete':continue
        arrays=[]
        for i in m['context_indices']:
            with np.load(checked(rec[i]['arrays'])) as a:
                arrays.append({k:a[k] for k in ['rows','teacher_reference_coordinates']})
        common=sorted(set(arrays[0]['rows'][1:])&set(arrays[1]['rows'][1:])&set(arrays[2]['rows'][1:]))
        z=[]
        for a in arrays:
            lookup={int(v):i for i,v in enumerate(a['rows'][1:])}
            z.append(a['teacher_reference_coordinates'][[lookup[v] for v in common]])
        size=m['size'];probs=[affinity(v,learned[size]) for v in z]
        mean=(probs[0]+probs[1])/2
        js=(kl(probs[0],mean)+kl(probs[1],mean))/2
        q=affinity(parent[common],original[size])
        uniform=np.ones_like(q);np.fill_diagonal(uniform,0);uniform/=uniform.sum(1,keepdims=True)
        constants=[(kl(probs[0],v)+kl(probs[1],v))/2-kl(mean,v) for v in [q,uniform]]
        error=abs(constants[0]-constants[1]);max_error=max(max_error,error)
        assert error<1e-12 and abs(constants[0]-js)<1e-12
        a=z[0].astype(np.float64)-np.mean(z[0],axis=0);b=z[1].astype(np.float64)-np.mean(z[1],axis=0)
        a/=max(np.linalg.norm(a),1e-12);b/=max(np.linalg.norm(b),1e-12)
        rotation,_=orthogonal_procrustes(a,b)
        aligned=float(np.linalg.norm(a@rotation-b))
        tri=np.triu_indices(len(common),1)
        d0=distances(z[0])[tri]/learned[size];d1=distances(z[1])[tri]/learned[size]
        relative=float(np.mean(np.abs(d0-d1)/np.maximum((d0+d1)/2,1e-12)))
        one=kl(probs[2],probs[0]);consensus=kl(probs[2],mean)
        rows.append(dict(role=m['role'],anchor=m['anchor'],size=size,shared_reference_ids=len(common),
            js=js,relative_distance_disagreement=relative,aligned_disagreement=aligned,
            heldout_single_target_kl=one,heldout_consensus_kl=consensus,
            heldout_consensus_gain=one-consensus,consensus_identity_error=error,
            parent_context_disagreement=0.0))
    summary=[]
    for role in ['fit','validation']:
        for size in [32,256]:
            selected=[v for v in rows if v['role']==role and v['size']==size]
            keys=['js','relative_distance_disagreement','aligned_disagreement',
                'heldout_single_target_kl','heldout_consensus_kl','heldout_consensus_gain']
            summary.append(dict(role=role,size=size,anchors=len(selected),
                shared_id_range=[min(v['shared_reference_ids'] for v in selected),max(v['shared_reference_ids'] for v in selected)],
                metrics={k:interval([v[k] for v in selected]) for k in keys}))
    dest=ROOT/'targets/context-disagreement-v1.json';immutable(dest,rows)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        teacher_report=bind(r['teacher_report']),calibration=calibration,per_context=bind(dest),summary=summary,
        equivalence=dict(max_abs_error=max_error,passed=max_error<1e-12,
            meaning='Unweighted two-teacher forward-KL supervision and exact mean-target supervision have identical student gradients. A separate agreement benefit requires a different structural intervention.'),
        decisions=dict(validity='Shared fitted IDs; held-out third context seed; training-only scales.',
            mechanism='Context variation quantified for a fixed teacher recipe. Quality and optimizer-seed sensitivity remain separate.',
            utility='No student quality conclusion from target disagreement alone.',promotion='not_assessed'),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))
    print(json.dumps(dict(status='complete',summary=summary)),flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
