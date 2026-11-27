"""Separate frozen insertion clumping from useful source-driven arrival movement."""
from .common import *
from .jobs import enqueue,spec
import sys
import time
import numpy as np

REG=ROOT/'registrations/growth-collision-diagnostic-v1.json'
OUT=ROOT/'reports/growth-collision-diagnostic-v1.json'


def register():
    from . import code_learning_screen
    from experiments.benchmark_20261019 import metrics,truth,density_curve_score_v4
    from experiments.openalex_scale48_20261024 import recall_budget_core
    immutable(REG,dict(status='registered',experiment_id='BDS-P6-collision-diagnostic-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
        source=bind(__file__),result=bind(ROOT/'reports/growth-coordinate-screen-v1.json'),
        original=bind(ROOT/'registrations/growth-coordinate-screen-v1.json'),preparation=bind(ROOT/'reports/growth-coordinate-preparation-v1.json'),
        frozen=bind(ROOT/'reports/growth-frozen-insertion-v1.json'),uncertainty=bind(code_learning_screen.__file__),
        metric=bind(metrics.__file__),truth_source=bind(truth.__file__),truth_loader=bind(density_curve_score_v4.__file__),inverse=bind(recall_budget_core.__file__),
        hypothesis='The hard-anchor gain may reflect more than breaking the35189 exact frozen-insertion duplicates. Compare a source-independent tiny perturbation with the already frozen hard-update endpoint.',
        intervention='All old coordinates remain bitwise fixed. Every new coordinate gets a uniform random direction of fixed radius.0001 times old-map p95 radius, seed2026102765. One fixed magnitude/seed, no sweep or fit. Same truth,queries,references and complete tie scoring.',
        decision='Paired95% conditional intervals for hard minus jitter and jitter minus frozen, old/new separately. If hard new B15 gain over jitter exceeds.005 with lower interval>.005, pure tiny tie-breaking is insufficient. Otherwise remain unresolved. This diagnostic never replaces the original99.1667% frontier gate.',
        profile_completion='Per-cohort inverse budgets, zero-tail intervals, source excess and exact full-population movement remain separate. Add full existing-edge weighted positive native loss and frozen8192 uniform negative probes, by old-old/new-new/cross edges; retained endpoints and jitter only.',
        stopping='One saved-artifact CPU diagnostic, no optimization. Hard300s,2threads,0GPU,.03GiB. Initial P6 diagnostic reserve.'))
    enqueue(spec('growth-collision-diagnostic-v1',MODULE+'.growth_collision_diagnostic',['run'],threads=2,memory=6,seconds=300,disk=.03,
        outputs=[OUT],card='P6',experiment='BDS-P6-collision-diagnostic-v1',registration=REG,category='screen_diagnostic',
        sources=[__file__,code_learning_screen.__file__,metrics.__file__,truth.__file__,density_curve_score_v4.__file__,recall_budget_core.__file__,Path(__file__).with_name('common.py')]))


def run():
    from threadpoolctl import threadpool_limits
    from .code_learning_screen import interval
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_scale48_20261024 import recall_budget_core
    started=time.monotonic();r=read(REG)
    for k in ['source','uncertainty','metric','truth_source','truth_loader','inverse']:checked(r[k])
    p=read(checked(r['preparation']));original=read(checked(r['original']));frozen=read(checked(r['frozen']));result=read(checked(r['result']))
    a={k:np.load(checked(p['artifacts'][k])) for k in ['old','new','oldmask','old_degree','fallback','query_positions','ids','identity_components']}
    qpos=a['query_positions'];groups=a['identity_components'][qpos];old=a['oldmask'];base=np.load(checked(frozen['coordinates']))
    rng=np.random.default_rng(2026102765);direction=rng.normal(size=(len(a['new']),2));direction/=np.linalg.norm(direction,axis=1,keepdims=True)
    amplitude=.0001*frozen['old_map_p95_radius'];jitter=base.copy();jitter[a['new']]+=(amplitude*direction).astype(np.float32)
    np.testing.assert_array_equal(jitter[old],base[old]);folder=ROOT/'targets/growth-collision-diagnostic-v1';folder.mkdir(exist_ok=False)
    path=folder/'jitter-coordinates.npy';np.save(path,jitter)
    pilot=read(checked(original['substrate']));x=np.load(checked(pilot['arrays']['fit.vectors.f32']),mmap_mode='r');meta,arrays=_load_truth_panel(checked(p['truth_full']).parent);truth={**meta,**arrays}
    cohorts={'old':old[qpos],'new':~old[qpos],'old_isolate':old[qpos]&(a['old_degree'][qpos]==0),'new_fallback':a['fallback'][qpos]}
    scores={};maps={'frozen':base,'jitter':jitter};profiles={};edges={}
    with threadpool_limits(limits=2):
        score=metrics.score_exact(jitter[qpos],jitter,a['ids'][qpos],a['ids'],truth,scaled_fractions=(.0001,.001,.01),query_source=x[qpos],reference_source=x,source_metric='cosine')
        inv=recall_budget_core.inverse(score);scorepath=folder/'jitter-scores.npz';np.savez(scorepath,**{k:v for k,v in score.items() if isinstance(v,np.ndarray)},**{'inverse-'+k:v for k,v in inv.items() if isinstance(v,np.ndarray)})
        scores['jitter']=dict(score)
        for k,v in inv.items():
            if isinstance(v,np.ndarray):scores['jitter']['inverse-'+k]=v
        for arm in ['frozen','global','hard','soft']:
            summary=read(checked(result['scores'][arm]));scores[arm]=dict(np.load(checked(summary['scores']['16384']['arrays'])))
            if arm!='frozen':maps[arm]=np.load(checked(read(ROOT/'fits'/f'growth-coordinate-{arm}-v1'/'fit.json')['maps']['16384']))
        for arm,s in scores.items():
            profiles[arm]={}
            for name,mask in cohorts.items():
                if not np.any(mask):continue
                inv={k:s['inverse-'+k][mask] for k in ['budgets','fractions','coverage','attainable']}
                profiles[arm][name]=dict(rows=int(mask.sum()),recall=interval(s['recall'][mask],groups[mask]),
                    zero_recovery=interval((s['recall'][mask]==0).astype(float),groups[mask]),inverse=recall_budget_core.describe(inv),
                    source_excess=metrics._distance_excess_summary(s['top15_source_distance_excess'][mask]),coverage_mean=float(s['coverage'][mask].mean()))
        e=np.load(checked(pilot['arrays']['fuzzy_edges']));src=e['sources'];dst=e['targets'];weight=e['weights'].astype(np.float64)
        masks={'old_old':old[src]&old[dst],'new_new':~old[src]&~old[dst],'cross':old[src]^old[dst]}
        rng=np.random.default_rng(2026102766);nl=rng.integers(len(base),size=8192);nr=rng.integers(len(base)-1,size=8192);nr+=nr>=nl
        for arm,z in maps.items():
            d2=np.sum((z[src].astype(np.float64)-z[dst])**2,axis=1);positive=np.log1p(1.9328083975541204*np.maximum(d2,1e-12)**.7904949734010681)
            nd2=np.sum((z[nl].astype(np.float64)-z[nr])**2,axis=1);q=1/(1+1.9328083975541204*np.maximum(nd2,1e-12)**.7904949734010681)
            edges[arm]=dict(weighted_positive_loss={k:float(np.sum(weight[m]*positive[m])/np.sum(weight[m])) for k,m in masks.items()},
                uniform_negative_loss=float(np.mean(-np.log(np.maximum(1-q,1e-7)))),exact_reference_collisions=len(z)-len(np.unique(z,axis=0)))
    contrasts={}
    for candidate,control in [('jitter','frozen'),('hard','jitter')]:
        for label,mask in [('old',old[qpos]),('new',~old[qpos])]:
            contrasts[f'{candidate} minus {control} {label}']=interval((scores[candidate]['recall']-scores[control]['recall'])[mask],groups[mask])
    c=contrasts['hard minus jitter new'];decision='tiny_tie_breaking_insufficient_to_explain_hard_gain' if c['ci95'][0][0]>.005 else 'unresolved_under_this_diagnostic'
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),jitter_coordinates=bind(path),jitter_scores=bind(scorepath),
        amplitude=amplitude,actual_max_new_displacement=float(np.linalg.norm(jitter[a['new']]-base[a['new']],axis=1).max()),exact_old_immobility=True,
        profiles=profiles,contrasts=contrasts,edge_residuals=edges,
        decisions=dict(validity='Same source truth/population and tie-aware scoring; fixed jitter, no fitting or outcome-selected amplitude.',
            mechanism=decision,utility='Original growth frontier gate unchanged; per-cohort profiles completed.',promotion='not_assessed'),
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
