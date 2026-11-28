"""Paired, population-matched retrieval and density contrasts for R16."""
from .common import *
from . import negative_window_refinement as experiment
from . import negative_window_evaluation as evaluation
from .global_structure_core import family_summary
from .canonical_density_contrasts import paired as density_pair
from .stage_benchmarks import job
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
import numpy as np
import sys


REG=ROOT/'registrations/round16-negative-window-readout-v1.json'
BASE=evaluation.OUT/'comparisons'


def load(b):
    assert bind(b['path'])==b;return np.load(b['path'],mmap_mode='r')


def descriptor(rows,arm):
    scales=read(experiment.REG)['scales'];s=next(x for x in scales if x['rows']==rows)
    if arm=='baseline':
        raw=read(s['baseline_score']['path']);a=read(s['baseline_validation']['path'])['arrays'] if s['baseline_validation'] else raw['arrays']
        return dict(rows=rows,arm=arm,score=s['baseline_score']['path'],validation=s['baseline_validation'],arrays=a,
            density=str(ROOT/'reports/benchmark-density'/f'jina-fineweb-en-{rows}-U2-d'/'ref_heldout.json'))
    resolved='absolute_auto' if rows==2000000 and arm not in ['absolute_auto','global_auto'] else arm
    return dict(rows=rows,arm=arm,resolved_arm=resolved,score=str(evaluation.OUT/str(rows)/resolved/'summary.json'),
        density=str(evaluation.OUT/str(rows)/resolved/'ref_heldout-density.json'))


def checked(index):
    r=read(REG);assert r['source']==bind(Path(__file__)) and r['experiment']==bind(experiment.REG)
    for b in r['metric_sources']:assert bind(b['path'])==b
    return r,r['comparisons'][int(index)]


def arrays(d):
    s=read(d['score'])
    if d['arm']=='baseline':
        if d['validation']:
            v=read(d['validation']['path']);assert bind(d['validation']['path'])==d['validation'] and v['status']=='passed' and not v['failures']
            assert v['score']==bind(d['score'])
        a=d['arrays']
    else:
        assert s['status']=='complete' and s['registration']==bind(evaluation.REG) and s['scalar_ranks_and_top15_passed']
        a=s['arrays']
    keys=['recall','budget_labels','truth_offsets','truth_ids','truth_weights','requested_budget','full_reference_count_after_self_exclusion']
    return s,{k:load(a[k]) for k in keys}


def retrieval(index):
    reg,c=checked(index);sa,a=arrays(c['control']);sb,b=arrays(c['candidate'])
    for key in a:
        if key!='recall':np.testing.assert_array_equal(a[key],b[key])
    assert a['recall'].shape==b['recall'].shape==(4096,6)
    md=read(reg['metadata']['path'])['datasets']['jina-fineweb-en'];groups=load(md['groups']);delta=b['recall']-a['recall']
    cohorts={k:load(v).astype(str) for k,v in md['cohorts'].items()}
    m,t=_load_truth_panel(Path(read(experiment.REG)['scales'][0]['truth']['path']).parent)
    cuts=np.quantile(t['cutoff'],[.2,.4,.6,.8]);cohorts['source15_distance_quintile']=np.searchsorted(cuts,t['cutoff'],side='right').astype(str)
    details=[]
    for name,values in cohorts.items():
        for label in np.unique(values):
            take=values==label;families=len(np.unique(groups[take]));row=dict(field=name,label=str(label),queries=int(take.sum()),families=families,
                control=a['recall'][take].mean(0).tolist(),candidate=b['recall'][take].mean(0).tolist(),difference=delta[take].mean(0).tolist(),supported=families>=30)
            if families>=30:row['paired']=family_summary(delta[take],groups[take])
            details.append(row)
    zero=(b['recall'][:,0]==0).astype(float)-(a['recall'][:,0]==0).astype(float)
    immutable(BASE/(f'{int(index):02d}-retrieval.json'),dict(status='complete',registration=bind(REG),comparison=c,
        control=bind(c['control']['score']),candidate=bind(c['candidate']['score']),budget_labels=a['budget_labels'].tolist(),
        means=dict(control=a['recall'].mean(0).tolist(),candidate=b['recall'].mean(0).tolist()),paired=family_summary(delta,groups),
        B15_zero_fraction_difference=family_summary(zero[:,None],groups),cohorts=details,source_quintile_boundaries=cuts.tolist(),
        all_truth_weights_queries_and_budget_arrays_identical=True,source=bind(Path(__file__)),completed_utc=now()))
    print('R16 paired retrieval',index,c['label'],delta.mean(0).tolist(),flush=True)


def density(index):
    reg,c=checked(index);a,b=[read(c[k]['density']) for k in ['control','candidate']]
    assert a['status']==b['status']=='complete' and a['source_radii']==b['source_radii'] and a['reference_count']==b['reference_count']==1000000
    source=read(a['source_radii']['path']);assert bind(a['source_radii']['path'])==a['source_radii']
    for d in [a,b]:
        assert bind(d['registration']['path'])==d['registration'] and read(d['registration']['path'])['coordinates']==d['coordinates']
    h=load(source['radii']);x=load(a['map_radii']);y=load(b['map_radii']);positions=load(source['ids'])
    assert h.shape==x.shape==y.shape==positions.shape
    chosen=np.flatnonzero(h>.001)[:8000];value=density_pair(h[chosen],x[chosen],y[chosen])
    for d,estimate in zip([a,b],value['estimates'][:2]):
        if estimate is not None:np.testing.assert_allclose(estimate,d['density']['0.001']['spearman'],rtol=0,atol=1e-14)
    immutable(BASE/(f'{int(index):02d}-density.json'),dict(status='complete',registration=bind(REG),comparison=c,
        control=bind(c['control']['density']),candidate=bind(c['candidate']['density']),source_radii=a['source_radii'],paired=value,
        uncertainty='2000pairedIID-anchor draws with fresh ranks perdraw; fixedsourcepool andmaps. This isnot anidentity-family oroptimizer-seed interval.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('R16 paired density',index,value['estimates'],flush=True)


def stage():
    ex=read(experiment.REG);truths=[]
    for s in ex['scales']:
        m,a=_load_truth_panel(Path(s['truth']['path']).parent);truths.append(a)
    for a in truths[1:]:
        for key in truths[0]:np.testing.assert_array_equal(a[key],truths[0][key])
    arms=['absolute_auto','fraction_auto','fraction_absolute_prior','absolute_fraction_prior','global_auto'];pairs=[]
    def add(label,axis,left,right):
        pairs.append(dict(index=len(pairs),label=label,axis=axis,control=descriptor(*left),candidate=descriptor(*right)))
    for n in [524288,2000000,4000000]:
        add(f'{n}: restartedcontrol minus original','extra_optimizer_phase',(n,'baseline'),(n,'absolute_auto'))
        for arm in arms[1:]:
            if n==2000000 and arm!='global_auto':continue
            add(f'{n}: {arm} minus matchedcontrol','window_or_prior',(n,'absolute_auto'),(n,arm))
    for arm in arms:
        for a,b in [(524288,2000000),(2000000,4000000)]:add(f'{arm}: {b} minus {a}','support',(a,arm),(b,arm))
    assert len(pairs)==22
    metrics=[Path(__file__).with_name(name) for name in ['global_structure_core.py','canonical_density_contrasts.py']]
    for c in pairs:
        for kind in ['retrieval','density']:
            key='score' if kind=='retrieval' else 'density';output=BASE/(f"{c['index']:02d}-{kind}.json")
            job(f"r16-{kind}-contrast-{c['index']:02d}",[PYTHON,'-m',MODULE+'.negative_window_readout',kind,c['index']],
                seconds=600,threads=1,memory=3,disk=.02,outputs=[output],dependencies=[REG,c['control'][key],c['candidate'][key]],priority=95)
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),experiment=bind(experiment.REG),evaluation=bind(evaluation.REG),
        metadata=bind(ROOT/'registrations/public-dev-metadata-v1.json'),metric_sources=[bind(p) for p in metrics],comparisons=pairs,
        three_scale_truth_arrays_bitwise_identical=True,truths=[s['truth'] for s in ex['scales']],
        primary_contrasts='fraction_auto versusmatchedabsolute_auto at512K and4M;the2M comparison is an exact parameter alias,not a measuredreplicate.',
        other_contrasts='Original-versus-restart controls,force-prior factorial cells,globalnegativearm andmatchedsupport ladders arepredeclared descriptive contrasts. Allsixbudgets andfixedsource-onlydensitymask are retained.',
        uncertainty='Retrieval:2000pointwise pairedidentity-family draws;cohortintervals require30families. Density:2000pairedIID-anchor reranking draws. No multiple-comparison,method-selection,optimizer-seed orsample-selection adjustment.',
        protected_roles_opened=False,registered_utc=now()))
    print('R16 readout registered',len(pairs),'retrieval anddensity pairs')


if __name__=='__main__':{'stage':stage,'retrieval':retrieval,'density':density}[sys.argv[1]](*sys.argv[2:])
