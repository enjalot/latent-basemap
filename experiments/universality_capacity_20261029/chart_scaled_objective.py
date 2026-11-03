"""H43: one training-only calibration of the H41 ordering-loss coefficient."""
from .common import *
from . import chart_neighbor_objective as old
from .reference_identity_cache import clone
from .hierarchy_seams import features
from .window_population_evaluate import pair
from experiments.universality_capacity_20261028 import profiles
import numpy as np
import sys

parent=old.parent
REG=ROOT/'registrations/hierarchy-chart-scaled-objective-v1.json'
QUAL=ROOT/'reports/hierarchy-chart-scaled-objective-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-chart-scaled-objective-enrollment-v1.json'
EXPERIMENT='UC-B2-H43-chart-scaled-objective-v1'
CELLS={'scaled':dict(width=128,depth=2,updates=16384,seconds=1200,disk=.042)}


def directory(ds):return ROOT/'hierarchy'/ds/'chart-scaled-objective-v1'
def cell_dir(ds,cell='scaled'):assert cell in CELLS;return directory(ds)/cell
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    assert r['cells']==CELLS and r['coefficient_factor']==.1
    for ds in ('openalex','monet'):
        e=read(checked(r['scale_diagnostics'][ds]))['training_equal_parent_mean']
        beta=.1*(e['best_constant_MSE']-e['baseline_MSE'])/(e['baseline_BCE']-np.log(2.))
        assert beta==r['coefficients'][ds] and 0<beta<.01
    return r
def source_state(ds,count=1000000):return clone(old.source_state,registry=registry,directory=directory)(ds,count)
def load_model(path):return old.load_model(path)


def objective_for(beta):
    def objective(*args,coefficient=None):
        return old.objective(*args,coefficient=beta if coefficient is None else coefficient)
    return objective


def qualify():
    r=registry();records=[]
    for ds in ('openalex','monet'):
        output=ROOT/'reports'/f'chart-scaled-objective-qualification-{ds}-v1.json'
        beta=r['coefficients'][ds]
        def record(path,value):
            if Path(path)==output:value=dict(value,loss_coefficient=beta,coefficient_source=r['scale_diagnostics'][ds])
            immutable(path,value)
        clone(old.qualify,registry=registry,REG=REG,QUAL=output,objective=objective_for(beta),immutable=record)()
        assert read(output)['status']=='passed';records.append(bind(output))
    immutable(QUAL,dict(status='passed',registration=bind(REG),coefficients=r['coefficients'],records=records,
        scope='Two numericalfixtures atactual prospectivelyderivedcoefficients, notscientificfit/drawreplication. Samezero-coefficient/sampling/tie/resume/canonicalcontrols asH41.',completed_utc=now()))


def targets(ds):
    r=registry();out=directory(ds);out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status']!='passed':immutable(out/'target-attempt.json',dict(status='complete',scientific_status='unresolved',reason='Qualification unavailable',registration=bind(REG),completed_utc=now()));return
    binding=r['inherited_pair_targets'][ds];v=read(checked(binding));checked(v['arrays']);assert v['status']=='complete' and v['old_targets']==r['targets'][ds]
    proxy=out/'pair-targets.json';immutable(proxy,dict(v,registration=bind(REG),inherited_pair_targets=binding,
        scope='ExactexistingH41 pairbank/IDs/teacherprobabilities/temperatures; no targetregeneration or newconstraintselection.',created_utc=now()))
    immutable(out/'target-attempt.json',dict(status='complete',scientific_status='complete',registration=bind(REG),targets=bind(proxy),completed_utc=now()))


def fit(ds):
    r=registry();beta=r['coefficients'][ds]
    def record(path,value):
        if Path(path).name=='fit-d3.json':value=dict(value,cell='scaled',loss_coefficient=beta,coefficient_source=r['scale_diagnostics'][ds],
            objective='OriginalnormalizedMSE + training-onlycalibratedcoefficient*sameH41native local-order BCE. Same two-pairbanks/queryRNG/pairRNG/architecture/init/horizon andthreeinputrows/query. Onlycoefficient changes fromH41.',
            coefficient_rule='0.1*(bestconstanttrainingMSE-H25trainingMSE)/(H25trainingpairBCE-log2), equalmeanover16parents. No querymetric entersrule.')
        immutable(path,value)
    clone(old.fit,registry=registry,directory=directory,cell_dir=cell_dir,REG=REG,QUAL=QUAL,source_state=source_state,load_model=load_model,
        objective=objective_for(beta),immutable=record)(ds)


def project(ds):
    r=registry();job=next(j['id'] for j in r['stages'] if j['action']=='fit' and j['dataset']==ds);receipt=ROOT/'jobs'/job/'receipt.json'
    if not receipt.exists() or read(receipt)['status']!='complete':
        immutable(directory(ds)/'projection-attempt.json',dict(status='complete',scientific_status='unresolved',registration=bind(REG),reason='No completed bounded fit stage',completed_utc=now()));return
    clone(old.prior.project,registry=registry,directory=directory,cell_dir=cell_dir,CELLS=CELLS,REG=REG,source_state=source_state,load_model=load_model)(ds)


def evaluate(action,ds):
    def record(path,value):
        if Path(path).name=='movement.json':value=dict(value,declared_dimension_scope='H43native3Donly; originalH21seconddimension not required.')
        immutable(path,value)
    clone(old.prior.evaluate,registry=registry,cell_dir=cell_dir,REG=REG,immutable=record)(action,ds,'scaled')


def compare(ds):
    r=registry()
    def record(path,value):
        if Path(path).name=='contrasts.json':
            value=dict(value,loss_coefficient=r['coefficients'][ds],scope='One changedhypothesis afterH41/H42exposure: training-onlyloss-scale calibration withsameconstraints/function/init/queryandpairRNG/horizon. Primarynew-minus-H25 andseparateteacherpreservation; new-minus-H41mechanismsecondary. No lambda sweep,confirmation or learnedscale sharing.')
            cp=cell_dir(ds)/'d3-profile.json'
            if cp.exists():
                a=dict(np.load(checked(read(checked(r['unscaled_profiles'][ds]))['per_query'])));b=dict(np.load(checked(read(cp)['per_query'])));pair(a,b)
                delta=features(b)-features(a);fam=b['query_families'];cohorts=dict(all=np.arange(len(fam)),source_boundary=np.flatnonzero(b['boundary']),source_interior=np.flatnonzero(~b['boundary']),overview_boundary=np.flatnonzero(b['overview_boundary']),overview_interior=np.flatnonzero(~b['overview_boundary']))
                cohorts.update({f'overview_window_{i}':np.flatnonzero(b['query_owner']==i) for i in range(16)})
                groups={k:profiles.mean_intervals(delta[ix],fam[ix]) for k,ix in cohorts.items() if len(ix)>=30}
                value['comparisons']=[*value['comparisons'],dict(name='scaled_minus_unscaled',inputs={'unscaled':r['unscaled_profiles'][ds],'scaled':bind(cp)},groups=groups,registered_utility={},primary=False,
                    scope='Onlylosscoefficient changes; coefficientcalibratedfromexistingtrainingcontrol, notunseenquerymetrics. No additionalgate.')]
            else:value['unavailable']=[*value['unavailable'],'scaled_minus_unscaled']
        immutable(path,value)
    clone(old.prior.compare,registry=registry,directory=directory,cell_dir=cell_dir,CELLS=CELLS,REG=REG,immutable=record)(ds)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
