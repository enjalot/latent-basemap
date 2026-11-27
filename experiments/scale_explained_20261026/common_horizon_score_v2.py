"""Separate cosine-schedule stretching from continuation at fixed support."""
from .common import *
from .jobs import enqueue,spec
from . import common_horizon,map_score,dose_score
from experiments.benchmark_20261019 import metrics
import numpy as np
import sys
import time

REG=ROOT/'registrations/common-horizon-scoring-v2.json'
REPORT=ROOT/'reports/common-horizon-prefix-v2.json'


def load(b):return np.load(checked(b),mmap_mode='r')


def register():
    parent=read(common_horizon.REG);scoring=read(dose_score.SCORE_REG)
    cells=[dict(name='control4m_high',support=4000000,updates=650874,
        fit_receipt_path=str(RANK/'correction/oa-4000000-N2-common-v3/fit_receipt.json'),control=True)]
    cells += [dict(name=f"prefix{c['support']//1000000}m",support=c['support'],updates=323102,
        fit_receipt_path=c['fit_receipt_path'],control=False) for c in parent['cells']]
    immutable(REG,dict(status='registered',source=bind(__file__),training_registration=bind(common_horizon.REG),
        scorer=bind(map_score.__file__),metrics=bind(metrics.__file__),cells=cells,truth=scoring['truth'],
        control_score=bind(ROOT/'scores/dose/n4m-u650874/summary.json'),
        groups=read(PRIOR/'registrations/public-dev-metadata-v2.json')['datasets']['openalex-denseon']['groups'],
        contrasts=parent['contrasts'],
        qualification='Replay all4096 original4M high-budget canonical ranks, ties, top15 IDs and six recall arrays through the shared scorer. Every prefix additionally gets six exhaustive full-reference scalar witnesses and saved-model initialization identity checks.',
        inference='10000 paired family-bootstrap resamples, seed20261026.95% intervals plus99% intervals for the five B15 contrasts, giving a Bonferroni95% family. Secondary budgets are descriptive. Fixed supports, graphs and seed.',
        costs='Report inherited update counts separately from invocation work. Any continuation benefit is conditional on this graph, seed, sampler and common schedule.',registered_utc=now()))
    for cell in cells:
        dependencies=[{**bind(REG),'status':'registered'},dict(path=cell['fit_receipt_path'],status='complete')]
        if not cell['control']:dependencies.append(dict(path=str(ROOT/'scores/common-horizon-v2/control4m_high/summary.json'),status='complete'))
        enqueue(spec('common-horizon-score-'+cell['name']+'-v2',MODULE+'.common_horizon_score_v2',['score',cell['name']],
            threads=2,memory=8,seconds=900,disk=.1,outputs=[ROOT/'scores/common-horizon-v2'/cell['name']/'summary.json']),dependencies=dependencies)
    dependencies=[dict(path=str(ROOT/'scores/common-horizon-v2'/c['name']/'summary.json'),status='complete') for c in cells]
    dependencies += [dict(path=str(ROOT/'scores/dose'/f'n{n}m-u{u}'/'summary.json'),status='complete') for n in [2,4] for u in [323102,650874]]
    enqueue(spec('common-horizon-report-v2',MODULE+'.common_horizon_score_v2',['report'],threads=2,memory=4,
        seconds=600,disk=.01,outputs=[REPORT]),dependencies=dependencies)


def validate():
    reg=read(REG)
    assert reg['source']==bind(__file__) and reg['scorer']==bind(map_score.__file__) and reg['metrics']==bind(metrics.__file__)
    checked(reg['training_registration']);checked(reg['truth']);return reg


def score(name):
    import torch
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    start=time.monotonic();reg=validate();cell=next(c for c in reg['cells'] if c['name']==name)
    fp=Path(cell['fit_receipt_path']);fit=read(fp)
    assert fit['status']=='complete' and fit['realized_positive_lr_updates']==cell['updates']
    assert fit['binding']['train_rows']==cell['support'] and fit['saved_model_reload_validation']['passed']
    if not cell['control']:
        assert fit['schedule_horizon_updates']==650874 and fit['training_budget_kind']=='common_schedule_prefix'
        assert fit['training_stats']['common_horizon_control']['successful_update_stop_completed']
    model=torch.load(fit['model_path'],map_location='cpu',weights_only=False)
    original=read(RANK/'correction'/f"oa-{cell['support']}-N2-common-v3"/'fit_receipt.json')
    old=torch.load(original['model_path'],map_location='cpu',weights_only=False)
    assert model['init_state_sha256']==old['init_state_sha256'];initial=model['init_state_sha256'];del model,old
    source=Source('openalex-denseon');roles=fit['inference_roles'];maps={}
    for key in ['dev_queries','ref_heldout']:
        value=roles[key];b={k:value['coordinates'][k] for k in ['path','sha256']};maps[key]=load(b)
        assert sha(value['ids_path'])==value['ids_sha256']
        np.testing.assert_array_equal(np.load(value['ids_path']),source.arrays(key)[1])
    q,r=maps['dev_queries'],maps['ref_heldout'];qi,ri=source.arrays('dev_queries')[1],source.arrays('ref_heldout')[1]
    meta,a=_load_truth_panel(Path(reg['truth']['path']).parent);truth={**meta,**a}
    identity=dict(dataset='openalex-denseon',method=name,query_role='dev_queries',reference_panel='ref-heldout',
        support=cell['support'],successful_updates=cell['updates'],cosine_horizon=650874,fit=bind(fp),truth=reg['truth'],
        query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
    result,proof=map_score.global_score(q,r,qi,ri,truth,identity)
    excess,receipt=metrics._top15_source_excess(source.store,source.arrays('ref_heldout')[0],
        source.vectors('dev_queries'),result,a['cutoff'],meta['metric']);result['top15_source_distance_excess']=excess;source.close()
    replay=[]
    if cell['control']:
        old=read(checked(reg['control_score']))
        for k in ['recall','rank_strictly_closer','rank_tie_count','map_top15_reference_ids','actual_budget']:
            np.testing.assert_array_equal(result[k],load(old['arrays'][k]));replay.append(k)
    folder=ROOT/'scores/common-horizon-v2'/name;saved=map_score.save(folder,result)
    immutable(folder/'summary.json',dict(status='complete',registration=bind(REG),identity=identity,**saved,
        initial_state_sha256=initial,initial_state_matches_original=True,qualification=proof,canonical_control_replayed=replay,
        source_distance_excess=metrics._distance_excess_summary(excess),source_read_receipt=receipt,
        training_work=fit.get('training_stats',{}).get('common_horizon_control'),incremental_fit_seconds=fit['fit_seconds'],
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Common-horizon score',name,flush=True)


def bootstrap(deltas,groups):
    keys=list(deltas);values=np.concatenate([deltas[k] for k in keys],axis=1)
    _,inverse=np.unique(groups,return_inverse=True);n=int(inverse.max())+1
    sums=np.zeros((n,values.shape[1]));counts=np.bincount(inverse)
    np.add.at(sums,inverse,values);rng=np.random.default_rng(20261026);samples=[]
    for _ in range(10000):
        rows=rng.integers(0,n,n);samples.append(sums[rows].sum(0)/counts[rows].sum())
    samples=np.asarray(samples);means=values.mean(0);width=next(iter(deltas.values())).shape[1]
    return {key:dict(mean=means[i*width:(i+1)*width].tolist(),
        ci95=np.quantile(samples[:,i*width:(i+1)*width],[.025,.975],axis=0).tolist(),
        ci99=np.quantile(samples[:,i*width:(i+1)*width],[.005,.995],axis=0).tolist(),
        family_count=n,queries=len(groups),resamples=10000,seed=20261026) for i,key in enumerate(keys)}


def report():
    reg=validate();groups=load(reg['groups']);values={};records={}
    for n in [2,4]:
        for u in [323102,650874]:
            key=f'n{n}m-u{u}';p=ROOT/'scores/dose'/key/'summary.json';d=read(p)
            assert d['status']=='complete';values[key]=load(d['arrays']['recall']);records[key]=bind(p)
        key=f'prefix{n}m';p=ROOT/'scores/common-horizon-v2'/key/'summary.json';d=read(p)
        assert d['status']=='complete' and d['registration']==bind(REG)
        values[key]=load(d['arrays']['recall']);records[key]=bind(p)
    a,b,c,d=values['n2m-u323102'],values['n2m-u650874'],values['n4m-u323102'],values['n4m-u650874']
    p,q=values['prefix2m'],values['prefix4m']
    deltas=dict(schedule_stretch_at2m=p-a,schedule_stretch_at4m=q-c,
        continuation_at2m=b-p,continuation_at4m=d-q,support_at_common_prefix=q-p)
    contrasts=bootstrap(deltas,groups)
    np.testing.assert_allclose((q-p)+(d-q)+(p-a),d-a,atol=2e-15,rtol=0)
    immutable(REPORT,dict(status='complete',registration=bind(REG),training_registration=reg['training_registration'],
        scores=records,contrasts=contrasts,
        original_diagonal_gain=(d-a).mean(0).tolist(),
        prespecified_additive_path=dict(support_at_common_prefix=(q-p).mean(0).tolist(),
            continuation_at4m=(d-q).mean(0).tolist(),schedule_stretch_at2m=(p-a).mean(0).tolist(),
            interpretation='An exact additive path through interventions; components depend on the chosen support and schedule path and are not unique causal percentages.'),
        inference=reg['inference'],limitations=read(common_horizon.REG)['scientific_scope'],completed_utc=now()))
    print('Common-horizon decomposition complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
