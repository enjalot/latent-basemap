"""Canonical recall and family-paired contrasts for the rank-sampler controls."""
from .common import *
from .jobs import enqueue,spec
from . import dose_score,rank_sampling
import ast
import difflib
import sys
import numpy as np

REG=ROOT/'registrations/rank-sampling-scoring-v1.json'
REPORT=ROOT/'reports/rank-sampling-controls-v1.json'
BASE=ROOT/'scores/rank-sampling-v1'


def adapted_run():
    tree=ast.parse(Path(dose_score.__file__).read_text())
    original=ast.unparse(next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=='run'))
    before="ROOT / 'scores/dose'";after="ROOT / 'scores/rank-sampling-v1'"
    assert original.count(before)==1
    changed=original.replace(before,after)
    namespace=dict(dose_score.__dict__)
    namespace.update(__file__=__file__,REG=rank_sampling.REG,SCORE_REG=REG,name=lambda cell:cell['key'])
    exec(compile(ast.parse(changed),__file__+':canonical-adapter','exec'),namespace)
    return namespace['run'],dict(parent=bind(dose_score.__file__),source=bind(__file__),
        parent_function_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_function_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        diff=''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),
            fromfile='dose_score.run',tofile='rank_sampling_score.run')),
        rebound_globals=['REG: rank-sampling training contract','SCORE_REG: rank-sampling scoring contract',
            'name: registered condition key','__file__: bound adapter source'])


def register():
    parent=read(rank_sampling.REG);old=read(dose_score.SCORE_REG)
    control=ROOT/'scores/dose/n4m-u650874/summary.json'
    assert read(control)['canonical4m_replayed_arrays']
    immutable(REG,dict(status='registered',source=bind(__file__),factorial=bind(rank_sampling.REG),
        truth=old['truth'],canonical4m_control=old['canonical4m_control'],
        canonical_adapter_control=bind(control),adaptation=adapted_run()[1],
        groups=read(PRIOR/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'],
        rank_qualification=old['rank_qualification'],rank_adapter=old['rank_adapter'],inverse_core=old['inverse_core'],
        contrasts=parent['contrasts'],inference=parent['inference'],
        qualification='Canonical dose scorer reused with only the output folder and condition lookup rebound. Its retained4M control replays all4096 original queries exactly; six full-reference scalar witnesses remain mandatory per new map.',
        stopping='All four arms and all six recall budgets; retain failed or negative contrasts. No fresh or reserve queries.',registered_utc=now()))
    for cell in parent['cells']:
        enqueue(spec('rank-sampling-score-'+cell['key']+'-v1',MODULE+'.rank_sampling_score',['score',cell['key']],
            threads=2,memory=8,seconds=900,disk=.1,outputs=[BASE/cell['key']/'summary.json']),
            dependencies=[{**bind(REG),'status':'registered'},dict(path=cell['fit_receipt_path'],status='complete')])
    deps=[dict(path=str(BASE/c['key']/'summary.json'),status='complete') for c in parent['cells']]
    deps.append(dict(path=str(ROOT/'scores/dose/n4m-u323102/summary.json'),status='complete'))
    enqueue(spec('rank-sampling-report-v1',MODULE+'.rank_sampling_score',['report'],threads=2,memory=4,
        seconds=600,disk=.02,outputs=[REPORT]),dependencies=deps)
    print('Registered canonical rank-control scores and family-paired contrasts',flush=True)


def score(key):
    import torch
    reg=read(REG);assert reg['source']==bind(__file__) and reg['adaptation']==adapted_run()[1]
    cell=next(v for v in read(checked(reg['factorial']))['cells'] if v['key']==key)
    fit=read(cell['fit_receipt_path']);original=read(Path(read(checked(cell['original_spec']))['output_dir'])/'fit_receipt.json')
    model=torch.load(fit['model_path'],map_location='cpu',weights_only=False)
    old=torch.load(original['model_path'],map_location='cpu',weights_only=False)
    assert model['init_state_sha256']==old['init_state_sha256'];del model,old
    control=fit['training_stats']['rank_sampling_control']
    assert control['policy']==cell['policy'] and fit['binding']['constructor']['rankneg_window']==cell['policy']['window']
    assert all(v['repulsion_scale']==cell['policy']['repulsion_scale'] and v['sampler_rng_unchanged'] for v in control['refreshes'])
    adapted_run()[0](key)


def report():
    reg=read(REG);assert reg['source']==bind(__file__)
    parent=read(checked(reg['factorial']));groups=np.load(checked(reg['groups']));values={};records=[]
    for cell in parent['cells']:
        path=BASE/cell['key']/'summary.json';summary=read(path)
        assert summary['status']=='complete' and summary['registration']==bind(REG)
        values[cell['key']]=np.load(checked(summary['arrays']['recall']))
        fit=read(cell['fit_receipt_path'])
        records.append(dict(condition=cell['key'],score=bind(path),fit=bind(cell['fit_receipt_path']),
            recall=summary['global_recall'],inverse=summary['inverse_summary'],source_distance_excess=summary['source_distance_excess'],
            successful_updates=fit['realized_positive_lr_updates'],positive_pairs=fit['actual_positive_pairs'],
            positive_pairs_per_training_row=fit['actual_positive_pairs']/cell['support'],fit_seconds=fit['fit_seconds'],
            rank_refresh_events=fit['training_stats']['rank_sampling_control']['refreshes']))
    a,b,c,d=[values[k] for k in ['n2m-w500k-step','n4m-w500k-step','n4m-w1000k-step','n4m-w1000k-epoch']]
    native_path=ROOT/'scores/dose/n4m-u323102/summary.json';native=read(native_path)
    old=np.load(checked(native['arrays']['recall']))
    deltas=dict(support_fixed_window_clock_force=b-a,window_fixed_support_clock_force=c-b,
        cadence_fixed_support_window_force=d-c,isolated_rng_policy_descriptive=d-old)
    _,inverse=np.unique(groups,return_inverse=True);n=int(inverse.max())+1
    matrix=np.concatenate(list(deltas.values()),axis=1);sums=np.zeros((n,matrix.shape[1]));np.add.at(sums,inverse,matrix)
    counts=np.bincount(inverse);rng=np.random.default_rng(20261026);draws=[]
    for _ in range(10000):
        sample=rng.integers(0,n,n);draws.append(sums[sample].sum(0)/counts[sample].sum())
    draws=np.asarray(draws);width=a.shape[1];contrasts={}
    for i,(key,value) in enumerate(deltas.items()):
        v=draws[:,i*width:(i+1)*width]
        contrasts[key]=dict(mean=value.mean(0).tolist(),ci95=np.quantile(v,[.025,.975],axis=0).tolist(),
            ci_bonferroni_three=np.quantile(v,[.05/6,1-.05/6],axis=0).tolist() if i<3 else None,
            primary=i<3,families=n,queries=len(groups),resamples=10000,seed=20261026)
    immutable(REPORT,dict(status='complete',registration=bind(REG),training_registration=reg['factorial'],
        cells=records,native_control=bind(native_path),contrasts=contrasts,inference=reg['inference'],
        limitations=parent['limitations'],completed_utc=now()))
    print('Rank-sampling contrasts complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
