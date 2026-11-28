"""Secondary within-owner budgets, separate from the official global-N FFR."""
from .common import *
from . import recall_budget_audit as inverse_audit
from . import recall_budget_core as inverse_core
from .stage_benchmarks import job
import numpy as np
import sys

REG = ROOT/'registrations/tile-budget-denominators-v1.json'
QUAL = ROOT/'reports/tile-budget-denominators-qualification-v1.json'
BASE = ROOT/'reports/tile-budget-denominators'
FRACTIONS = [.0001,.001,.01,.1,1.]


def compute(arrays, inverse):
    eligible = np.asarray(arrays['eligible_reference_count'],np.int64)
    requested = np.floor(eligible[:,None]*np.asarray(FRACTIONS)[None,:]+.5).astype(np.int64)
    recall = inverse_core.recall_at(arrays,requested)
    np.testing.assert_allclose(recall[:,-1],arrays['coverage'],atol=2e-15,rtol=0)
    conditional = np.divide(recall,arrays['coverage'][:,None],out=np.full(recall.shape,np.nan),
        where=arrays['coverage'][:,None]>0)
    assert np.all(conditional[np.isfinite(conditional)]<=1+2e-15)
    budgets = np.asarray(inverse['budgets']); valid = np.asarray(inverse['attainable'])
    assert budgets.shape == valid.shape and np.array_equal(valid,budgets>=0)
    assert not np.any(valid & (eligible[:,None]==0))
    local = np.divide(budgets,eligible[:,None],out=np.full(budgets.shape,np.nan),where=valid & (eligible[:,None]>0))
    assert np.all((local[valid]>=0)&(local[valid]<=1))
    descriptions = []
    for j,target in enumerate(inverse_core.TARGETS):
        mask = valid[:,j]; count = int(mask.sum()); values = local[mask,j]
        descriptions.append(dict(target_recall=target,queries=len(eligible),attainable_fraction=count/len(eligible),
            unconditional_fraction_of_loaded_owner_quantiles=inverse_core.nearest_rank(values,len(eligible)),
            attainable_only_fraction_of_loaded_owner_quantiles=inverse_core.nearest_rank(values,count) if count else [None]*4))
    return dict(requested_budget=requested,recall=recall,coverage_normalized_recall=conditional,
        inverse_fraction_of_loaded_owner=local,descriptions=descriptions)


def qualify():
    from experiments.benchmark_20261019 import metrics
    from experiments.benchmark_20261019.truth import array_sha256
    rng = np.random.default_rng(261025); fixtures = []
    for dimension in [2,3]:
        for mask_name in ['all','even','empty']:
            for collapsed in [False,True]:
                for self_match in [False,True]:
                    refs = rng.normal(size=(96,dimension)); refs[3:9] = refs[2]
                    if collapsed: refs[:] = 0
                    queries = rng.normal(size=(7,dimension)); ids = np.arange(96,dtype=np.int64)+100
                    qi = np.arange(7,dtype=np.int64)+1000
                    if self_match: qi[0] = ids[0]
                    truth = dict(offsets=np.arange(0,113,16),ids=np.concatenate([rng.choice(ids[ids!=q],16,replace=False) for q in qi]),
                        weights=np.tile(np.r_[np.ones(10),np.full(6,5/6)],7),
                        query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(ids))
                    mask = None if mask_name=='all' else np.arange(96)%2==0 if mask_name=='even' else np.zeros(96,bool)
                    exact = metrics.score_exact(queries,refs,qi,ids,truth,budgets=list(range(97)),scaled_fractions=[],eligible_ref_mask=mask)
                    inverse = inverse_core.inverse(exact); actual = compute(exact,inverse)
                    expected = np.take_along_axis(exact['recall'],actual['requested_budget'],axis=1)
                    np.testing.assert_allclose(actual['recall'],expected,atol=2e-15,rtol=0)
                    valid = inverse['attainable']; e = exact['eligible_reference_count']
                    for row,column in np.argwhere(valid):
                        assert actual['inverse_fraction_of_loaded_owner'][row,column] == inverse['budgets'][row,column]/e[row]
                    assert np.isnan(actual['inverse_fraction_of_loaded_owner'][~valid]).all()
                    assert np.isnan(actual['coverage_normalized_recall'][exact['coverage']==0]).all()
                    fixtures.append(dict(dimension=dimension,mask=mask_name,collapsed=collapsed,self_match=self_match,
                        dense_forward_budgets=int(actual['recall'].size),unreachable_inverse_targets=int((~valid).sum())))
    assert read(inverse_audit.QUAL)['status']=='passed'
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),inherited_inverse_core=bind(inverse_core.__file__),
        inherited_qualification=bind(inverse_audit.QUAL),exact_scorer=bind(metrics.__file__),fixtures=fixtures,
        rounding='Nearest integer half up; zero is allowed, no minimum-one substitution.',
        global_source15_denominator_unchanged=True,empty_owner_and_zero_coverage_remain_undefined_where_needed=True,
        unreachable_targets_not_replaced_by_owner_size=True,completed_utc=now()))
    print('Within-owner budget denominators qualified:',len(fixtures),'dense fixtures.',flush=True)


def validate():
    q = read(QUAL); r = read(REG)
    assert q['status']=='passed' and q['source']==r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
    assert q['inherited_inverse_core']==bind(inverse_core.__file__) and q['inherited_qualification']==bind(inverse_audit.QUAL)


def stage():
    q = read(QUAL); assert q['status']=='passed' and q['source']==bind(Path(__file__))
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        original_inverse_audit=bind(inverse_audit.REG),fractions=FRACTIONS,
        forward_definition='Request round-half-up(fraction*eligible-owner-count-after-self-exclusion) candidates. Retain the global exact source15 mass denominator and fractional ties. Also show recall divided by source coverage only when coverage is positive.',
        inverse_definition='Divide each already qualified minimum budget for fixed GLOBAL source15 recall by its query\'s loaded owner count. Keep unreachable targets missing; preserve unconditional and attained-only quantiles separately.',
        original_metrics_unchanged='Official FFR and prior inverse fractions keep the full-map denominator. These explicitly named within-owner diagnostics supplement them; they do not replace them or change any advancement gate.',
        interpretation='Loading, source coverage, retained recall and search fraction describe different costs or losses. Low conditional effort can accompany poor source coverage. Candidate counts do not measure loading latency or source lookup work.',
        scope='Secondary descriptive audit after earlier outcomes; all public tile views in the inverse audit, including future registered views. No bootstrap or new scaling-law claim.',
        protected_roles_opened=False,registered_utc=now()))
    sweep()


def sweep():
    validate(); added = retained = 0
    for p in sorted((ROOT/'registrations/recall-budgets').glob('*.json')):
        r = read(p)
        if r['input']['view']!='tile': continue
        out = BASE/p.stem/'summary.json'; rp = ROOT/'registrations/tile-budget-denominators'/p.name
        if rp.exists():
            assert read(rp)['inverse_registration']==bind(p); retained += 1; continue
        immutable(rp,dict(status='registered',registration=bind(REG),inverse_registration=bind(p),
            inverse_report=r['output'],output=str(out),source=bind(Path(__file__)),registered_utc=now()))
        job('tile-budget-denominators-'+p.stem,[PYTHON,'-m',MODULE+'.tile_budget_audit','run',rp],
            seconds=120,threads=1,memory=2,disk=.002,outputs=[out],dependencies=[r['output'],rp,REG,QUAL],priority=96)
        added += 1
    print('Within-owner budget views:',added,'new,',retained,'retained.',flush=True)


def run(path):
    validate(); rp = Path(path); reg = read(rp); inv_path = Path(reg['inverse_report']); inv = read(inv_path)
    assert inv['status']=='complete' and inv['input_registration']==reg['inverse_registration']
    assert inv['input']['view']=='tile' and inv['original_budget_replay'] and inv['minimal_budget_and_predecessor_verified']
    sp = inv['input']['score']; assert bind(sp['path'])==sp; score = read(sp['path'])
    arrays = {}
    for key in inverse_audit.KEYS:
        b=score['arrays'][key];assert bind(b['path'])==b;arrays[key]=np.load(b['path'])
    inverse = {}
    for key in ['budgets','attainable']:
        b=inv['arrays'][key];assert bind(b['path'])==b;inverse[key]=np.load(b['path'])
    np.testing.assert_allclose(inverse_core.recall_at(arrays,arrays['requested_budget']),arrays['recall'],atol=2e-15,rtol=0)
    result = compute(arrays,inverse); out = Path(reg['output']); out.parent.mkdir(parents=True)
    saved = {}
    for key in ['requested_budget','recall','coverage_normalized_recall','inverse_fraction_of_loaded_owner']:
        p=out.parent/(key+'.npy');assert not p.exists();np.save(p,result[key]);saved[key]=bind(p)
    coverage=arrays['coverage']; conditional=result['coverage_normalized_recall']
    immutable(out,dict(status='complete',registration=bind(REG),input_registration=bind(rp),
        inverse_report=bind(inv_path),input=inv['input'],arrays=saved,
        fraction_levels=FRACTIONS,mean_recall=result['recall'].mean(0).tolist(),
        mean_coverage_normalized_recall=conditional[coverage>0].mean(0).tolist() if (coverage>0).any() else [None]*len(FRACTIONS),
        zero_coverage_query_fraction=float((coverage==0).mean()),source_coverage_mean=float(coverage.mean()),
        loaded_owner_count_quantiles=inverse_core.nearest_rank(arrays['eligible_reference_count'],len(coverage)),
        quantile_levels=inverse_core.QUANTILES,descriptions=result['descriptions'],
        original_global_N_budgets_replayed=True,original_FFR_unchanged=True,
        source=bind(Path(__file__)),completed_utc=now()))
    print('Within-owner budget audit complete',inv['input']['labels']['model'],flush=True)


if __name__=='__main__':{'qualify':qualify,'stage':stage,'sweep':sweep,'run':run}[sys.argv[1]](*sys.argv[2:])
