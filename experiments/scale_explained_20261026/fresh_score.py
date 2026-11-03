"""Seal every primary prediction before scoring the registered confirmation."""
from .common import *
from .jobs import enqueue,spec
from . import fresh_primary,fresh_source_lookup,fresh_placement,fresh_routing,fresh_coarse,map_score
from experiments.benchmark_20261019 import metrics
from experiments.openalex_scale48_20261024 import global_structure_core,recall_budget_core
import numpy as np
import sys
import time

REG=ROOT/'registrations/fresh-primary-scoring-v1.json'
FREEZE=ROOT/'scores/fresh-primary/predictions-frozen.json'
REPORT=ROOT/'reports/fresh-primary-confirmation-v1.json'


def load(b):return np.load(checked(b),mmap_mode='r')


def sources():return [bind(v.__file__) for v in [map_score,metrics,global_structure_core,recall_budget_core]]


def register():
    primary=read(fresh_primary.REG);methods=[v['name'] for v in primary['methods']]
    dependencies=[dict(path=str(ROOT/'placements/fresh-primary'/name/'search.json'),status='complete')
        for name in ['native','density','conditional_s43','conditional_s44']]
    dependencies += [dict(path=str(ROOT/'routing/fresh-primary'/name/'routes.json'),status='complete') for name in ['native','density']]
    dependencies += [dict(path=str(fresh_coarse.OUT),status='complete')]
    immutable(REG,dict(status='registered',source=bind(__file__),numerical_sources=sources(),
        primary_contract=bind(fresh_primary.REG),placement_registration=bind(fresh_placement.REG),
        routing_registration=bind(fresh_routing.REG),coarse_registration=bind(fresh_coarse.REG),
        methods=methods,prediction_dependencies=dependencies,
        evaluation='Bind every registered prediction and route before any map score is produced. Exact global or complete-loaded-cell-union ranking against the same global source truth; six full-reference scalar witnesses for each global map. Source excess uses original unnormalized FP32 query vectors as in the canonical prior metric.',
        inference='Use the already frozen primary contract and10000 paired identity-family resamples, seed20261026. Hardest5% by native_four_start B15, stable-ID ties; descriptive only, after prediction freeze.',
        metric_sources='Full six budgets, fractional cutoff ties, complete loaded-cell coverage, exact inverse budgets with unreachable targets retained, and source distance excess.',registered_utc=now()))
    enqueue(spec('fresh-primary-freeze-predictions-v1',MODULE+'.fresh_score',['freeze'],threads=1,memory=2,
        seconds=600,disk=.01,outputs=[FREEZE]),dependencies=[{**bind(REG),'status':'registered'},*dependencies])
    for method in methods:
        output=ROOT/'scores/fresh-primary'/method/'summary.json'
        enqueue(spec('fresh-primary-score-'+method+'-v1',MODULE+'.fresh_score',['score',method],threads=2,memory=8,
            seconds=1800,disk=.1,outputs=[output]),dependencies=[dict(path=str(FREEZE),status='complete'),
                dict(path=str(fresh_primary.OUT),status='complete')])
    enqueue(spec('fresh-primary-confirmation-report-v1',MODULE+'.fresh_score',['report'],threads=2,memory=4,
        seconds=600,disk=.01,outputs=[REPORT]),dependencies=[dict(path=str(ROOT/'scores/fresh-primary'/m/'summary.json'),status='complete') for m in methods])
    print('Fresh primary scoring and prediction-freeze gate registered',flush=True)


def validate():
    reg=read(REG);assert reg['source']==bind(__file__) and reg['numerical_sources']==sources()
    for k in ['primary_contract','placement_registration','routing_registration','coarse_registration']:checked(reg[k])
    return reg


def freeze():
    reg=validate();primary=read(checked(reg['primary_contract']));context=read(fresh_placement.CONTEXT)
    assert context['status']=='complete' and context['query_role']=='fresh_primary'
    records={};n=primary['references']['count']
    c=read(fresh_coarse.OUT);assert c['status']=='complete' and not c['evaluation_truth_opened']
    assert c['registration']==reg['coarse_registration'] and c['primary_contract']==reg['primary_contract']
    records['coarse_neural']=dict(placement=bind(fresh_coarse.OUT),fit=c['fit'],query_coordinates=c['coordinates'],
        reference_coordinates=c['references']['coordinates'],reference_count=n,kind='global')
    for name in ['native','density','conditional_s43','conditional_s44']:
        path=ROOT/'placements/fresh-primary'/name/'search.json';d=read(path)
        assert d['status']=='complete' and d['registration']==reg['placement_registration'] and not d['evaluation_truth_opened']
        prep=read(checked(d['preparation']));assert prep['query_context']==bind(fresh_placement.CONTEXT)
        fit=read(checked(d['fit']));assert fit['reference_count']==n
        for search in ['four_start','halving'] if name=='native' else ['halving']:
            key=f'{name}_{search}' if not name.startswith('conditional') else name.replace('conditional_','conditional_init_')+'_halving'
            a=d['containment'][search];assert a['finite'] and a['ownership_violations']==a['outside_original_bounds']==0
            records[key]=dict(placement=bind(path),fit=d['fit'],query_coordinates=d['coordinates'][search],
                reference_coordinates=fit['coordinates'],reference_count=n,kind='global',containment=a)
    for name in ['native','density']:
        path=ROOT/'routing/fresh-primary'/name/'routes.json';d=read(path)
        assert d['status']=='complete' and d['registration']==reg['routing_registration'] and not d['evaluation_truth_opened']
        assert d['all_payload_caps_and_max8_requests_passed']
        if name=='native':cell=read(checked(d['index']['fine']))['arrays']['reference_cell']
        else:cell=read(checked(d['index']['index']))['records']['fine']['arrays']['reference_cell']
        for arm in fresh_routing.ARMS:
            base=dict(records[name+'_halving']);assert base['fit']==d['fit']
            records[name+'_'+arm]=dict(base,kind='routed',routing=bind(path),reference_cell=cell,
                loaded_cells=d['arms'][arm]['loaded_leaves'],requests=d['arms'][arm]['request_count'],
                payload=d['arms'][arm]['loaded_references'],mean_request_ratio=d['mean_request_ratios'][arm],
                payload_and_max8_guards=True)
    assert set(records)==set(reg['methods'])
    for d in records.values():
        checked(d['query_coordinates']);checked(d['reference_coordinates'])
        if d['kind']=='routed':checked(d['loaded_cells']);checked(d['reference_cell'])
    immutable(FREEZE,dict(status='complete',registration=bind(REG),primary_contract=reg['primary_contract'],
        methods=records,query_context=bind(fresh_placement.CONTEXT),query_arrays=primary['queries']['arrays'],
        reference_count=n,all_registered_predictions_frozen=True,global_evaluation_truth_opened=False,
        source_distance_excess_query_role='fresh_primary',reserve_opened=False,completed_utc=now()))
    print('All10 primary predictions frozen before scoring',flush=True)


def score(method):
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.benchmark_20261019.truth import array_sha256
    from experiments.benchmark_20261019.truth_roles import IndexedEmbeddingRole
    from experiments.openalex_scale48_20261024.public_source import Source
    start=time.monotonic();reg=validate();frozen=read(FREEZE)
    assert frozen['status']=='complete' and frozen['registration']==bind(REG) and frozen['all_registered_predictions_frozen']
    item=frozen['methods'][method];context=read(checked(frozen['query_context']));n=frozen['reference_count']
    ids=load(context['ids']);qi,ri=ids[n:],ids[:n];q=load(item['query_coordinates']);r=load(item['reference_coordinates'])[:n]
    np.testing.assert_array_equal(qi,load(frozen['query_arrays']['stable_ids']))
    tr=read(fresh_primary.OUT);assert tr['status']=='complete' and tr['registration']==reg['primary_contract']
    checked(tr['truth']);meta,a=_load_truth_panel(Path(tr['truth']['path']).parent);truth={**meta,**a}
    identity=dict(dataset='openalex-denseon',method=method,query_role='fresh_primary',reference_panel='projection-4000000',
        query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),
        fit=item['fit'],truth=tr['truth'],primary_contract=reg['primary_contract'],prediction_freeze=bind(FREEZE))
    tick=time.monotonic()
    if item['kind']=='global':result,proof=map_score.global_score(q,r,qi,ri,truth,identity)
    else:
        masks=load(item['loaded_cells']);cells=load(item['reference_cell'])
        result=map_score.view_score(q,r,qi,ri,truth,cells,(np.flatnonzero(v) for v in masks))
        np.testing.assert_array_equal(result['eligible_reference_count'],load(item['payload']))
        proof=dict(qualified_restricted_ranker=True,global_source_truth_denominator=True,
            all_selected_references_ranked=True,exact_payload_count_replayed=True)
    ranking=time.monotonic()-tick
    source=Source('openalex-denseon');np.testing.assert_array_equal(source.arrays('proj_8m')[1][:n],ri)
    raw=IndexedEmbeddingRole(source.store,load(frozen['query_arrays']['store_rows']))[:]
    excess,receipt=metrics._top15_source_excess(source.store,source.arrays('proj_8m')[0][:n],raw,result,a['cutoff'],meta['metric'])
    result['top15_source_distance_excess']=excess;source.close()
    folder=ROOT/'scores/fresh-primary'/method;saved=map_score.save(folder,result)
    immutable(folder/'summary.json',dict(status='complete',registration=bind(REG),identity=identity,
        prediction_freeze=bind(FREEZE),method=method,**saved,qualification=proof,
        score=metrics._summary(result),source_distance_excess=metrics._distance_excess_summary(excess),
        source_read_receipt=receipt,ranking_seconds=ranking,
        mean_request_ratio=item.get('mean_request_ratio'),payload_and_max8_guards=item.get('payload_and_max8_guards'),
        reserve_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Fresh primary method scored',method,flush=True)


def report():
    start=time.monotonic();reg=validate();primary=read(checked(reg['primary_contract']));frozen=read(FREEZE)
    groups=load(frozen['query_arrays']['components']);qi=load(frozen['query_arrays']['stable_ids'])
    assert len(np.unique(groups))==len(groups)==4096
    scores={};recalls={};records={}
    for method in reg['methods']:
        path=ROOT/'scores/fresh-primary'/method/'summary.json';d=read(path)
        assert d['status']=='complete' and d['registration']==bind(REG) and d['prediction_freeze']==bind(FREEZE)
        scores[method]=d;recalls[method]=load(d['arrays']['recall'])
        records[method]=dict(score=bind(path),recall=d['means'],coverage=d['coverage_mean'],zero_fraction=d['zero_fraction'],
            inverse=d['inverse_summary'],source_distance_excess=d['source_distance_excess'],mean_request_ratio=d['mean_request_ratio'])
    pairs=dict(halving_minus_four_start=('native_halving','native_four_start'),
        density_minus_native=('density_halving','native_halving'),
        density_crossfit_minus_native=('density_crossfit195','native_crossfit195'),
        density_worst_minus_native=('density_worst195','native_worst195'),
        native_halving_minus_coarse=('native_halving','coarse_neural'),
        conditional43_minus_native=('conditional_init_s43_halving','native_halving'),
        conditional44_minus_native=('conditional_init_s44_halving','native_halving'))
    contrasts={key:dict(methods=list(pair),**global_structure_core.family_summary(recalls[pair[0]]-recalls[pair[1]],
        groups,seed=20261026,draws=10000)) for key,pair in pairs.items()}
    p=contrasts['halving_minus_four_start'];gate=primary['primary_gate']
    primary_pass=(p['mean'][0]>=gate['minimum_mean_gain'] and p['ci95'][0][0]>gate['minimum_paired95_lower']
        and min(p['ci95'][0][1:])>=gate['other_five_lower_at_least'])
    composition={key:min(contrasts[key]['ci95'][0])>=-.002 for key in
        ['density_minus_native','density_crossfit_minus_native','density_worst_minus_native']}
    routing={name:dict(mean_request_ratio=d['mean_request_ratio'],passed=d['mean_request_ratio']<=2 and d['payload_and_max8_guards'])
        for name,d in scores.items() if d['mean_request_ratio'] is not None}
    tail=np.lexsort((qi,recalls['native_four_start'][:,0]))[:int(np.ceil(.05*len(qi)))];hard={}
    for method,d in scores.items():
        inverse={k:load(v)[tail] for k,v in d['inverse_arrays'].items()}
        hard[method]=dict(recall=recalls[method][tail].mean(0).tolist(),
            coverage=float(load(d['arrays']['coverage'])[tail].mean()),
            zero_fraction=(recalls[method][tail]==0).mean(0).tolist(),inverse=recall_budget_core.describe(inverse))
    immutable(REPORT,dict(status='complete',registration=bind(REG),primary_contract=reg['primary_contract'],
        prediction_freeze=bind(FREEZE),methods=records,contrasts=contrasts,
        primary_gate=dict(passed=bool(primary_pass),criteria=gate),composition_recall_guards=composition,routing_cost_guards=routing,
        hard_tail=dict(query_count=len(tail),definition=primary['hard_tail'],rows=tail.tolist(),methods=hard),
        inference=primary['inference'],freshness_scope=primary['freshness_scope'],
        density_scope='Reference coordinates and identities are unchanged from each registered density fit; reuse the coordinate-bound reference density evidence with its separate owner sensitivity. Fresh query intervals do not add independent map replications.',
        conditional_replication_scope='Two1% initialization perturbations conditional on a single neural teacher, graph and hierarchy.',
        reserve_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Fresh primary confirmation completed',dict(primary_passed=bool(primary_pass),composition=composition,routing=routing),flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
