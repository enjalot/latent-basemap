"""Screen query-specific zoom against the existing exact parent-tile control."""
from .common import *
from .query_adaptive_zoom_core import node_cache, choose, score_view
from .global_structure_core import family_summary
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019 import metrics
from experiments.benchmark_20261019.truth import array_sha256
import numpy as np
import time
import sys

REG = ROOT/'registrations/round08-query-adaptive-zoom-v1.json'
OUT = ROOT/'reports/round08-query-adaptive-zoom-1m-v1.json'


def extra_qualification():
    # The core oracle includes collapsed ties and fractional source mass outside
    # the window. Also test fractional source mass on both sides of its cutoff.
    ri = np.arange(16000,dtype=np.int64)+100
    refs = np.zeros((16000,2)); q = np.zeros(2); qi = 999999
    pos = np.arange(100); truth_pos = np.r_[np.arange(12),np.arange(1000,1004)]
    weights = np.full(16,15/16)
    truth = dict(offsets=np.array([0,16],np.int64),ids=ri[truth_pos],weights=weights,
        query_ids_sha256=array_sha256(np.array([qi],np.int64)), reference_ids_set_sha256=array_sha256(ri))
    a = score_view(q,refs[pos],pos,ri,truth_pos,weights,qi)
    b = metrics.score_exact(q[None],refs,np.array([qi],np.int64),ri,truth,
        eligible_offsets=np.array([0,len(pos)],np.int64),eligible_ids=ri[pos],
        budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS)
    np.testing.assert_array_equal(a['recall'],b['recall'][0])
    assert a['coverage'] == .75
    assert a['recall'][0] == .1125 and a['recall'][-1] == .75
    write(ROOT/'reports/query-adaptive-zoom-extra-qualification-v1.json',dict(status='passed',
        eligible_and_excluded_fractional_source_mass=True,collapsed_fractional_map_cutoff=True,
        core=bind(Path(__file__).with_name('query_adaptive_zoom_core.py')),source=bind(Path(__file__)),completed_utc=now()))


def stage():
    intent = ROOT/'registrations/round08-query-adaptive-zoom-intent-v1.json'; r = read(intent)
    qp = ROOT/'reports/query-adaptive-zoom-qualification-v1.json'; q = read(qp)
    ep = ROOT/'reports/query-adaptive-zoom-extra-qualification-v1.json'; e = read(ep)
    assert q['status'] == e['status'] == 'passed'
    assert q['source'] == e['core'] == bind(Path(__file__).with_name('query_adaptive_zoom_core.py'))
    assert e['source'] == bind(Path(__file__))
    immutable(REG,dict(r,status='registered',intent=bind(intent),qualification=bind(qp),
        extra_qualification=bind(ep),source=bind(Path(__file__)),execution_registered_utc=now()))
    identifier = 'r08-query-adaptive-zoom-1m'
    dependencies = [REG, qp, ep]+[r[k]['path'] for k in
        ['parent','reference_tree_statistics','query_placement','parent_tile_control','fixed_cut_control']]
    job(identifier,[PYTHON,'-m',MODULE+'.query_adaptive_zoom','run'],seconds=900,threads=4,
        memory=8,disk=.06,outputs=[OUT],dependencies=dependencies,priority=37)
    validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('ROUND8 SCREEN STAGED: three frozen query-specific zoom rules, no new fit',flush=True)


def run():
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    started = time.monotonic(); reg = read(REG)
    assert reg['source'] == bind(Path(__file__))
    qualification = read(reg['qualification']['path'])
    assert qualification['source'] == bind(Path(__file__).with_name('query_adaptive_zoom_core.py'))
    assert qualification['metric_core'] == bind(REPO/'experiments/benchmark_20261019/metrics.py')
    for key in ['parent','reference_tree_statistics','query_placement','parent_tile_control','fixed_cut_control']:
        assert bind(reg[key]['path']) == reg[key]
    fit = read(reg['parent']['path']); partition = read(fit['partition']['path'])
    assert bind(fit['partition']['path']) == fit['partition']
    n = fit['reference_count']; assert n == 1000000 and fit['dimension'] == 2
    assert fit['query_rows_in_affinities'] == fit['query_rows_in_repulsion'] == 0
    stats = read(reg['reference_tree_statistics']['path']); assert stats['parent_fit'] == reg['parent']
    placement = read(reg['query_placement']['path']); assert placement['fit'] == reg['parent']
    for b in [fit['coordinates'],fit['query_source15'],partition['ids'],partition['owner'],placement['coordinates']]:
        assert bind(b['path']) == b
    refs = np.load(fit['coordinates']['path'],mmap_mode='r'); queries = np.load(placement['coordinates']['path'])
    ids = np.load(partition['ids']['path']); ri, qi = ids[:n], ids[n:]
    assert len(qi) == 4096 and not np.intersect1d(qi,ri).size
    owner = np.load(partition['owner']['path']); ro, qo = owner[:n],owner[n:]
    anchors = np.load(fit['query_source15']['path']); assert (ro[anchors] == qo[:,None]).all()
    parent = read(reg['parent_tile_control']['path']); fixed = read(reg['fixed_cut_control']['path'])
    global_score = read(parent['global_score']['path'])
    assert global_score['identity']['fit'] == reg['parent']
    tb = global_score['identity']['truth']; assert bind(tb['path']) == tb
    metadata, arrays = _load_truth_panel(Path(tb['path']).parent); truth = {**metadata,**arrays}
    offsets,tids,weights = metrics._validate_truth(truth,qi,ri)
    ri_order = np.argsort(ri,kind='stable'); truth_positions = ri_order[np.searchsorted(ri[ri_order],tids)]
    parent_arrays = {}
    for k,b in parent['arrays'].items():
        assert bind(b['path']) == b; parent_arrays[k] = np.load(b['path'])
    rules = {'parent_only':dict(required_anchors=15,max_depth=0),**reg['arms']}
    stored = {}
    for arm in rules:
        stored[arm] = dict(recall=np.empty((4096,6)),conditional_recall=np.empty((4096,6)),coverage=np.empty(4096),
            requested_budget=np.empty((4096,6),np.int64),actual_budget=np.empty((4096,6),np.int64),
            eligible_reference_count=np.empty(4096,np.int64),full_reference_count_after_self_exclusion=np.empty(4096,np.int64),
            rank_strictly_closer=np.empty(len(tids),np.int64),rank_tie_count=np.empty(len(tids),np.int64),
            map_top15_reference_positions=np.empty((4096,15),np.int64),map_top15_distance_squared=np.empty((4096,15)),
            selected_node=np.empty(4096,np.int32),selected_depth=np.empty(4096,np.int32),
            retained_anchors=np.empty(4096,np.int32),query_coordinates=np.empty((4096,2)))
    witnesses = set(np.linspace(0,4095,6,dtype=int)); oracle_checks = []
    selection_seconds = retrieval_seconds = 0.
    for record in stats['records']:
        parent_id = record['parent']; qrows = np.flatnonzero(qo == parent_id)
        assert bind(record['arrays']['path']) == record['arrays']
        with np.load(record['arrays']['path']) as data:
            rows = data['rows']; points = np.asarray(refs[rows])
            assert (ro[rows] == parent_id).all() and np.all(np.diff(rows) > 0)
            node_rows = [data[f'rows_{i}'] for i in range(len(record['nodes']))]
            node_coordinates = [data[f'coordinates_{i}'] for i in range(len(record['nodes']))]
            cache = node_cache(points,record['nodes'],node_rows,node_coordinates)
        local_anchors = np.searchsorted(rows,anchors[qrows]); np.testing.assert_array_equal(rows[local_anchors],anchors[qrows])
        for arm,rule in rules.items():
            output = stored[arm]; selections = []
            clock = time.monotonic()
            for ix,row in enumerate(qrows):
                selected,value,retained = choose(queries[row],local_anchors[ix],cache,**rule)
                selections.append((selected,value,retained))
                output['selected_node'][row] = selected; output['selected_depth'][row] = cache[selected]['depth']
                output['retained_anchors'][row] = retained; output['query_coordinates'][row] = value
            selection_seconds += time.monotonic()-clock
            for ix in range(len(qrows)-1,-1,-1):
                replay = choose(queries[qrows[ix]],local_anchors[ix],cache,**rule)
                saved = selections[ix]; assert replay[0] == saved[0] and replay[2] == saved[2]
                np.testing.assert_array_equal(replay[1],saved[1])
            for row,(selected,value,retained) in zip(qrows,selections):
                node = cache[selected]; chosen_rows = rows[node['rows']]; a,b = offsets[row:row+2]
                clock = time.monotonic()
                result = score_view(value,node['coordinates'],chosen_rows,ri,truth_positions[a:b],weights[a:b],qi[row])
                retrieval_seconds += time.monotonic()-clock
                for key,val in result.items():
                    if key in ['rank_strictly_closer','rank_tie_count']:
                        output[key][a:b] = val
                    else:
                        output[key][row] = val
                if arm != 'parent_only' and row in witnesses:
                    full = np.asarray(refs).copy(); full[chosen_rows] = node['coordinates']
                    one_truth = dict(truth,offsets=np.array([0,b-a],np.int64),ids=tids[a:b],weights=weights[a:b],
                                   query_ids_sha256=array_sha256(np.array([qi[row]],np.int64)))
                    oracle = metrics.score_exact(value[None],full,np.array([qi[row]],np.int64),ri,one_truth,
                        eligible_offsets=np.array([0,len(chosen_rows)],np.int64),eligible_ids=ri[chosen_rows],
                        budgets=metrics.PRIMARY_BUDGETS,scaled_fractions=metrics.SCALED_FRACTIONS)
                    for key,val in result.items():
                        expected = oracle[key] if key in ['rank_strictly_closer','rank_tie_count'] else oracle[key][0]
                        np.testing.assert_array_equal(val,expected)
                    oracle_checks.append(dict(arm=arm,query=int(row),selected_node=selected,full_reference_rows=n))
        if parent_id % 64 == 0:
            print('QUERY ZOOM',parent_id,len(stats['records']),time.monotonic()-started,flush=True)
    for key in parent_arrays:
        if key in stored['parent_only']:
            np.testing.assert_array_equal(stored['parent_only'][key],parent_arrays[key])
    gp = read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups']
    assert bind(gp['path']) == gp; groups = np.load(gp['path'])
    comparisons = []; outdir = ROOT/'data/query-adaptive-zoom/heldout-1000000'; outdir.mkdir(parents=True)
    for arm,data in stored.items():
        folder = outdir/arm; folder.mkdir(); bindings = {}
        for key,value in data.items():
            p = folder/(key+'.npy'); np.save(p,value); bindings[key] = bind(p)
        if arm == 'parent_only':
            continue
        paired = family_summary(np.c_[data['recall']-parent_arrays['recall'],data['coverage']-parent_arrays['coverage'],
            data['eligible_reference_count']-parent_arrays['eligible_reference_count']],groups)
        fixed_arrays = {k:np.load(fixed['arrays'][k]['path']) for k in ['recall','coverage','eligible_reference_count']}
        for k in fixed_arrays:
            assert bind(fixed['arrays'][k]['path']) == fixed['arrays'][k]
        versus_fixed = family_summary(np.c_[data['recall']-fixed_arrays['recall'],data['coverage']-fixed_arrays['coverage'],
            data['eligible_reference_count']-fixed_arrays['eligible_reference_count']],groups)
        load = float(data['eligible_reference_count'].mean()); parent_ratio = load/parent_arrays['eligible_reference_count'].mean()
        fixed_ratio = load/fixed_arrays['eligible_reference_count'].mean()
        zero_increase = float((data['recall'][:,0] == 0).mean()-(parent_arrays['recall'][:,0] == 0).mean())
        gate = reg['transfer_gate']; lower = paired['ci95'][0]
        passed = bool(parent_ratio <= gate['mean_loading_ratio_to_parent_max'] and fixed_ratio <= gate['mean_loading_ratio_to_fixed_cut_max']
            and paired['mean'][6] >= gate['mean_source_coverage_delta_min'] and lower[0] >= gate['paired_B15_lower_min']
            and lower[2] >= gate['paired_B2000_lower_min'] and min(lower[:6]) >= gate['all_six_budget_paired_lower_min']
            and zero_increase <= gate['zero_B15_increase_max'])
        comparisons.append(dict(arm=arm,arrays=bindings,means=data['recall'].mean(0).tolist(),
            source_neighbor_coverage_mean=float(data['coverage'].mean()),loaded_reference_mean=load,
            loaded_reference_quantiles=np.quantile(data['eligible_reference_count'],[0,.05,.5,.95,1]).tolist(),
            mean_loading_ratio_to_parent=float(parent_ratio),mean_loading_ratio_to_fixed_cut=float(fixed_ratio),
            selected_depth_counts=np.bincount(data['selected_depth'],minlength=3).tolist(),
            retained_anchor_counts=np.bincount(data['retained_anchors'],minlength=16).tolist(),
            zero_recovery_fraction=(data['recall'] == 0).mean(0).tolist(),zero_B15_increase=zero_increase,
            parent_paired_difference=paired,fixed_cut_paired_difference=versus_fixed,advance_to_4m=passed))
    write(OUT,dict(status='complete',registration=bind(REG),records=comparisons,
        parent_only_control_all_saved_arithmetic_bitwise=True,all_node_reference_transforms_replayed_bitwise=True,
        every_query_reverse_and_individual_selection_replay=True,full_reference_masked_witnesses=oracle_checks,
        ancestor_and_chosen_window_containment=True,query_outcomes_used_for_selection=False,
        selection_seconds=selection_seconds,restricted_retrieval_seconds=retrieval_seconds,
        elapsed_seconds=time.monotonic()-started,source_anchor_lookup_and_reference_fitting_reused=True,
        metric_population=reg['experimental_population'],density_and_global_geometry=reg['density_and_global_geometry'],
        uncertainty='Pointwise2000 public identity-family bootstrap draws, conditional on fixed references, source anchors and tree. Adaptive-selection and fit-seed uncertainty excluded.',
        source=bind(Path(__file__)),protected_roles_opened=False,completed_utc=now()))
    print('ROUND8 COMPLETE',[(r['arm'],r['mean_loading_ratio_to_parent'],r['advance_to_4m']) for r in comparisons],flush=True)


if __name__ == '__main__':
    {'qualify':extra_qualification,'stage':stage,'run':run}[sys.argv[1]]()
