"""Prospective population stress of a fixed, reusable overview/local atlas."""
from .common import *
from . import hierarchy_atlas as atlas, hierarchy_math as geometry
from . import hierarchy_overview_charts as overview, native_support as native
from . import native_support_fast as fast, anchor_objective as arrival
from . import capacity_dimension
from .jobs import spec, enqueue
from experiments.universality_capacity_20261028 import sources, observed_training, profiles
from experiments.benchmark_20261019 import truth
import numpy as np
import sys, time

REG = ROOT/'registrations/hierarchy-window-population-v1.json'
QUAL = ROOT/'reports/hierarchy-window-population-qualification-v1.json'
ENROLLED = ROOT/'audits/hierarchy-window-population-enrollment-v1.json'
EXPERIMENT = 'UC-B2-H12-window-population-v1'
SMALL, LARGE = 262144, 1000000
MODELS = ('overview_window', 'local_anchor_overview', 'local_bary', 'local_attraction')
POPULATIONS = ('262144', '1000000', '1000000-fixed262144')
KEYS = dict(overview_window='global', local_anchor_overview='root_local_anchors',
            local_bary='local', local_attraction='attraction', overview_all='global')


def directory(ds): return ROOT/'hierarchy'/ds/'window-population-v1'


def registry():
    r = read(REG)
    for b in r['sources']: checked(b)
    return r


def score_seconds(population): return 600 if population == '262144' else 1800


def frozen_positions(ds):
    """Identity mapping, never a new choice based on an observed response."""
    q, pos, _ = atlas.query_pack(ds, atlas.registry())
    path = PREV/'data'/ds/'density-truth-v1/complete.json'
    inherited = np.asarray(read(path)['query_pack_positions'], np.int64)
    lookup = {int(v): i for i, v in enumerate(pos)}
    selected = np.asarray([lookup[int(v)] for v in inherited], np.int64)
    assert len(selected) == len(np.unique(selected)) == 1024 and (selected < 4096).all()
    assert np.array_equal(pos[selected], inherited)
    return dict(density_role=bind(path), atlas_positions=selected.tolist(),
                query_pack_positions=inherited.tolist(),
                query_ids_sha256=truth.array_sha256(np.asarray(q['ids'][inherited], np.int64)),
                query_families_sha256=truth.array_sha256(q['families'][inherited]))


def qualify():
    from .hierarchy_evaluate import measured_score, eligible
    from .hierarchy_score_ids_v3 import canonical_subtruth
    from experiments.benchmark_20261019 import metrics
    r = registry(); assert read(checked(r['exact_selection_qualification']))['status'] == 'passed'
    rng = np.random.default_rng(30103012)
    x = rng.normal(size=(512, 19)).astype(np.float32)
    q = rng.normal(size=(16, 19)).astype(np.float32)
    ids = np.arange(512, dtype=np.uint32)*17+3
    qi = np.arange(16, dtype=np.uint32)+100000
    source = truth.build_truth(q, x[:256], qi, ids[:256], 'cosine')
    fixed = dict(source, reference_ids_sha256=truth.array_sha256(ids.astype(np.int64)),
                 reference_ids_set_sha256=truth.array_sha256(np.sort(ids.astype(np.int64))))
    rm = rng.normal(size=(512, 2)).astype(np.float32); rm[:64] = 0
    qm = np.zeros((16, 2), np.float32); ro = np.arange(512)%16; qo = np.arange(16)
    before = measured_score(qm, rm[:256], qi, ids[:256], source, qo, ro[:256], True)
    after = measured_score(qm, rm, qi, ids, fixed, qo, ro, True)
    dense = metrics.score_exact(qm, rm, qi, ids, fixed, scaled_fractions=(.0001, .001, .01),
                                **eligible(qo, ro, ids))
    for k in ('recall', 'coverage', 'rank_strictly_closer', 'rank_tie_count', 'map_top15_reference_positions'):
        assert np.array_equal(after[k], dense[k]), k
    assert np.array_equal(before['coverage'], after['coverage'])
    assert np.all(after['rank_strictly_closer'] >= before['rank_strictly_closer'])
    assert np.all(after['rank_tie_count'] >= before['rank_tie_count'])
    assert np.all(after['recall'][:, :3] <= before['recall'][:, :3]+1e-12)
    ix = np.array([7, 3, 0, 7]); sub = canonical_subtruth(fixed, ix, qi[ix])
    reordered = measured_score(qm[ix], rm, qi[ix], ids, sub, qo[ix], ro, True)
    assert np.array_equal(reordered['recall'], after['recall'][ix])
    after.update(query_ids=qi, query_families=np.arange(16))
    selected = profiles.subset(after, ix)
    for k in ('truth_offsets', 'truth_ids', 'truth_weights', 'recall'):
        assert np.array_equal(selected[k], reordered[k]), k
    immutable(QUAL, dict(status='passed', registration=bind(REG),
        exhaustive_restricted_fractional_tie_ranks=True, canonical_uint32_subset_ids=True,
        duplicate_order_subset_alignment=True, fixed_target_coverage_and_rank_monotonicity=True,
        inherited_exact_selection_qualification=r['exact_selection_qualification'],
        scope='Implementation fixtures only. Each real projection must also reproduce all original queries and262144reference coordinates/owners exactly.',
        completed_utc=now()))


def prepare(ds):
    start = time.monotonic(); r = registry(); assert read(QUAL)['status'] == 'passed'
    out = directory(ds); out.mkdir(parents=True, exist_ok=True); inp = r['inputs'][ds]
    source = sources.Source(ds); ref = source.role('reference_clean', LARGE)
    q, pos, _ = atlas.query_pack(ds, atlas.registry()); qi = np.asarray(q['ids'][pos], np.int64)
    ri = np.asarray(ref.ids, np.int64); selected = np.asarray(r['query_roles'][ds]['atlas_positions'], np.int64)
    old = np.load(checked(read(checked(inp['projection']))['arrays']))
    assert np.array_equal(qi, old['query_ids']) and np.array_equal(ri[:SMALL], old['reference_ids'])
    assert truth.array_sha256(qi[selected]) == r['query_roles'][ds]['query_ids_sha256']
    assert truth.array_sha256(q['families'][pos[selected]]) == r['query_roles'][ds]['query_families_sha256']
    assert not np.isin(qi, ri).any() and np.array_equal(ri, ri.astype(np.uint32))
    current = observed_training.load_truth(checked(inp['truth_current']).parent)
    assert current['query_ids_sha256'] == truth.array_sha256(qi)
    assert current['reference_ids_sha256'] == truth.array_sha256(ri)
    original = checked(inp['truth_small']); target = out/'truth-fixed262144-at1000000'; target.mkdir()
    for p in original.parent.iterdir():
        if p.name != 'truth.json':
            os.link(p, target/p.name); assert p.stat().st_ino == (target/p.name).stat().st_ino
    immutable(target/'truth.json', dict(read(original),
        reference_ids_sha256=truth.array_sha256(ri), reference_ids_set_sha256=truth.array_sha256(np.sort(ri)),
        source_reference_rows=SMALL, scored_candidate_reference_rows=LARGE,
        source_truth_manifest=inp['truth_small'], backend='fixed-target-rebinding-of-qualified-CUDA-truth'))
    a, b = [observed_training.load_truth(p) for p in (original.parent, target)]
    for k in ('offsets', 'ids', 'weights', 'cutoff', 'eligible_counts'): assert np.array_equal(a[k], b[k]), k
    assert a['query_ids_sha256'] == truth.array_sha256(qi)
    path = out/'roles.npz'
    np.savez_compressed(path, query_ids=qi, query_positions=pos, query_families=q['families'][pos],
                        selected_positions=selected, reference_ids=ri.astype(np.uint32))
    immutable(out/'prepare.json', dict(status='complete', registration=bind(REG), dataset=ds,
        roles=bind(path), inherited=inp, fixed_truth=bind(target/'truth.json'),
        current_truth=inp['truth_current'], small_truth=inp['truth_small'],
        fixed_truth_arrays_exact=True, source_bindings=source.source_bindings,
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()


def project(ds):
    start = time.monotonic(); r = registry(); out = directory(ds); pre = read(out/'prepare.json'); inp = pre['inherited']
    roles = np.load(checked(pre['roles'])); source, support, x = atlas.support(ds)
    old = np.load(checked(read(checked(inp['projection']))['arrays']))
    original = np.load(checked(read(checked(inp['source_projection']))['arrays']))
    prior = np.load(checked(read(checked(inp['arrival_projection']))['arrays']))
    tree = np.load(checked(read(checked(inp['overview_prepare']))['router']))
    root = np.load(checked(read(checked(inp['global_fit']))['coordinates']))
    local = np.load(checked(read(checked(inp['local_fit']))['coordinates']))
    serving = np.load(checked(read(checked(inp['arrival_prepare']))['serving_state']))
    a, b = r['kernel']['a'], r['kernel']['b']; owner = tree['training_owner']
    before = [atlas.sha_bytes(z) for z in (root, local)]
    q, pos, _ = atlas.query_pack(ds, atlas.registry()); qx = q['vectors'][pos]; qi = roles['query_ids']

    def place(v, ids):
        times = {}; tick = time.monotonic()
        gn, gd = fast.nearest(v, x, ids, support.ids)
        times['global_anchor_seconds'] = time.monotonic()-tick; tick = time.monotonic()
        global_z = geometry.interpolation(root, gn, gd)
        labels = overview.spatial.route(global_z, tree, 4)-16
        nn, dd = atlas.local_search(x, v, support.ids, ids, owner, labels)
        times['routing_local_anchor_seconds'] = time.monotonic()-tick; tick = time.monotonic()
        rz = geometry.interpolation(root, nn, dd); lz = geometry.interpolation(local, nn, dd)
        az, stats = arrival.kernel.place(local, nn, dd, labels, serving['negative_candidates'], a, b, 0.)
        times['coordinate_seconds'] = time.monotonic()-tick
        return dict(global_z=global_z, root_local=rz, local=lz, attraction=az, owner=labels,
                    global_neighbors=gn, global_distances=gd, local_neighbors=nn, local_distances=dd,
                    stats=stats, seconds=times)

    timings = []
    for _ in range(2):
        tick = time.monotonic(); cal = place(qx[4096:], qi[4096:]); timings.append(time.monotonic()-tick)
    forecast = 4*timings[-1]*(LARGE+len(qx))/1024+240
    immutable(out/'projection-cost.json', dict(status='admitted' if forecast < 1200-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG), calibration_rows=1024, cold_seconds=timings[0], warm_seconds=timings[1],
        forecast_remaining_seconds=forecast, bound_seconds=1200,
        formula='4*complete calibration placement warm time*(1M+5120)/1024+240 for source reads/validation/storage', created_utc=now()))
    assert forecast < 1200-(time.monotonic()-start)
    ref = source.role('reference_clean', LARGE); assert np.array_equal(ref.ids, roles['reference_ids'])
    tick = time.monotonic(); rx = ref.materialize(); read_seconds = time.monotonic()-tick
    arrays = {k: roles[k] for k in roles.files}
    arrays['query_boundary_margin'] = old['query_boundary_margin']
    arrays['overview_query_boundary_margin'] = old['overview_query_boundary_margin']
    costs = {}; statistics = {}
    for name, v, ids in (('queries', qx, qi), ('reference', rx, ref.ids)):
        tick = time.monotonic(); value = place(v, ids); elapsed = time.monotonic()-tick
        n = len(qi) if name == 'queries' else SMALL
        owner_key = 'query_owner' if name == 'queries' else 'reference_owner'
        for key in ('global_neighbors', 'global_distances'):
            assert np.array_equal(value[key][:n], original[name+'_'+key]), (name, key)
        for key in ('local_neighbors', 'local_distances'):
            assert np.array_equal(value[key][:n], old[name+'_'+key]), (name, key)
        assert np.array_equal(value['owner'][:n], old[owner_key])
        for key, saved in (('global_z', 'global'), ('root_local', 'root_local_anchors'), ('local', 'local')):
            assert np.array_equal(value[key][:n], old[name+'_'+saved]), (name, key)
            arrays[name+'_'+saved] = value[key]
        assert np.array_equal(value['attraction'][:n], prior[name+'_attraction'])
        arrays[name+'_attraction'] = value['attraction']; arrays[owner_key] = value['owner'].astype(np.uint8)
        statistics[name] = arrival.statistics(value['stats']); costs[name] = dict(total_seconds=elapsed, **value['seconds'])
        if name == 'queries':
            assert np.array_equal(value['stats'], prior['optimizer_attraction'])
            arrays['optimizer_attraction'] = value['stats']
            for ix in (np.arange(31, -1, -1), np.array([0]), np.r_[32:64, 0:32, 0]):
                witness = place(np.ascontiguousarray(v[ix]), np.ascontiguousarray(ids[ix]))
                for key in ('global_z', 'root_local', 'local', 'attraction', 'owner', 'stats'):
                    assert np.array_equal(witness[key], value[key][ix]), key
        del value
    assert before == [atlas.sha_bytes(z) for z in (root, local)]
    path = out/'projection.npz'; np.savez_compressed(path, **arrays)
    with np.load(path) as loaded:
        for k, v in arrays.items(): assert np.array_equal(loaded[k], v), k
    immutable(out/'projection.json', dict(status='complete', registration=bind(REG), dataset=ds,
        preparation=bind(out/'prepare.json'), arrays=bind(path), fits={k: inp[k] for k in ('global_fit', 'local_fit')},
        queries=len(qi), reference_rows=LARGE, inherited_support_rows=65536, window_count=16,
        all_original_queries_and262144_references_bitwise_equal=True,
        global_and_local_anchor_ids_distances_exact=True, original_query_optimizer_statistics_exact=True,
        singleton_reverse_mixed_duplicate_reload_exact=True, frozen_training_coordinates=True,
        reference_loading_seconds=read_seconds, placement_seconds=costs, optimizer_statistics=statistics,
        timing_scope='Includes new source reads and all four placements. Existing fits/source truths have inherited costs; this is not a fresh singleton latency benchmark.',
        geometry_scope='Owner-window distances only for raw local coordinates. Root is a persistent separate overview. New reference points never refit or move existing coordinates.',
        source_pca_verified_rows=source.verified_rows, elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    source.close()


def dispatch(action, *args):
    from . import window_population_evaluate as evaluation
    getattr(evaluation, action)(*args)


def register():
    from . import window_population_evaluate as evaluation
    from .scheduler_v3 import admission_lock, campaign_disk_used
    from .operational import contract
    import shutil
    assert not REG.exists(); inputs = {}; roles = {}
    for ds in ('openalex', 'monet'):
        p = overview.directory(ds); h7 = arrival.directory(ds, 'overview'); h6 = native.directory(ds)
        inputs[ds] = dict(overview_prepare=bind(p/'prepare.json'), projection=bind(p/'projection.json'),
            global_fit=bind(p/'global-fit.json'), local_fit=bind(p/'local-fit.json'),
            source_projection=bind(atlas.directory(ds)/'projection.json'),
            arrival_prepare=bind(h7/'prepare.json'), arrival_projection=bind(h7/'projection.json'),
            truth_current=bind(h6/'truth-1000000/truth.json'), truth_small=bind(p/'truth-clean-262144/truth.json'),
            baseline_profiles={
                '262144-overview_all': bind(p/'262144-root_all.json'),
                '262144-overview_window': bind(p/'262144-root_window.json'),
                '262144-local_anchor_overview': bind(p/'262144-root_local_anchors.json'),
                '262144-local_attraction': bind(h7/'262144-attraction.json'),
                '1000000-overview_all': bind(h6/'1000000-d2_small.json')})
        roles[ds] = frozen_positions(ds)
        for binding in inputs[ds]['baseline_profiles'].values(): assert read(checked(binding))['status'] == 'complete'
    parents = [overview.REG, arrival.REG, fast.REG, native.REG]
    sourcepaths = [__file__, evaluation.__file__, capacity_dimension.__file__]
    for p in parents: sourcepaths += [v['path'] for v in read(p)['sources']]
    sourcepaths = list(dict.fromkeys(map(str, sourcepaths)))
    jobs = []
    def need(p, status='complete'): return dict(path=str(p), **({} if status is None else dict(status=status)))
    def draft(action, ds='shared', args=(), seconds=180, threads=2, memory=8, disk=.004, gpu=False, outputs=(), deps=()):
        jid = '37-window-population-'+action+'-'+ds+('-'+'-'.join(map(str, args)) if args else '')
        jobs.append(dict(id=jid, action=action, dataset=ds, args=list(map(str, args)), seconds=seconds,
            threads=threads, memory=memory, disk=disk, gpu=gpu, outputs=list(map(str, outputs)), dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    archives = [need(ROOT/'archives'/f'{ds}-A4000000-w2048-d3-s42.json') for ds in inputs]
    draft('qualify', seconds=180, memory=2, outputs=[QUAL], deps=archives)
    for ds in inputs:
        out = directory(ds)
        draft('prepare', ds, seconds=120, outputs=[out/'prepare.json'], deps=[need(QUAL, 'passed')])
        draft('project', ds, seconds=1200, threads=4, memory=16, disk=.06, gpu=True,
              outputs=[out/'projection.json'], deps=[need(out/'prepare.json')])
        reuse = draft('reuse', ds, seconds=120, outputs=[out/'baseline-subsets.json'], deps=[need(out/'prepare.json')])
        receipts = {}
        for pop in POPULATIONS:
            receipts[pop] = []
            for model in (('local_bary',) if pop == '262144' else MODELS):
                receipts[pop].append(draft('score', ds, (pop, model), seconds=score_seconds(pop), memory=12,
                    outputs=[out/(pop+'-'+model+'.json')], deps=[need(out/'projection.json')]))
            draft('compare', ds, (pop,), outputs=[out/(pop+'-contrasts.json')],
                  deps=[need(out/'prepare.json'), need(reuse, None), *[need(p, None) for p in receipts[pop]]])
        draft('density', ds, seconds=300, outputs=[out/'density-contrasts.json'],
              deps=[need(out/(p+'-contrasts.json')) for p in POPULATIONS])
    with admission_lock(ROOT):
        bounds = capacity_dimension.forecast(jobs)
        previous = read(ROOT/'registrations/hierarchy-overlap-coverage-v1.json')['forecasts']
        postpeak = previous['post_capacity_peak_gib']+.15; peak = max(postpeak, previous['combined_peak_gib'])
        assert peak < 6
        actual = campaign_disk_used(ROOT)/GIB
        assert shutil.disk_usage('/data').free/GIB-max(0, peak-actual) >= 60
        assert shutil.disk_usage('/data2').free/GIB >= 60 and shutil.disk_usage('/').free/GIB >= 20
        # Even all new stages serially fit. Existing jobs remain governed by
        # their separate whole-roster forecasts and scheduler deadline checks.
        serial = sum(j['seconds']+20 for j in jobs)
        assert datetime.now(timezone.utc).timestamp()+serial < datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG, dict(status='registered', experiment_id=EXPERIMENT, created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'), parents=[bind(p) for p in parents],
            sources=[bind(p) for p in sourcepaths], inputs=inputs, query_roles=roles,
            exact_selection_qualification=bind(fast.QUAL), kernel=read(arrival.REG)['kernel'], phase='larger_followup',
            question='Does the unchanged reusable overview/local atlas preserve useful detail as unseen candidate population grows from262144 to1M?',
            hypotheses='Separate window exclusion, owner-restricted source-anchor interpolation, learned local geometry and attraction-only independent arrival placement. More candidates may degrade ranking despite exactly fixed coordinates; unchanged fixed-target coverage isolates competition within windows.',
            controls='Both datasets. Same65,536support,16overview windows,2Droot/local fits,source15 anchors/weights and32-step H7 attraction. Four window-scoped cells plus retained unrestricted root at current targets. Raw local barycenter and attraction share the same coordinate frame. No cross-chart raw distances, new fits, graphs, embeddings or source truth.',
            roles='Exactly the existing1024density-development query families, mapped by frozen query-pack positions before new outcomes;256existing calibration queries for score timing and1024calibration points for placement timing. The full5120query projections remain for identity checks. Prior exposed4096-query controls are subset by exact identities, never compared through their old aggregate. No confirmation/sealed reserve or seed/draw replication.',
            populations=list(POPULATIONS), models=list(MODELS),
            source_truth='Reuse H6 CUDA-FP32 source15 truth at1M and H5 at262144. Rebind only canonical candidate IDs for fixed262144targets under1Mcompetition. Keep distinct from CPU-FP64 neural full-corpus truth. Full target mass remains in denominators.',
            raw_frame_bridge='New262144raw-local-bary score avoids assuming FP32 rank invariance under similarity alignment. Other three old small-population controls and unfiltered global controls retain exact coordinate identities.',
            projection='Qualified exact top-k/stable-tie global source lookup, original local source search, frozen routing and interpolation/H7 kernel. Every old query and262144reference anchor ID/distance, owner and coordinate must match bitwise. Query optimizer stats, reorder/singleton/mixed/duplicate/reload and frozen training coordinates are checked.',
            evaluation='All six budgets, source-excess, zero/quantile tails, inverse budgets and unreachable fractions, coverage/excluded/eligible-missed decomposition, candidate payload, per-window coordinate density/collisions and original-source/overview boundary cohorts. Paired conditional2000family intervals for each controlled step and density contribution. Population-only changes must not move coordinates.',
            gates=dict(useful_B15_lower=.005, B2000_lower_guard=-.005, zero_B15_upper_guard=.01),
            promotion='Not assessed. Original exploratory useful/harm gates unchanged; negative results apply only to the measured factors/populations. Missing comparisons remain unresolved.',
            stopping='One bounded attempt per cell. Projection4xcalibration plus240s within1200s; score4x256query calibration extrapolation plus60s within600/1800s. No timing-based favorable model selection, changed threshold, automatic retry or4Mextension. Analyses retain all available pairs and name missing cells after terminal attempts. A future4Mstudy needs its own identity/complete forecast.',
            forecasts=dict(**bounds, new_retained_gib_bound=.15, post_capacity_peak_gib=postpeak, combined_peak_gib=peak,
                new_all_stages_serial_seconds_bound=serial, storage_dependency='Both wide-fit archives precede qualification; no overlap with large fit scratch. Full live reservations and existing physical floors still apply.',
                inherited_cost='H5fits/graphs/projections,H7placement,H6truth/global profiles are already charged separately. New source reads, projection, scoring, failed attempts and subsets are charged here. No inherited coordinate-cache recreation is hidden.'), stages=jobs))
        for d in jobs:
            action = d['action']; args = [action]+([] if d['dataset']=='shared' else [d['dataset']])+d['args']
            if action not in ('qualify', 'prepare', 'project'): args = ['dispatch', *args]
            j = spec(d['id'], MODULE+'.window_population', args, threads=d['threads'], memory=d['memory'],
                seconds=d['seconds'], disk=d['disk'], gpu=d['gpu'], outputs=d['outputs'], card='U8',
                experiment=EXPERIMENT, registration=REG, sources=sourcepaths,
                category='preparation' if action in ('qualify', 'prepare', 'reuse') else 'experiment')
            j['research_phase']='larger_followup'; j['priority']=40
            j['env']={'NVIDIA_TF32_OVERRIDE':'0', 'CUBLAS_WORKSPACE_CONFIG':':4096:8'}
            enqueue(j, [need(ENROLLED), *d['dependencies']])
        immutable(ENROLLED, dict(status='complete', registration=bind(REG), jobs=[d['id'] for d in jobs], forecasts=bounds, created_utc=now()))
    print(json.dumps(read(REG)['forecasts'], indent=2))


if __name__ == '__main__': globals()[sys.argv[1]](*sys.argv[2:])
