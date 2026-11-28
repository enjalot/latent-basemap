"""Exact per-owner rank execution for cost-limited atlas population profiles."""
from .common import *
from . import window_population as study, window_population_evaluate as evaluation
from .hierarchy_evaluate import measured_score as original_score
from .hierarchy_score_ids_v3 import canonical_subtruth
from .jobs import spec, enqueue
from experiments.universality_capacity_20261028 import profiles, observed_training
from experiments.benchmark_20261019 import metrics, map_rank_tree, truth
from contextlib import contextmanager
import numpy as np
import sys, time

REG = ROOT/'registrations/hierarchy-window-population-partition-score-v2.json'
QUAL = ROOT/'reports/hierarchy-window-population-partition-score-qualification-v2.json'
ENROLLED = ROOT/'audits/hierarchy-window-population-partition-score-enrollment-v2.json'
EXPERIMENT = 'UC-B2-H12-partition-score-v2'
ORIGINAL_DIRECTORY = study.directory
GLOBAL_ARRAYS = {'budgets', 'budget_labels', 'scaled_fractions'}


def directory(ds): return ROOT/'hierarchy'/ds/'window-population-score-v2'


def registry():
    r = read(REG)
    for b in r['sources']: checked(b)
    checked(r['parent']); return r


def partitioned_score(qm, rm, qi, ri, tr, qo, ro, restricted):
    """Same exact arithmetic/targets, with one masked reference tree per owner."""
    if not restricted: return original_score(qm, rm, qi, ri, tr, qo, ro, False)
    qi, ri = np.asarray(qi, np.int64), np.asarray(ri, np.int64)
    qo, ro = np.asarray(qo), np.asarray(ro)
    assert len(qi) and np.all((qo >= 0) & (qo < 16)) and np.all((ro >= 0) & (ro < 16))
    result = {}; filled = np.zeros(len(qi), bool)
    for label in np.unique(qo):
        ix = np.flatnonzero(qo == label); mask = ro == label
        sub = canonical_subtruth(tr, ix, qi[ix])
        ranks = map_rank_tree.exact_map_rank_tree(qm[ix], rm, qi[ix], ri, sub, eligible_ref_mask=mask)
        value = metrics.score_exact(qm[ix], rm, qi[ix], ri, sub, scaled_fractions=(.0001, .001, .01),
                                    rank_result=ranks, eligible_ref_mask=mask)
        flat = np.concatenate([np.arange(tr['offsets'][i], tr['offsets'][i+1]) for i in ix])
        for key, arr in value.items():
            if not isinstance(arr, np.ndarray):
                if key not in result: result[key] = arr
                continue
            if key == 'truth_offsets':
                result[key] = np.asarray(tr['offsets']).copy()
            elif key in GLOBAL_ARRAYS:
                if key in result: assert np.array_equal(result[key], arr), key
                else: result[key] = arr.copy()
            elif key in profiles.FLAT:
                if key not in result: result[key] = np.empty((len(tr['ids']), *arr.shape[1:]), arr.dtype)
                result[key][flat] = arr
            else:
                assert arr.ndim and len(arr) == len(ix), (key, arr.shape, len(ix))
                if key not in result: result[key] = np.empty((len(qi), *arr.shape[1:]), arr.dtype)
                result[key][ix] = arr
        assert not filled[ix].any(); filled[ix] = True
    assert filled.all()
    for key in ('ids', 'weights'): assert np.array_equal(result['truth_'+key], tr[key]), key
    assert np.allclose(result['excluded_mass'][:, None]+result['eligible_but_missed']+result['recall'], 1, atol=1e-12, rtol=0)
    result['map_rank_backend'] = 'same-exact-tree-per-owner-global-mask; canonical-full-population-budget-and-truth'
    return result


def identical_arrays(a, b):
    ak = {k for k, v in a.items() if isinstance(v, np.ndarray)}
    bk = {k for k, v in b.items() if isinstance(v, np.ndarray)}; assert ak == bk
    for key in ak:
        aa, bb = a[key], b[key]
        equal = np.array_equal(aa, bb, equal_nan=True) if aa.dtype.kind in 'fc' else np.array_equal(aa, bb)
        assert equal, key
    return len(ak)


def qualify():
    start = time.monotonic(); registry(); rng = np.random.default_rng(30103013); checks = []
    for dim in (2, 3):
        for kind in ('random', 'duplicates', 'all_tied'):
            x = rng.normal(size=(512, 19)).astype(np.float32)
            if kind == 'duplicates': x[:32] = x[0]
            ids = (np.arange(512)*17+9).astype(np.uint32); qi = ids[:64]
            rm = rng.normal(size=(512, dim)).astype(np.float32); rm[:48] = 0
            if kind == 'all_tied': rm[:] = 0
            qm = rm[:64].copy(); ro = np.arange(512)%16; qo = ro[:64]
            tr = truth.build_truth(x[:64], x[:256], qi, ids[:256], 'cosine')
            fixed = dict(tr, reference_ids_sha256=truth.array_sha256(ids.astype(np.int64)),
                         reference_ids_set_sha256=truth.array_sha256(np.sort(ids.astype(np.int64))))
            for n, target in ((256, tr), (512, fixed)):
                a = original_score(qm, rm[:n], qi, ids[:n], target, qo, ro[:n], True)
                b = partitioned_score(qm, rm[:n], qi, ids[:n], target, qo, ro[:n], True)
                count = identical_arrays(a, b)
                for i in range(len(qi)):
                    pos = np.flatnonzero((ro[:n] == qo[i]) & (ids[:n] != qi[i]))
                    distance = np.zeros(len(pos), np.float64)
                    for j in range(dim):
                        delta = rm[pos, j].astype(np.float64)-np.float64(qm[i, j]); distance += delta*delta
                    expected = pos[np.lexsort((ids[pos], distance))[:15]]
                    assert np.array_equal(b['map_top15_reference_positions'][i, :len(expected)], expected)
                ix = np.r_[31:0:-1, 0, 7]; sub = canonical_subtruth(target, ix, qi[ix])
                c = partitioned_score(qm[ix], rm[:n], qi[ix], ids[:n], sub, qo[ix], ro[:n], True)
                identical_arrays(profiles.subset(b, ix), c)
                checks.append(dict(dimension=dim, kind=kind, reference_rows=n, exact_array_fields=count,
                                   zero_coverage_queries=int((b['coverage'] == 0).sum())))
    timing = []
    for ds in ('openalex', 'monet'):
        old = ORIGINAL_DIRECTORY(ds); pre = read(old/'prepare.json')
        a = np.load(checked(read(old/'projection.json')['arrays'])); ix = np.arange(4096, 4112)
        qi = a['query_ids']; ri = np.asarray(a['reference_ids'], np.int64); qo = a['query_owner']; ro = a['reference_owner']
        for target_key in ('current_truth', 'fixed_truth'):
            tr = observed_training.load_truth(checked(pre[target_key]).parent)
            sub = canonical_subtruth(tr, ix, qi[ix])
            for model in study.MODELS:
                key = study.KEYS[model]; qm = a['queries_'+key][ix]; rm = a['reference_'+key]
                tick = time.monotonic(); before = original_score(qm, rm, qi[ix], ri, sub, qo[ix], ro, True); old_s = time.monotonic()-tick
                tick = time.monotonic(); after = partitioned_score(qm, rm, qi[ix], ri, sub, qo[ix], ro, True); new_s = time.monotonic()-tick
                count = identical_arrays(before, after)
                timing.append(dict(dataset=ds, target=target_key, model=model, calibration_queries=len(ix),
                    exact_array_fields=count, original_seconds=old_s, partitioned_seconds=new_s))
    immutable(QUAL, dict(status='passed', registration=bind(REG), synthetic=checks, calibration=timing,
        exact_all_array_fields=True, independent_top15_oracle_all_rows=True,
        self_exclusion_full_population_budgets_source_ties_zero_coverage_and_duplicate_order=True,
        scope='Implementation and16fixed calibration queries per arm/target/dataset, not new development outcomes or seed/draw replication. Timings are ordered shared-host observations, not controlled speedup estimates.',
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))


def prepare(ds):
    registry(); assert read(QUAL)['status'] == 'passed'; out = directory(ds); out.mkdir(parents=True, exist_ok=True)
    old = ORIGINAL_DIRECTORY(ds); pre = read(old/'prepare.json'); projection = read(old/'projection.json')
    assert projection['all_original_queries_and262144_references_bitwise_equal']
    originals = [old/name for name in ('prepare.json', 'projection.json', 'baseline-subsets.json')]
    originals += [old/(tag+'.json') for tag in study.registry()['inputs'][ds]['baseline_profiles']]
    aliases = []
    for p in originals:
        assert read(p)['status'] == 'complete'; target = out/p.name; os.link(p, target)
        assert sha(p) == sha(target); aliases.append(dict(original=bind(p), alias=bind(target)))
    immutable(out/'execution-prepare.json', dict(status='complete', registration=bind(REG), scientific_registration=bind(study.REG),
        dataset=ds, aliases=aliases, policy='Exact existing preparation/projection and baseline manifests; no new point coordinates or source targets.', completed_utc=now()))


@contextmanager
def execution():
    old_directory, old_score, old_write = study.directory, evaluation.measured_score, evaluation.immutable
    def record(path, value):
        old_write(path, dict(value, execution_registration=bind(REG), execution_strategy='same exact ranks with an owner-specific global reference mask'))
    study.directory = directory; evaluation.measured_score = partitioned_score; evaluation.immutable = record
    try: yield
    finally: study.directory, evaluation.measured_score, evaluation.immutable = old_directory, old_score, old_write


def attempt(ds, population, model):
    registry(); assert read(QUAL)['status'] == 'passed'; out = directory(ds)
    assert read(out/'execution-prepare.json')['status'] == 'complete'
    tag = population+'-'+model; old = ORIGINAL_DIRECTORY(ds); before = old/(tag+'.json')
    receipt_path = ROOT/'jobs'/('37-window-population-score-'+ds+'-'+tag)/'receipt.json'; receipt = read(receipt_path)
    if receipt['status'] == 'complete':
        assert read(before)['status'] == 'complete'; os.link(before, out/before.name); mode = 'reuse_completed_exact_profile'
        assert bind(before)['sha256'] == bind(out/before.name)['sha256']
    else:
        assert receipt['status'] == 'failed' and not before.exists()
        cost = read(old/(tag+'-cost.json')); assert cost['status'] == 'resource_limited'
        assert cost['bound_seconds'] == study.score_seconds(population)
        with execution(): evaluation.score(ds, population, model)
        mode = 'new_exact_partitioned_execution_after_cost_limit'
    immutable(out/(tag+'-execution.json'), dict(status='complete', registration=bind(REG), scientific_registration=bind(study.REG),
        dataset=ds, population=population, model=model, prior_attempt=bind(receipt_path), disposition=mode,
        profile=bind(out/(tag+'.json')), unchanged_wall_seconds=study.score_seconds(population), completed_utc=now()))


def compare(ds, population):
    registry()
    with execution(): evaluation.compare(ds, population)


def density(ds):
    registry()
    with execution(): evaluation.density(ds)


def register():
    from .scheduler_v3 import admission_lock, campaign_disk_used
    from .capacity_dimension import forecast
    from .operational import contract
    import shutil
    parent = study.registry(); failures = []
    for p in (ROOT/'jobs').glob('37-window-population-score-*/receipt.json'):
        v = read(p)
        if v['status'] == 'failed':
            j = read(p.parent/'spec.json'); ds, pop, model = j['argv'][-3:]
            cost = ORIGINAL_DIRECTORY(ds)/(pop+'-'+model+'-cost.json')
            assert read(cost)['status'] == 'resource_limited'; failures.append(dict(receipt=bind(p), cost=bind(cost)))
    assert failures
    for ds in ('openalex','monet'): assert read(ORIGINAL_DIRECTORY(ds)/'projection.json')['status'] == 'complete'
    paths = list(dict.fromkeys([str(__file__), *[b['path'] for b in parent['sources']]])); jobs = []
    def need(p, status='complete'): return dict(path=str(p), **({} if status is None else dict(status=status)))
    def draft(action, ds='shared', args=(), seconds=180, memory=4, outputs=(), deps=()):
        jid = '38-window-population-'+action+'-'+ds+('-'+'-'.join(args) if args else '')
        jobs.append(dict(id=jid, action=action, dataset=ds, args=list(args), seconds=seconds, threads=2, gpu=False,
            memory=memory, outputs=list(map(str,outputs)), dependencies=list(deps)))
        return ROOT/'jobs'/jid/'receipt.json'
    draft('qualify', seconds=600, memory=8, outputs=[QUAL], deps=[need(ORIGINAL_DIRECTORY(ds)/'projection.json') for ds in ('openalex','monet')])
    for ds in ('openalex','monet'):
        out = directory(ds)
        draft('prepare', ds, seconds=120, outputs=[out/'execution-prepare.json'],
              deps=[need(QUAL,'passed'), need(ORIGINAL_DIRECTORY(ds)/'baseline-subsets.json')])
        for pop in study.POPULATIONS:
            attempts=[]
            for model in (('local_bary',) if pop == '262144' else study.MODELS):
                tag = pop+'-'+model; prior = ROOT/'jobs'/('37-window-population-score-'+ds+'-'+tag)/'receipt.json'
                attempts.append(draft('attempt', ds, (pop,model), seconds=study.score_seconds(pop), memory=12,
                    outputs=[out/(tag+'.json'),out/(tag+'-execution.json')], deps=[need(out/'execution-prepare.json'),need(prior,None)]))
            draft('compare', ds, (pop,), outputs=[out/(pop+'-contrasts.json')],
                  deps=[need(out/'execution-prepare.json'),*[need(p,None) for p in attempts]])
        draft('density', ds, seconds=300, outputs=[out/'density-contrasts.json'], deps=[need(out/(p+'-contrasts.json')) for p in study.POPULATIONS])
    with admission_lock(ROOT):
        bounds = forecast(jobs)
        closure_path=ROOT/'capacity-full-corpus/monet/unstarted-cost-closure-v1.json';closure=read(closure_path)
        assert closure['status']=='unresolved_resource_limited' and closure['all_seven_jobs_unstarted_and_transitively_unreachable']
        postpeak=parent['forecasts']['post_capacity_peak_gib']-closure['future_full_coordinate_gib_bound_released']+.002+.04
        peak=max(postpeak,parent['forecasts']['combined_peak_gib']);assert peak<6
        assert shutil.disk_usage('/data').free/GIB-max(0,peak-campaign_disk_used(ROOT)/GIB)>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+sum(j['seconds']+20 for j in jobs) < datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG, dict(status='registered', experiment_id=EXPERIMENT, created_utc=now(), parent=bind(study.REG),
            campaign=bind(ROOT/'operational-contract-v2.json'), sources=[bind(p) for p in paths], known_cost_failures=failures,
            hypothesis='Per-query filtering of one combined chart tree wastes work on references that are never eligible. Grouping fixed-owner queries and constructing masked per-window trees may lower exact scoring cost without changing any numerical result.',
            design='Same production exact-rank kernel and FP64 distances with a global mask per owner instead of per-query eligibility CSR on a combined tree. Every full source target/weight and original full reference population remains in scoring and budget denominators. Stitch exact per-query/flat-target arrays back to canonical order.',
            qualification='All numerical output arrays match the original scorer on2D/3D random, duplicate and all-tied fixtures, self exclusion, source/map ties, zero coverage, fixed-target competition and duplicate/reordered queries. Independent exhaustive top15 oracle includes zero-coverage rows. Both datasets/all4models/both1Mtarget definitions compare16fixed calibration queries before production.',
            dispatch='Wait for each original score attempt to terminate. Reuse every successful original profile exactly; only explicit cost-limited missing profiles receive a new scoring attempt. No live job is interrupted and no successful profile is recomputed. Original gates, failed receipts, comparisons and source files remain unchanged.',
            controls='Same1024density queries,16windows,coordinates,source truth,scientific contrasts and uncertainty. This changes evaluation execution, not the map, serving algorithm or research hypothesis about population quality.',
            limits='Original4xcal256 extrapolation+60 gate and600/1800second score bounds unchanged. One attempt per missing cell; another cost/validity failure stays unresolved. Partial analyses retain missing cells; no automatic retries or4Mextension.',
            forecast=dict(**bounds,new_retained_gib_bound=.04,qualification_wall_seconds=600,zero_new_gpu_hours=True,
                post_capacity_peak_gib=postpeak,combined_peak_gib=peak,unstarted_storage_release=bind(closure_path),
                storage_basis='Reuse immutable projection/source manifests and existing profiles by hardlink. Only missing score arrays and new execution/comparison receipts add storage. Previously retired full-MONET projection reservation is not implicitly re-admitted.'), stages=jobs))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+d['args']
            j=spec(d['id'],MODULE+'.window_population_partition_score_v2',args,threads=2,memory=d['memory'],seconds=d['seconds'],disk=.004,
                outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths,
                category='diagnostic' if d['action']=='qualify' else 'preparation' if d['action']=='prepare' else 'experiment')
            j['research_phase']='larger_followup';enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[d['id'] for d in jobs],forecast=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecast'],indent=2))


if __name__ == '__main__': globals()[sys.argv[1]](*sys.argv[2:])
