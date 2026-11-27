"""Paired source/map radius scaling on the existing nested projection ladder."""
from .common import *
from .neighbor_radius_core import measurements, columns
from .global_structure_core import family_summary
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from experiments.benchmark_20261019.truth import array_sha256
from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
from experiments.benchmark_20261019.metrics import _map_distance
import numpy as np
import sys
import time

REG = ROOT/'registrations/nested-neighbor-radius-audit-v2.json'
OUT = ROOT/'reports/nested-neighbor-radius-audit-v2.json'
COUNTS = [1000000,2000000,4000000,8000000]
ARMS = ['cold1000','cold1000-fermi-u65536']
FLOORS = [0.,.0001,.001,.01]


def register():
    earlier=ROOT/'reports/nested-reference-forecast-v1.json'
    eight=ROOT/'registrations/round02-comparison-8000000-v1.json'
    forecast=read(earlier); final=read(eight)
    roster=[]
    for arm in ARMS:
        original=next(x for x in forecast['records'] if x['arm']==arm)
        sources=original['sources']+[bind(final['candidates'][arm])]
        assert len(sources)==4
        for n,b in zip(COUNTS,sources):
            assert b==bind(b['path']); s=read(b['path'])
            assert s['status']=='complete' and s['reference_count']==n and s['query_count']==4096
            assert s['identity']['reference_panel']==f'projection-{n}'
            assert s['identity']['query_role']=='dev_queries' and not s['sealed_test_opened']
            roster.append(dict(arm=arm,reference_count=n,score=b))
    qualification=ROOT/'reports/neighbor-radius-core-qualification-v1.json'
    assert read(qualification)['status']=='passed'
    deps=[Path(__file__).with_name(n) for n in ['neighbor_radius_core.py','global_structure_core.py']]
    deps += [REPO/'experiments/benchmark_20261019'/n for n in ['metrics.py','truth.py','density_curve_score_v4.py']]
    immutable(REG,dict(status='registered',roster=roster,reference_counts=COUNTS,arms=ARMS,
        qualification=bind(qualification),dependencies=[bind(p) for p in deps],producer=bind(Path(__file__)),
        previous_registration=bind(ROOT/'registrations/nested-neighbor-radius-audit-v1.json'),
        failed_previous_job=bind(ROOT/'jobs/nested-neighbor-radius-audit-v1/receipt.json'),
        identity_adapter_qualification=bind(ROOT/'reports/neighbor-radius-identity-qualification-v2.json'),
        identity_amendment='Hash query IDs in canonical int64, matching the existing scorer; verify the stored integer IDs round-trip without changing values. Original file hashes, populations and metric arithmetic are unchanged.',
        earlier_forecast=bind(earlier),eight_million_roster=bind(eight),
        metadata=bind(ROOT/'registrations/public-dev-metadata-v1.json'),output=str(OUT),
        cosine_cutoff_floors=FLOORS,primary_cosine_cutoff_floor=.001,k=15,
        source_definition='Euclidean radius between unit-normalized source vectors is sqrt(2*max(source cosine cutoff,0)); use the cached exact top15 truth cutoff. No high-dimensional vectors are opened.',
        map_definition='Square root of the exact full-reference map top15 squared-distance cutoff; normalize by the square root of the fixed root-rectangle area. Verify all saved top15 pair distances and one full-reference cutoff witness per map.',
        eligibility='At each cosine floor, use one common query mask: all four source cutoffs exceed the floor, and all eight map radii are positive. Report exclusions and each zero count. Do not impute zeros or silently change the paired population.',
        statistics='Per-query OLS of log radius on log reference count, alpha=-slope; three adjacent contraction exponents; mean log radii; log-radius OLS residual RMSE. Paired occupancy-minus-cold exponents use identical queries. Bootstrap all columns jointly by public identity families, 2000 draws.',
        scope='Post-outcome descriptive audit of two already evaluated families and one fixed seed. The 1M condition is a nested projection-prefix refit, not the separate heldout-1M refit. Reference coordinates and independent query placements are recomputed at each scale. Source queries and nested reference identities are fixed. This is not a new scientific round, a prospective forecast, a universal scaling law, an intrinsic-dimension estimate or a causal crowding test.',
        uncertainty='Intervals condition on fixed reference populations and fitted maps. They do not cover reference-sampling, fit-seed, source approximate-distance arithmetic, model selection or post-outcome choice uncertainty.',
        literature=dict(title='Maximum Likelihood Estimation of Intrinsic Dimension',authors='Levina and Bickel',year=2004,
            url='https://papers.nips.cc/paper/2004/file/74934548253bcab8490ebd74afed7031-Paper.pdf',
            connection='Equation 2 motivates neighbor-radius dependence on sample size under iid locally smooth density. Here the maps are refitted and assumptions are unverified; report finite-scale contraction directly, not inverse slopes as dimensions. The MLE estimator is not implemented.'),
        protected_roles_opened=False,registered_utc=now()))
    jid='nested-neighbor-radius-audit-v2'
    job(jid,[PYTHON,'-m',MODULE+'.neighbor_radius_audit','run'],seconds=600,threads=2,memory=4,disk=.02,
        outputs=[OUT],dependencies=[REG,qualification,*[x['score']['path'] for x in roster]],priority=46)
    validate(read(ROOT/'specs'/(jid+'.job.json')),read(ROOT/'campaign.json'))
    print('Registered eight-map nested radius audit')


def load(binding):
    assert bind(binding['path'])==binding
    return np.load(binding['path'],mmap_mode='r',allow_pickle=False)



def canonical_query_ids(binding,expected):
    original=load(binding)
    assert original.ndim==1 and original.dtype.kind in 'iu'
    if original.dtype.kind=='u':assert original.max(initial=0)<=np.iinfo(np.int64).max
    canonical=np.asarray(original,np.int64)
    np.testing.assert_array_equal(canonical.astype(original.dtype),original)
    assert array_sha256(canonical)==expected
    return canonical


def run():
    start=time.monotonic(); reg=read(REG)
    assert reg['producer']==bind(Path(__file__)) and not OUT.exists()
    for b in [reg['qualification'],reg['identity_adapter_qualification'],reg['metadata'],*reg['dependencies']]: assert bind(b['path'])==b
    md=read(reg['metadata']['path'])['datasets']['openalex-denseon']
    qids=canonical_query_ids(md['query_ids'],md['query_identity']); groups=load(md['groups'])
    assert len(qids)==len(groups)==4096 and array_sha256(qids)==md['query_identity']
    source=np.empty((4096,4)); mapped=np.empty((2,4096,4)); records=[]
    reference_ids={}; source_bindings={}; geometry=None; normalization=None
    for c in reg['roster']:
        ai=ARMS.index(c['arm']); ni=COUNTS.index(c['reference_count']); n=c['reference_count']
        assert bind(c['score']['path'])==c['score']; s=read(c['score']['path']); identity=s['identity']
        assert s['status']=='complete' and s['scalar_ranks_and_top15_passed'] and not s['sealed_test_opened']
        assert s['coverage_equals_one'] and not s['all_evaluated_queries_fitted'] and not s['query_interactions']
        assert identity['query_ids_sha256']==md['query_identity'] and identity['query_role']=='dev_queries'
        assert identity['condition']=='reference_fitted_query_independent'
        assert bind(identity['fit']['path'])==identity['fit']; fit=read(identity['fit']['path'])
        assert fit['status']=='complete' and fit['fitted_rows']==fit['reference_count']==n
        assert fit['reference_role']=='proj_8m' and fit['dimension']==2 and fit['query_count']==4096
        assert fit['initial_query_rows_excluded'] and not fit['query_interactions']
        assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
        assert bind(fit['partition']['path'])==fit['partition']; p=read(fit['partition']['path'])
        ids=load(p['ids']); assert ids.shape==(n+4096,)
        np.testing.assert_array_equal(ids[n:],qids); rids=ids[:n]
        assert len(np.unique(rids))==n and not np.isin(qids,rids).any()
        assert array_sha256(np.sort(rids))==identity['reference_ids_set_sha256']
        if ai==0:
            if ni: np.testing.assert_array_equal(rids[:COUNTS[ni-1]],reference_ids[COUNTS[ni-1]])
            reference_ids[n]=rids
        else: np.testing.assert_array_equal(rids,reference_ids[n])
        current_geometry=dict(root_bounds={k:p['geometry']['nodes'][0][k] for k in ['lo','hi']},
            lower=p['lower'],upper=p['upper'])
        lower=load(p['lower']); upper=load(p['upper']); assert lower.shape==upper.shape==(512,2)
        if geometry is None:
            geometry=current_geometry; lo=np.asarray(geometry['root_bounds']['lo']); hi=np.asarray(geometry['root_bounds']['hi'])
            assert np.all(hi>lo); normalization=float(np.sqrt(np.prod(hi-lo)))
        else: assert geometry==current_geometry
        assert bind(identity['truth']['path'])==identity['truth']
        truth_path=Path(identity['truth']['path']); tm,ta=_load_truth_panel(truth_path.parent)
        assert tm['metric']=='cosine' and tm['k']==15 and tm['query_role']=='dev_queries' and not tm['test_roles_opened']
        assert tm['query_ids_sha256']==md['query_identity'] and tm['reference_ids_set_sha256']==identity['reference_ids_set_sha256']
        assert tm['reference_count']==n and np.all(ta['eligible_counts']==n)
        cutoff=np.asarray(ta['cutoff'],np.float64); assert cutoff.shape==(4096,)
        if ai==0: source[:,ni]=cutoff; source_bindings[n]=identity['truth']
        else:
            np.testing.assert_array_equal(cutoff,source[:,ni]); assert source_bindings[n]==identity['truth']
        assert len(s['query_coordinates'])==len(s['reference_coordinates'])==1
        qm=load(s['query_coordinates'][0]); rm=load(s['reference_coordinates'][0])
        assert qm.shape==(4096,2) and rm.shape==(n,2) and np.isfinite(qm).all()
        positions=load(s['arrays']['map_top15_reference_positions']); saved_ids=load(s['arrays']['map_top15_reference_ids'])
        distances=load(s['arrays']['map_top15_distance_squared'])
        assert positions.shape==distances.shape==saved_ids.shape==(4096,15)
        assert (positions>=0).all() and (positions<n).all() and np.isfinite(distances).all() and (distances>=0).all()
        assert (np.diff(distances,axis=1)>=0).all(); np.testing.assert_array_equal(rids[positions],saved_ids)
        replay=np.stack([_map_distance(qm[i],rm[positions[i]]) for i in range(4096)])
        np.testing.assert_array_equal(replay,distances)
        whole=_map_distance(qm[0],rm); witness=float(np.partition(whole,14)[14])
        assert witness==distances[0,-1]; del whole
        radius=np.sqrt(distances[:,-1]); mapped[ai,:,ni]=radius/normalization
        record=dict(arm=c['arm'],reference_count=n,score=c['score'],fit=identity['fit'],partition=fit['partition'],
            truth=identity['truth'],query_coordinates=s['query_coordinates'],reference_coordinates=s['reference_coordinates'],
            ordered_reference_ids_sha256=array_sha256(rids),reference_ids_set_sha256=identity['reference_ids_set_sha256'],
            source_cosine_cutoff_quantiles=np.quantile(cutoff,[0,.01,.1,.5,.9,.99,1]).tolist(),
            map_radius_zero_count=int((radius==0).sum()),map_radius_quantiles=np.quantile(radius,[0,.01,.1,.5,.9,.99,1]).tolist(),
            normalized_map_radius_quantiles=np.quantile(radius/normalization,[0,.01,.1,.5,.9,.99,1]).tolist(),
            full_reference_query0_cutoff_squared=witness,all_61440_saved_map_distances_replayed_bitwise=True,
            query0_full_reference_cutoff_replayed_bitwise=True,global_recall=s['global_recall'],
            budget_labels=np.asarray(load(s['arrays']['budget_labels'])).tolist())
        records.append(record); print('RADIUS VERIFIED',c['arm'],n,round(time.monotonic()-start,2),flush=True)
    increase=np.diff(source,axis=1)
    assert np.all(increase<=1e-6),'Nested exact source cutoffs unexpectedly increase'
    data=ROOT/'data/nested-neighbor-radius-audit-v2'; data.mkdir(parents=True,exist_ok=True)
    artifacts={}
    for key,value in [('source_cosine_cutoff',source),('normalized_map_radius',mapped),('query_ids',qids)]:
        path=data/(key+'.npy'); assert not path.exists(); np.save(path,value); artifacts[key]=bind(path)
    summaries=[]
    for floor in FLOORS:
        result=measurements(COUNTS,source,mapped,floor,ARMS); summary=family_summary(result['values'],groups)
        path=data/('per_query_floor_'+format(floor,'.4f')+'.npy'); np.save(path,result['values'])
        mask_path=data/('mask_floor_'+format(floor,'.4f')+'.npy'); np.save(mask_path,result['mask'])
        summaries.append(dict(cosine_cutoff_floor=floor,primary=floor==.001,eligible_queries=int(result['mask'].sum()),
            source_excluded=result['source_excluded'],map_zero_excluded=result['map_zero_excluded'],joint_excluded=result['joint_excluded'],
            per_query=bind(path),eligibility_mask=bind(mask_path),family_summary=summary))
    immutable(OUT,dict(status='complete',registration=bind(REG),source=bind(Path(__file__)),records=records,
        reference_counts=COUNTS,arms=ARMS,query_count=4096,query_ids_sha256=md['query_identity'],
        columns=columns(COUNTS,ARMS),summaries=summaries,arrays=artifacts,fixed_geometry=geometry,
        map_length_normalization=normalization,nested_reference_id_prefixes_bitwise=True,
        source_cutoffs_identical_between_arms=True,source_cutoff_increase_counts=(increase>0).sum(0).tolist(),
        maximum_source_cutoff_increases=increase.max(0).tolist(),source_cutoff_monotonicity_tolerance=1e-6,
        scope=reg['scope'],uncertainty=reg['uncertainty'],protected_roles_opened=False,
        high_dimensional_vectors_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    primary=next(s for s in summaries if s['primary']); names=columns(COUNTS,ARMS)
    print(json.dumps(dict(eligible=primary['eligible_queries'],alpha={a:primary['family_summary']['mean'][names.index(a+'.alpha_ols')] for a in ['source',*ARMS]})),flush=True)


if __name__=='__main__': {'register':register,'run':run}[sys.argv[1]]()
