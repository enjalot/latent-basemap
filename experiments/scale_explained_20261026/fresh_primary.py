"""Freeze primary confirmation before source vectors or numerical truth are read."""
from .common import *
from .jobs import enqueue,spec
import numpy as np
import sys
import time

REG=ROOT/'registrations/fresh-primary-confirmation-v1.json'
OUT=ROOT/'data/fresh-primary-truth/receipt.json'


def register():
    from . import routing_pipeline
    from experiments.benchmark_20261019 import truth_gpu,truth_roles,truth
    audit_path=ROOT/'reports/fresh-query-identity-audit-v1.json';audit=read(audit_path)
    assert audit['status']=='complete' and not audit['embeddings_or_numerical_scores_opened']
    c=next(v for v in read(ROOT/'registrations/density-halving-composition-v1.json')['cases'] if v['key']=='support4m-ref4m')
    native=read(checked(c['native_fit']));p=read(checked(native['partition']))
    weights=PRIOR/'reports/reconstruction-routing/source-weights/support4m/complete.json'
    sources=[REPO/'experiments/openalex_scale48_20261024'/(n+'.py') for n in [
        'reference_queries','reference_geometry','query_lines_core','query_multistart_core','query_racing_core',
        'reference_core','support_reference_transfer','anchors4m','reconstruction_weights','reconstruction_routing_core',
        'shadow_price_windows_core','worst_fold_windows_core']]
    sources += [REPO/'experiments/openalex_windows_20261024'/(n+'.py') for n in [
        'source_micro_core','query_fermi_nd_v3','query_fermi_core_v2','query_geometry_core','scale_geometry','scale_atlas']]
    sources += [Path(routing_pipeline.__file__),Path(truth_gpu.__file__),Path(truth_roles.__file__),Path(truth.__file__)]
    immutable(REG,dict(status='registered',source=bind(__file__),freshness_audit=bind(audit_path),
        query_role='fresh_primary',queries=audit['roles']['primary'],reserve_policy='The reserve4096 remains unopened for a separately frozen research candidate; it is not a retry panel for this confirmation.',
        references=dict(role='proj_8m',selection='first4000000 in the frozen role order',count=4000000,
            partition=native['partition'],ids=p['ids'],native_fit=c['native_fit'],density_fit=c['fit']),
        support=dict(rows=4000000,teacher=p['original_teacher'],partition=p['original_partition']),
        methods=[
            dict(name='coarse_neural',recipe='Original frozen4M neural forward map on queries and the same4M references; descriptive baseline.'),
            dict(name='native_four_start',recipe='Frozen actual4M/direct512/cold1000 map; source15 owner insertion, micro_source10, queryfermi_source10, geometry_source15_r1, lines8_s2, multistart_ff4_s2.'),
            dict(name='native_halving',recipe='Same initial stages, then the already qualified halving8to4 search.'),
            dict(name='density_halving',recipe='Frozen linear_radius reference map, identical placement pipeline with newly computed coordinate-dependent preparation.'),
            dict(name='native_crossfit195',recipe='Native_halving coordinates, frozen distance-kernel and optional95/98 routing pipeline. A single request price is calibrated on all development source-only gains/costs at ratio1.95, then frozen for independent fresh requests.'),
            dict(name='native_worst195',recipe='Same parents; maximum minimal source-only price across the four fixed development family folds, frozen before fresh routing. Report any infeasible95% floor.'),
            dict(name='density_crossfit195',recipe='Density_halving plus rebuilt fine cells and postings; same source-only development price rule, no fresh calibration.'),
            dict(name='density_worst195',recipe='Density version of the fixed development worst-fold price.'),
            *[dict(name=f'conditional_init_s{seed}_halving',recipe='Registered1% initialization perturbation, same teacher/partition/graph; independent query insertion and halving. Conditional map sensitivity, not independent upstream neural replication.',
                fit_path=str(ROOT/'fits'/f'actual4m4m-initnoise001-s{seed}'/'fit.json')) for seed in [43,44]]],
        original_numerical_sources=[bind(v) for v in sources],source_weight_recipe=bind(weights),
        source_anchor_policy='Training-source15 determines original owner by the existing stable vote. Placement uses source15 restricted to that owner, sorted with the inherited stable-ID tie rule. Neither uses global reference evaluation truth.',
        primary_contrast='native_halving minus native_four_start at B15',
        primary_gate=dict(minimum_mean_gain=.001,minimum_paired95_lower=0.,other_five_lower_at_least=-.002),
        composition_gate='Density_halving and each density router versus its native counterpart: all six paired95% lower bounds>=-0.002, zero owner violations. Report density owner-bootstrap uncertainty separately.',
        routing_guards='Per-query payload<=bulk12; max8 requests; mean request ratio<=2. Calibration cost and deployment budget drift remain visible. Gates apply to the fresh observations.',
        metrics=['B15','B250','B2000','full-reference fractions0.01%,0.1%,1%',
            'coverage ceiling','source top15 distance excess','unconditional median/p95 budgets to25%,50%,75%,90% recall','zero-recall fraction'],
        inference='Ten thousand paired family-bootstrap resamples, seed20261026. One prespecified primary contrast; all secondary comparisons reported as pointwise descriptive intervals without multiplicity claims. Each fresh query has a distinct audited identity component. Conditional on fitted maps and reference population.',
        hard_tail='Descriptive hardest5% by native_four_start B15, ties by stable ID, defined only after all predictions are frozen. No fresh tail-based tuning.',
        truth=dict(metric='cosine',k=15,backend='existing exhaustive FP32 CUDA GEMM; TF32 disabled; every cutoff tie retained fractionally',
            query_batch=128,reference_chunk_rows=262144,max_resident_reference_bytes=8*1024**3,
            audit_query_count=16,global_audit_query_count=6),
        timing='Save source lookup, preprocessing, placement, routing, retrieval ranking and transferred-reference counts separately. Separate one-time fit/index costs, cold initialization, and warmed repeated requests.',
        exposure='Only primary vectors may be opened after this registration. Freeze every placement and routing output before scored comparisons are reviewed. No parameter choice may depend on fresh outcomes.',
        freshness_scope=audit['freshness_scope'],registered_utc=now()))
    enqueue(spec('fresh-primary-truth-v1',MODULE+'.fresh_primary',['truth'],threads=4,memory=20,
        seconds=1800,gpu=True,disk=.1,outputs=[OUT]),dependencies=[{**bind(REG),'status':'registered'}])


def truth():
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.benchmark_20261019.truth_roles import _physical_reference_order,_stage_reference_vectors
    from experiments.benchmark_20261019.truth_gpu import build_truth_gpu
    from experiments.benchmark_20261019.truth import save_truth,array_sha256
    from basemap.run_controller import require_active_lease
    start=time.monotonic();reg=read(REG);assert reg['source']==bind(__file__)
    for b in reg['original_numerical_sources']:checked(b)
    checked(reg['freshness_audit']);require_active_lease()
    b=reg['queries']['arrays'];qrows=np.load(checked(b['store_rows']));qi=np.load(checked(b['stable_ids']))
    assert len(qrows)==len(qi)==4096 and len(np.unique(qi))==4096
    source=Source('openalex-denseon');rows,ids,rowpath,idpath=source.arrays('proj_8m')
    n=reg['references']['count'];rows,ids=np.asarray(rows[:n]),np.asarray(ids[:n])
    partition=read(checked(reg['references']['partition']))
    np.testing.assert_array_equal(ids,np.load(checked(partition['ids']),mmap_mode='r')[:n])
    assert not np.intersect1d(qi,ids).size
    exposure=ROOT/'data/fresh-primary-truth/exposure.json'
    immutable(exposure,dict(status='registered',registration=bind(REG),role='fresh_primary',
        query_rows=b['store_rows'],query_ids=b['stable_ids'],reserve_opened=False,first_vector_access_utc=now()))
    query=source.store.read_rows(qrows,dtype=np.float32)
    ordered_rows,ordered_ids=_physical_reference_order(rows,ids)
    refs,staging=_stage_reference_vectors(source.store,ordered_rows,max_bytes=7*1024**3)
    assert refs is not None and staging['enabled']
    t=reg['truth'];value=build_truth_gpu(query,refs,qi,ordered_ids,t['metric'],k=t['k'],
        query_batch=t['query_batch'],reference_chunk_rows=t['reference_chunk_rows'],
        max_resident_reference_bytes=t['max_resident_reference_bytes'],audit_query_count=t['audit_query_count'],
        global_audit_query_count=t['global_audit_query_count'])
    assert value['cuda_receipt']['global_scalar_witnesses']['passed']
    value.update(dataset_id='openalex-denseon',query_role='fresh_primary',reference_role='projection-4000000',
        reference_count=n,confirmation_registration=bind(REG),freshness_audit=reg['freshness_audit'],
        query_role_rows=b['store_rows'],query_role_ids=b['stable_ids'],reference_source_role_rows=bind(rowpath),
        reference_source_role_ids=bind(idpath),reference_selection='first4000000; physically reordered only for exhaustive truth execution',
        reference_source_rows_order_sha256=array_sha256(ordered_rows),source_store=source.binding,
        reference_staging=staging,reserve_opened=False,role_source_row_order='increasing physical source rows')
    saved=save_truth(value,OUT.parent/'projection-4000000');source.close()
    immutable(OUT,dict(status='complete',registration=bind(REG),truth=bind(OUT.parent/'projection-4000000/truth.json'),
        query_count=len(qi),reference_count=n,full_reference_scalar_witnesses_passed=True,
        source_staging=staging,reserve_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Fresh primary source truth complete; no map comparisons reviewed',flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
