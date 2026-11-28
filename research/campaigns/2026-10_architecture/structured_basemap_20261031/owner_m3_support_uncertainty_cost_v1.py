"""Remaining independent M3 CPU native-cost paths, no candidate quality."""
from pathlib import Path
import resource
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def run(spec, out, np, torch):
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .owner_r4_truth_v1 import CanonicalRows, bundle
    from .owner_r4_assets_v1 import save_array
    from .architecture_truth_v1 import build_truth, ordered_distances
    from .m3_uncertainty_v1 import qualify, resample
    from .m3_bounded_geometry_v1 import metrics
    fixture = qualify()
    write(out/'retained/uncertainty-fixture.json', fixture)
    science = read(checked(spec['scientific']))
    original = read(checked(spec['source_result']))['result']['datasets'][spec['dataset']]
    producer = read(checked(original['producer']))['result']
    cache_binding = producer['source_cache_result']; cache = read(checked(cache_binding))['result']
    role = science['source_and_roles'][spec['dataset']]
    source = Source(spec['dataset']); guard, _ = clamp_known_import_effects()
    train = None
    try:
        if bind(source.role_path)['sha256'] != role['role_manifest']['sha256']:
            raise ValueError('Original role manifest changed')
        reader = source.role('calibration', 2048)
        x = np.array(reader[np.arange(2048)], np.float32, copy=True)
        qi = np.asarray(reader.ids, np.int64).copy()
        families = np.load(checked(role['roles']['calibration']['query_families']), allow_pickle=False)
        qf = families[:2048].astype(np.int64)
        if len(np.unique(qf)) != 2048: raise ValueError('Original distinct calibration families required')
        rr = cache['roles']['train_A_1000000']
        ri = np.load(checked(rr['ids']), allow_pickle=False).astype(np.int64)
        rf = np.load(checked(rr['families']), allow_pickle=False).astype(np.int64)
        expected = np.load(checked(role['roles']['train_A_1000000']['ids']), mmap_mode='r', allow_pickle=False)
        if not np.array_equal(ri, expected) or len(ri) != 1000000:
            raise ValueError('Original complete training population required')
        expected._mmap.close()
        train = CanonicalRows(cache['canonical']['train_A_1000000'])
        t = time.monotonic()
        truth = build_truth(x[:32], train, qi[:32], ri, qf[:32], rf,
            provenance=dict(scientific=spec['scientific'], dataset=spec['dataset'],
                reference=cache_binding, scope='First32 calibration/full originaltrain1M support-distance cost only.'),
            query_batch_rows=32, reference_chunk_rows=20000, maximum_tied_entries=32000000)
        support_seconds = time.monotonic()-t
        support = truth['source_distances_squared'][truth['offsets'][:-1]]
        write(out/'retained/train-truth.json', bundle(out/'retained/train-truth.npz', truth))
        support_binding = save_array(out/'retained/support32.npy', support)
        t = time.monotonic(); ds = ordered_distances(x, x)
        source_aux_seconds = time.monotonic()-t
        pos = np.arange(2048, dtype=np.float64)
        y = np.column_stack([np.sin(pos*v) for v in (.013, .017, .019)]).astype(np.float32)
        t = time.monotonic(); dm = ordered_distances(y, y); geometry = metrics(ds, dm, qi)
        geometry_seconds = time.monotonic()-t
        write(out/'retained/aux-geometry.json', bundle(out/'retained/aux-geometry.npz', geometry))
        source_arrays = {k:save_array(out/'retained'/(k+'.npy'), v) for k,v in
            dict(calibration2048=x, ids2048=qi, families2048=qf, source_distances2048=ds).items()}
        # Fixed finite synthetic columns exercise mean/zero/tail/excess/inverse
        # widths without consulting any candidate development quality.
        columns = []
        for name, width in [('recall',6), ('zero_recall',6), ('coverage',1), ('excluded',1),
                            ('conditional_recall',6), ('within_view_loss',6), ('source_excess',6),
                            ('normalized_source_excess',6), ('inverse_budget',5), ('payload',1), ('zero_coverage',1)]:
            columns.extend([name+':'+str(i) for i in range(width)])
        rows = np.arange(4096, dtype=np.float64)
        values = np.column_stack([((rows*(j+1)) % 1024)/1024 for j in range(len(columns))])
        for j, name in enumerate(columns):
            if name.startswith(('zero_', 'coverage')): values[:,j] = (rows % 3 == 0).astype(np.float64)
            if name.startswith('inverse_'): values[::7,j] = np.inf
            if name.startswith('normalized_'): values[::11,j] = np.nan
        values[:,columns.index('payload:0')] = 1000000.
        write(out/'progress.json', dict(stage='uncertainty', support_seconds=support_seconds,
            source_aux_seconds=source_aux_seconds, geometry_seconds=geometry_seconds))
        t = time.monotonic()
        result = resample(values, science['uncertainty']['seeds'][spec['dataset']],
            replicates=1024, batch=128, progress=lambda count:write(out/'progress.json',dict(stage='uncertainty',replicates=count,required_cost_replicates=1024)))
        uncertainty_seconds = time.monotonic()-t
        write(out/'retained/uncertainty.json', bundle(out/'retained/uncertainty.npz', result))
        return dict(dataset=spec['dataset'], fixture=fixture, source_arrays=source_arrays,
            source32_calibration_full_train1M_seconds=support_seconds, support=support_binding,
            source_aux2048_seconds=source_aux_seconds, original_aux_geometry2048_seconds=geometry_seconds,
            original_aux_k=[15,50,100,250,500], geometry=bind(out/'retained/aux-geometry.json'),
            uncertainty=dict(seconds=uncertainty_seconds, query_families=4096, replicates=1024,
                original_final_replicates=65536, means_and_nine_quantiles_per_column=True,
                columns=columns, result=bind(out/'retained/uncertainty.json'),
                scope='Synthetic native-path timing; 1024 is a cost prefix, not a shortened scientific interval.'),
            host_process_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            source_read_seconds=source.read_seconds, source_PCA_seconds=source.pca_seconds,
            production_authorized=False, candidate_quality=False,
            pending=['Full8192 source-defined cohort construction and F0 region occupancy',
                'Actual trained candidate profile/serving geometry costs', 'Complete-card measured fit and consumer forecast'])
    finally:
        if train is not None: train.close()
        source.close()


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec)
        result=run(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),
            scientific_rejection=False,elapsed_seconds=time.monotonic()-start))
        raise


if __name__=='__main__':main(sys.argv[1])
