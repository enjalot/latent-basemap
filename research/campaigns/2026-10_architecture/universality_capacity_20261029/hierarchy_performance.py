"""Complete frozen-atlas insertion costs on prospectively frozen calibration rows."""
import time
ENTRY_TIME = time.monotonic()
from .common import *
from . import hierarchy_atlas as atlas, hierarchy_math as geometry
from .jobs import spec, enqueue
from experiments.universality_capacity_20261028 import sources
import numpy as np
import resource
import sys

REG = ROOT/'registrations/hierarchy-insertion-performance-v1.json'
SIZES = (1, 32, 256, 1024)


def register():
    parent = atlas.registry()
    inputs = [__file__, atlas.__file__, geometry.__file__, sources.__file__,
              RUNTIME/'common.py', REPO/'experiments/benchmark_20261019/truth_gpu.py']
    datasets = {}
    for ds in ('openalex', 'monet'):
        q, positions, ev = atlas.query_pack(ds, parent)
        pos = positions[4096:]
        assert len(pos) == 1024
        datasets[ds] = dict(evaluation=parent['datasets'][ds]['evaluation'],
            calibration_positions=pos.tolist(),
            ids_sha256=atlas.sha_bytes(q['ids'][pos]),
            source_rows_sha256=atlas.sha_bytes(q['source_rows'][pos]),
            preparation=bind(atlas.directory(ds)/'prepare.json'),
            fits={m: bind(atlas.directory(ds)/(m+'-fit.json')) for m in ('global', 'local')})
    immutable(REG, dict(status='registered', experiment_id='UC-B2-H3-insertion-performance-v1',
        created_utc=now(), campaign=bind(ROOT/'operational-contract-v2.json'), parent=bind(atlas.REG),
        sources=[bind(p) for p in inputs], datasets=datasets,
        question='What does the complete frozen65536-support overview-plus-local insertion pipeline cost, and are new coordinates independent of arrival order and batch membership?',
        hypothesis='Small chart payload does not guarantee low insertion latency: source/PCA preparation, support loading, exhaustive anchor search and CPU/GPU transfer may dominate. These costs can vary by space and arrival batch size.',
        intervention='Measurement only. Original H1 support, router, chart coordinates, exact source15 anchors, fixed256 CUDA arithmetic and FP64 interpolation remain unchanged. No numerical optimization or new fit.',
        roster='Same1024 H1 calibration queries, fixed by exact IDs and source rows before performance outcomes. No dev quality, confirmation, sealed reserve, or seed/draw replication.',
        requests=dict(batch_sizes=list(SIZES), warm_repetitions=3,
                      order='One cold single-point request, then ascending batch sizes with three repeats each. Separately verify reverse order, singleton, and unrelated batch membership.'),
        clock_scope='First call in a fresh worker includes application initialization, source identity checks, support reconstruction, router/chart loading and CUDA startup. OS page cache is uncontrolled; this is not a cold-disk claim. Warm request timings separately include canonical row fetch/PCA/normalization, routing, both anchor searches, host/device transfers and coordinate interpolation. Excludes original encoder computation, map-neighbor ranking, network transport and rendering.',
        invariants='Canonical calibration bytes match inherited vectors. Every produced overview/local coordinate and owner must equal H1 projection. Reverse, singleton, unrelated arrivals, reload, and every old support coordinate remain byte-identical.',
        uncertainty='Three warm timing observations describe this shared-host run; retain raw observations, median and range. No p95 latency or isolated-hardware throughput claim. Scheduler occupancy and host load are recorded separately.',
        forecast=dict(gpu_stage_hours_bound=2*1200/3600,
                      cpu_core_hours_including_controller_bound=2*1220*5/3600,
                      summed_stage_disk_gib=.004, host_memory_gib_per_stage=8),
        stopping='Each dataset1200wall seconds. Original numerical or identity failure leaves its comparison unresolved. No automatic tuning, larger support, repeated unchanged timing sweep, or extrapolated interactive pass gate. Hard-anchor arrival optimization is a distinct pending scientific intervention.'))
    for ds in datasets:
        folder = atlas.directory(ds)
        job = spec('18-atlas-insertion-cost-'+ds, MODULE+'.hierarchy_performance', ['run', ds],
                   threads=4, memory=8, seconds=1200, gpu=True, disk=.002,
                   outputs=[folder/'insertion-performance-v1.json'], card='U8',
                   experiment='UC-B2-H3-insertion-performance-v1', registration=REG, sources=inputs)
        job['priority'] = 6
        job['env'] = {'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'NVIDIA_TF32_OVERRIDE': '0'}
        enqueue(job, [dict(path=str(folder/'projection.json'), status='complete')])
    print(json.dumps(dict(registration=str(REG), jobs=2, forecast=read(REG)['forecast']), indent=2))


def place(x, ids, support, support_ids, router, layouts):
    start = time.monotonic()
    owners = geometry.route(x, router)
    routed = time.monotonic()
    gn, gd = geometry.nearest(np.ascontiguousarray(x), support,
                             np.ascontiguousarray(ids), support_ids)
    global_lookup = time.monotonic()
    root = geometry.interpolation(layouts['global'], gn, gd)
    global_project = time.monotonic()
    ln, ld = atlas.local_search(support, x, support_ids, ids,
                               router['training_owner'], owners)
    local_lookup = time.monotonic()
    local = geometry.interpolation(layouts['local'], ln, ld)
    ended = time.monotonic()
    return dict(owner=owners, root=root, local=local), dict(
        routing_seconds=routed-start,
        root_anchor_search_and_transfer_seconds=global_lookup-routed,
        root_coordinate_seconds=global_project-global_lookup,
        local_anchor_search_and_transfer_seconds=local_lookup-global_project,
        local_coordinate_seconds=ended-local_lookup,
        embedding_to_both_coordinates_seconds=ended-start)


def equal(a, b):
    for key in ('owner', 'root', 'local'):
        assert np.array_equal(a[key], b[key]), key


def run(ds):
    from basemap.run_controller import require_active_lease
    require_active_lease()
    r = read(REG)
    for binding in r['sources']:
        checked(binding)
    checked(r['parent'])
    data = r['datasets'][ds]
    folder = atlas.directory(ds)
    parent = atlas.registry()
    q, positions, ev = atlas.query_pack(ds, parent)
    pos = np.asarray(data['calibration_positions'])
    ids, rows = q['ids'][pos], q['source_rows'][pos]
    assert atlas.sha_bytes(ids) == data['ids_sha256']
    assert atlas.sha_bytes(rows) == data['source_rows_sha256']
    startup_before_support = time.monotonic()-ENTRY_TIME
    tick = time.monotonic()
    source, role, support = atlas.support(ds)
    support_loading_seconds = time.monotonic()-tick
    preparation = read(checked(data['preparation']))
    assert atlas.sha_bytes(support) == preparation['support_sha256']
    tick = time.monotonic()
    router = dict(np.load(checked(preparation['router'])))
    fit_records = {m: read(checked(p)) for m, p in data['fits'].items()}
    layouts = {m: np.load(checked(p['coordinates'])) for m, p in fit_records.items()}
    chart_loading_seconds = time.monotonic()-tick
    before_hash = {m: atlas.sha_bytes(x) for m, x in layouts.items()}
    support_hash = atlas.sha_bytes(support)
    load_before = dict(read_seconds=source.read_seconds, pca_seconds=source.pca_seconds)
    host_before = dict(loadavg=Path('/proc/loadavg').read_text().strip(),
                       affinity=sorted(os.sched_getaffinity(0)))

    def request(which):
        which = np.asarray(which, np.int64)
        begin = time.monotonic()
        incoming = sources.Role(source, 'registered_H3_calibration', rows[which], ids[which])
        x = incoming.materialize()
        prepared = time.monotonic()
        assert np.array_equal(x, q['vectors'][pos[which]]), 'Canonical input arithmetic changed'
        result, stages = place(x, ids[which], support, role.ids, router, layouts)
        stages.update(source_fetch_pca_normalization_seconds=prepared-begin,
                      complete_request_seconds=time.monotonic()-begin, rows=len(which))
        return result, stages

    cold, cold_timing = request([0])
    first_point_ready = time.monotonic()-ENTRY_TIME
    warm = []
    canonical = None
    for count in SIZES:
        observations = []
        for repeat in range(3):
            value, timing = request(np.arange(count))
            if repeat:
                equal(value, previous)
            previous = value
            observations.append(timing)
        if count == 1:
            equal(value, cold)
        if count == 1024:
            canonical = value
        keys = [k for k in observations[0] if k.endswith('_seconds')]
        summary = {k: dict(median=float(np.median([a[k] for a in observations])),
                           minimum=min(a[k] for a in observations),
                           maximum=max(a[k] for a in observations)) for k in keys}
        warm.append(dict(rows=count, raw=observations, summary=summary,
                         median_rows_per_second=count/summary['complete_request_seconds']['median']))
    value, _ = request(np.arange(31, -1, -1))
    equal({k: v[::-1] for k, v in value.items()}, {k: v[:32] for k, v in canonical.items()})
    value, _ = request(np.r_[np.arange(32, 64), np.arange(32)])
    equal({k: v[32:] for k, v in value.items()}, {k: v[:32] for k, v in canonical.items()})
    value, _ = request([0])
    equal(value, {k: v[:1] for k, v in canonical.items()})
    # Reload serving arrays, without refitting or reading evaluation geometry.
    reloaded_router = dict(np.load(checked(preparation['router'])))
    reloaded_layouts = {m: np.load(checked(p['coordinates'])) for m, p in fit_records.items()}
    value, _ = place(q['vectors'][pos[:32]], ids[:32], support, role.ids,
                     reloaded_router, reloaded_layouts)
    equal(value, {k: v[:32] for k, v in canonical.items()})
    projection = read(folder/'projection.json')
    prior = np.load(checked(projection['arrays']))
    assert np.array_equal(prior['query_ids'][4096:], ids)
    equal(canonical, dict(owner=prior['query_owner'][4096:],
                          root=prior['queries_global'][4096:], local=prior['queries_local'][4096:]))
    assert support_hash == atlas.sha_bytes(support)
    assert all(before_hash[m] == atlas.sha_bytes(x) for m, x in layouts.items())
    assert all(before_hash[m] == sha_array_file(fit_records[m]['coordinates']) for m in layouts)
    np.savez_compressed(folder/'insertion-performance-v1.npz', query_ids=ids, **canonical)
    import torch
    result = dict(status='complete', registration=bind(REG), dataset=ds,
        completed_utc=now(), projection=bind(folder/'projection.json'),
        artifacts=bind(folder/'insertion-performance-v1.npz'), query_count=1024,
        cold=dict(module_entry_to_ready_first_point_seconds=first_point_ready,
                  startup_before_support_seconds=startup_before_support,
                  support_source_open_read_pca_seconds=support_loading_seconds,
                  router_chart_loading_seconds=chart_loading_seconds, request=cold_timing,
                  scope='Fresh application worker; shared filesystem page cache uncontrolled. Startup includes identity validation. Original embedding encoder excluded.'),
        warm=warm, source_loading_totals=dict(support_phase=load_before,
            all_read_seconds=source.read_seconds, all_pca_seconds=source.pca_seconds,
            verified_pca_rows=source.verified_rows),
        state=dict(support_fp32_bytes=support.nbytes, training_id_bytes=np.asarray(role.ids).nbytes,
            router_array_bytes=sum(v.nbytes for v in router.values()),
            chart_coordinate_bytes=sum(v.nbytes for v in layouts.values()),
            router_file_bytes=Path(preparation['router']['path']).stat().st_size,
            chart_file_bytes=sum(Path(v['coordinates']['path']).stat().st_size for v in fit_records.values()),
            peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            dependencies='Inherited canonical source store and frozen MONET PCA/digest state remain required to rebuild support. Resident support is counted even though no new support vector file is stored. Peak host RSS includes transient verification and source mmap pages; peak CUDA allocation includes fixed padded search temporaries.'),
        invariants=dict(repeat_exact=True, reverse_exact=True, singleton_exact=True,
            unrelated_arrival_membership_exact=True, router_chart_reload_exact=True,
            original_H1_calibration_coordinates_exact=True, old_support_coordinates_byte_unchanged=True,
            canonical_query_vectors_exact=True),
        host=dict(before=host_before, after_loadavg=Path('/proc/loadavg').read_text().strip()),
        validity='All fixed-role, numerical and persistent-coordinate invariants passed.',
        mechanism='Stage decomposition of the existing exhaustive support-interpolation implementation; no algorithmic optimization or causal hardware attribution.',
        utility='Full overview-plus-local placement from existing canonical embeddings, with source preprocessing included. These measurements do not include encoder, map-neighbor retrieval, network or rendering.',
        promotion='Not assessed', uncertainty=r['uncertainty'], elapsed_seconds=time.monotonic()-ENTRY_TIME)
    immutable(folder/'insertion-performance-v1.json', result)
    source.close()


def sha_array_file(binding):
    return atlas.sha_bytes(np.load(checked(binding)))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
