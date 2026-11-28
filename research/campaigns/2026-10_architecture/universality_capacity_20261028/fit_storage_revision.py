"""Prospective storage reservations for unstarted, unchanged native16D fits."""
from .common import *
from .jobs import enqueue
from .scheduler import admission_lock, alive
import copy
import resource

REG = ROOT/'registrations/operations-d16-storage-bound-v17.json'


def register():
    started = resource.getrusage(resource.RUSAGE_SELF)
    assert not REG.exists(), 'This one-time operational revision already exists.'
    basis = []
    for ds in ['monet', 'openalex']:
        path = ROOT/'archives'/f'{ds}-A4000000-w1024-d2-s42.json'
        record = read(path)
        assert record['lossless_verified'] and record['status'] == 'complete'
        fit = read(checked(record['fit']))
        assert fit['actual_n'] <= 4000100
        basis.append(dict(receipt=bind(path), full_resume_bytes=record['decompressed_bytes'], actual_n=fit['actual_n']))
    # The serializer stores model + two Adam moments; all other large tensors
    # are graph permutations, rank orders and exposure counts, unchanged in
    # shape by the output dimension. It does not persist an N x d layout.
    max_resume = max(b['full_resume_bytes'] for b in basis)
    head_extra = 14350 * 4 * 3
    two_rolling = 2 * (max_resume + head_extra + 8*1024**2)
    exports = 3 * (3559696 * 4 + 1024**2)
    exposure = 4 * 4000100 * 8 + 1024**2
    metadata_margin = 128 * 1024**2
    derived_bound = two_rolling + exports + exposure + metadata_margin
    assert derived_bound < 2.6*GIB

    mapping = {}
    for ds in ['monet', 'openalex']:
        cell = f'{ds}-A4000000-w1024-d16-s42'
        mapping['11-fit-'+cell] = '11b-fit-'+cell+'-storage-v2'
        mapping['20-archive-'+cell] = '20b-archive-'+cell+'-storage-v2'
        mapping['21c-graph-archive-'+ds] = '21d-graph-archive-'+ds+'-storage-v2'
    pending = []
    with admission_lock(ROOT):
        for old, new in mapping.items():
            queue_path = ROOT/'queue'/(old+'.json')
            queue = read(queue_path); spec = read(checked(queue['spec']))
            folder = ROOT/'jobs'/old
            assert not (folder/'receipt.json').exists(), old
            if (folder/'state.json').exists():
                state = read(folder/'state.json')
                assert state['status'] == 'deferred' and not alive(state.get('child', {})), old
            assert not (ROOT/'specs'/(new+'.job.json')).exists(), new
            assert not any(Path(p).exists() for p in spec['expected_outputs']), old
            pending.append((old, new, queue_path, queue, spec))
        # No scientific numerical outcomes or active fit are changed. Record
        # both the original bound and its measured/structural replacement.
        immutable(REG, dict(status='registered', created_utc=now(), campaign=bind(ROOT/'campaign.json'),
            experiment_id='UC-operations-d16-storage-bound-v17', source=bind(__file__),
            purpose='Correct an overbroad storage reservation before native16D execution, using completed same-support/body 2D checkpoint sizes and the frozen serializer. Preserve the 20GiB campaign cap and every per-volume free floor.',
            scientific_recipe_changed=False, thresholds_changed=False, numerical_results_changed=False,
            original_per_fit_disk_gib=3.6, revised_per_fit_disk_gib=2.6,
            revised_per_volume_gib={'/data':2.5, '/data2':.1},
            evidence=basis, derivation=dict(max_closed_full_resume_bytes=max_resume,
                extra_model_and_adam_bytes_per_resume=head_extra,
                two_rolling_resume_bytes_with_8MiB_margin_each=two_rolling,
                three_model_exports_with_1MiB_margin_each=exports,
                four_int64_exposure_arrays_plus_npz_margin_bytes=exposure,
                further_metadata_curves_and_log_margin_bytes=metadata_margin,
                derived_peak_bytes=derived_bound, reservation_bytes=int(2.6*GIB)),
            serializer_sources=[bind(REPO/'basemap/pumap/parametric_umap/core.py'),
                bind(RUNTIME/'observed_training.py'), bind(RUNTIME/'dimension_fits.py')],
            structural_basis='At most one old complete resume file and one new temporary/complete resume file coexist; the observer retires older states before the atomic writer. The checkpoint contains no N-by-output-dimension coordinate tensor. Graph permutations, rank arrays and exposure counts have the same shape as the completed 4M/1024/2D fits. Output-head tensors add 14,350 parameters and two Adam moments. Three inference exports and four uncompressed int64 exposure arrays are charged, with explicit extra metadata margins.',
            superseded_zero_execution_ids=mapping,
            old_specs=[dict(queue=bind(qp), spec=q['spec']) for _,_,qp,q,_ in pending],
            downstream='Only unstarted checkpoint/graph archival jobs are cloned to consume the new execution receipts. Their numerical inputs, archival procedure, reservation and expected outputs are unchanged.',
            stopping='Ordinary scheduler caps, deadlines, source hashes and scientific stopping rules remain active. A bound failure is an operational limitation, not a dimension-family rejection. No live controller is restarted.'))
        replacement_paths = {str(ROOT/'jobs'/old/'receipt.json'): str(ROOT/'jobs'/new/'receipt.json')
                             for old,new in mapping.items()}
        for old,new,_,queue,spec in pending:
            replacement = copy.deepcopy(spec)
            replacement['id'] = new
            replacement['registration'] = bind(REG)
            replacement['source_bindings'].append(bind(__file__))
            if old.startswith('11-fit-'):
                replacement['disk_gib'] = 2.6
                replacement['disk_by_volume_gib'] = {'/data':2.5, '/data2':.1}
            dependencies = copy.deepcopy(queue['dependencies'])
            for dep in dependencies:
                dep['path'] = replacement_paths.get(dep['path'], dep['path'])
            # A queued old scheduler must observe a terminal state after it
            # acquires the same admission lock, even if it started just before
            # this revision. Original specs remain immutable and readable.
            folder = ROOT/'jobs'/old
            immutable(folder/'spec.json', spec)
            old_state = read(folder/'state.json') if (folder/'state.json').exists() else dict(id=old,spec=spec)
            write(folder/'state.json', dict(old_state,status='superseded',updated_utc=now(),replacement=new))
            immutable(folder/'receipt.json', dict(id=old,status='superseded',registration=bind(REG),replacement=new,
                cpu_seconds=0.,gpu_stage_seconds=0.,elapsed_seconds=0.,wall_seconds=0.,
                reason='Never numerically admitted. Prospective storage-bound execution revision; earlier scheduler admission CPU remains charged separately.',completed_utc=now()))
            enqueue(replacement,dependencies)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    write(ROOT/'accounting/d16-storage-revision-v17.json',dict(id='d16-storage-revision-v17',category='preparation',card='shared',
        cpu_seconds=usage.ru_utime+usage.ru_stime-started.ru_utime-started.ru_stime+.05,
        gpu_stage_seconds=0.,basis='Measured registration-process CPU plus0.05CPU-second interpreter/write allowance.',updated_utc=now()))
    print(json.dumps(dict(status='registered',registration=bind(REG),derived_peak_gib=derived_bound/GIB,replacement_ids=mapping)))


if __name__ == '__main__': register()
