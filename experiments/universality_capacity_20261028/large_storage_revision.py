"""Prospective serializer-derived storage bounds for unchanged large probes."""
from .common import *
from .jobs import enqueue
from .scheduler import admission_lock, alive
from . import main_fits
import copy
import resource

REG = ROOT/'registrations/operations-large-storage-bound-v19.json'


def register():
    started = resource.getrusage(resource.RUSAGE_SELF)
    assert not REG.exists(), 'This one-time operational revision already exists.'
    basis_path = ROOT/'archives/monet-A1000000-w2048-d2-s42.json'
    basis = read(basis_path)
    assert basis['lossless_verified'] and basis['status'] == 'complete'
    fit = read(checked(basis['fit']))
    basis_graph = main_fits.graph_dir('monet', 1000000)
    basis_edges = read(basis_graph/'fuzzy.json')['edge_count']
    graphs = []
    for ds in ['monet', 'openalex']:
        folder = main_fits.graph_dir(ds, 1000000)
        graph = read(folder/'graph.json'); fuzzy = read(folder/'fuzzy.json')
        assert graph['status'] == fuzzy['status'] == 'complete'
        assert graph['actual_n'] <= fit['actual_n'] == 1000000
        assert fuzzy['rows'] == graph['actual_n'] and fuzzy['edge_count'] <= basis_edges
        graphs.append(dict(dataset=ds, graph=bind(folder/'graph.json'),
                           fuzzy=bind(folder/'fuzzy.json'), rows=graph['actual_n'],
                           edge_count=fuzzy['edge_count']))
    # Frozen serializer: model plus two Adam moments; graph permutation, rank
    # arrays and exposure shapes are bounded by the completed 1M MONET fit.
    # At 1M, dose=161551 and Wshort=323102 give TWO distinct inference exports.
    parameters = main_fits.PARAMETERS[4096]
    extra = (parameters-main_fits.PARAMETERS[2048])*4*3
    resume = basis['decompressed_bytes']+extra
    rolling = 2*(resume+8*1024**2)
    exports = 2*(parameters*4+1024**2)
    exposure = 4*fit['actual_n']*8+1024**2
    metadata = 128*1024**2
    derived = rolling+exports+exposure+metadata
    assert derived < 2.5*GIB
    mapping = {}
    for ds in ['monet','openalex']:
        cell = main_fits.cell_id(ds,1000000,4096)
        mapping['10-fit-'+cell] = '10b-fit-'+cell+'-storage-v2'
        mapping['20-archive-'+cell] = '20c-archive-'+cell+'-storage-v2'
        mapping['22b-cold-archive-graph1m-'+ds] = '22c-cold-archive-graph1m-'+ds+'-storage-v2'
    pending = []
    with admission_lock(ROOT):
        for old,new in mapping.items():
            qp=ROOT/'queue'/(old+'.json'); q=read(qp); s=read(checked(q['spec']))
            folder=ROOT/'jobs'/old
            assert not (folder/'receipt.json').exists(), old
            if (folder/'state.json').exists():
                state=read(folder/'state.json')
                assert state['status']=='deferred' and not alive(state.get('child',{})), old
            assert not (ROOT/'specs'/(new+'.job.json')).exists(), new
            assert not any(Path(p).exists() for p in s['expected_outputs']), old
            pending.append((old,new,qp,q,s))
        immutable(REG,dict(status='registered',created_utc=now(),campaign=bind(ROOT/'campaign.json'),
            experiment_id='UC-operations-large-storage-bound-v19',source=bind(__file__),
            purpose='Correct an overbroad prospective storage reservation using a completed checkpoint and the frozen serializer, before either large Wshort probe starts. Preserve the campaign allocation ceiling and per-volume floors.',
            scientific_recipe_changed=False,thresholds_changed=False,numerical_results_changed=False,
            original_per_fit_disk_gib=3.5,revised_per_fit_disk_gib=2.5,
            revised_per_volume_gib={'/data':2.4,'/data2':.1},
            measured_basis=bind(basis_path),candidate_graph_bounds=graphs,
            derivation=dict(basis_full_resume_bytes=basis['decompressed_bytes'],
                added_model_and_two_adam_moments_bytes=extra,predicted_resume_bytes=resume,
                two_rolling_resumes_with_8MiB_each_bytes=rolling,
                two_model_exports_with_1MiB_each_bytes=exports,
                four_int64_exposure_arrays_with_1MiB_bytes=exposure,
                metadata_curves_logs_margin_bytes=metadata,derived_peak_bytes=derived,
                reservation_bytes=int(2.5*GIB)),
            structural_basis='Both candidate graphs have at most the completed MONET1M row and fuzzy-edge counts. Frozen checkpoints store model and two Adam moments, graph permutation, two rank arrays and exposure counts; no N-by-output layout. The observer prunes older states before atomic checkpoint writing, bounding coexistence by two resumes. The 1M dose and Wshort checkpoints produce two inference exports. Explicit container/metadata margins are additional.',
            serializer_sources=[bind(REPO/'basemap/pumap/parametric_umap/core.py'),
                bind(RUNTIME/'observed_training.py'),bind(main_fits.__file__)],
            superseded_zero_execution_ids=mapping,
            old_specs=[dict(queue=bind(qp),spec=q['spec']) for _,_,qp,q,_ in pending],
            downstream='Only never-started archive consumers are cloned to follow the replacement execution receipt. Commands, scientific inputs/outputs, time bounds, RAM, threads and gates remain unchanged.',
            stopping='All ordinary admission limits remain active. A storage-bound failure is an operational limitation, not rejection of network capacity. No live controller or fit is restarted.'))
        replacements={str(ROOT/'jobs'/old/'receipt.json'):str(ROOT/'jobs'/new/'receipt.json') for old,new in mapping.items()}
        for old,new,_,q,s in pending:
            replacement=copy.deepcopy(s); replacement['id']=new; replacement['registration']=bind(REG)
            replacement['source_bindings'].append(bind(__file__))
            if old.startswith('10-fit-'):
                replacement['disk_gib']=2.5; replacement['disk_by_volume_gib']={'/data':2.4,'/data2':.1}
            dependencies=copy.deepcopy(q['dependencies'])
            for dep in dependencies: dep['path']=replacements.get(dep['path'],dep['path'])
            folder=ROOT/'jobs'/old; immutable(folder/'spec.json',s)
            state=read(folder/'state.json') if (folder/'state.json').exists() else dict(id=old,spec=s)
            write(folder/'state.json',dict(state,status='superseded',updated_utc=now(),replacement=new))
            immutable(folder/'receipt.json',dict(id=old,status='superseded',registration=bind(REG),replacement=new,
                cpu_seconds=0.,gpu_stage_seconds=0.,elapsed_seconds=0.,wall_seconds=0.,
                reason='Never numerically admitted. Prospective storage-bound revision; earlier admission CPU is charged separately.',completed_utc=now()))
            enqueue(replacement,dependencies)
    usage=resource.getrusage(resource.RUSAGE_SELF)
    write(ROOT/'accounting/large-storage-revision-v19.json',dict(id='large-storage-revision-v19',category='preparation',card='shared',
        cpu_seconds=usage.ru_utime+usage.ru_stime-started.ru_utime-started.ru_stime+.05,
        gpu_stage_seconds=0.,basis='Measured registration CPU plus0.05CPU-second interpreter/write allowance.',updated_utc=now()))
    print(json.dumps(dict(status='registered',registration=bind(REG),derived_peak_gib=derived/GIB,replacement_ids=mapping)))


if __name__=='__main__': register()
