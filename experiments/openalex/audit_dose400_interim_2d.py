"""Descriptive completed2D400K audit while the registered3D run continues."""
import os
from pathlib import Path
import sys
import time
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
sys.path.insert(0, str(C/'dose-extension-400k-code-v1'))
from dose_extension_common import *

OUT = STUDY/'interim-2d-v1'


def run():
    started=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    execution=read(OUT/'execution.json')
    checked(Path(__file__),execution['worker_sha256'])
    qualify(False)
    check=lambda:resource_check(execution['deadline_timestamp'],rss_gib=4)
    for process in execution['completed_GPU_stages']:
        assert not Path(f"/proc/{process['pid']}").exists()
    for path,digest in execution['input_sha256'].items():
        check();checked(path,digest)
    if (OUT/'complete.json').exists():raise FileExistsError('Preserve interim audit')
    current=STUDY/'maps/2d-400k';snapshot=branch(2)/'u0400000'
    receipt=read(current/'complete.json')
    assert receipt['updates']==400000 and receipt['dimension']==2 and not receipt['final_test_queries_used']
    checked(snapshot/'complete.json',receipt['fit_receipt_sha256'])
    checked(STUDY/'contract.json',receipt['study_contract_sha256'])
    checked(STUDY/'window.json',receipt['window_sha256'])
    checked(CODE/'project_dose_extension.py',receipt['worker_sha256'])
    checked(current/'coordinates.f32.npy',receipt['coordinates_sha256'])
    _,rows=row_roles();metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],rows[2000000:])
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths={'original250k':truth_arrays(ROOT/'validation/source-truth'),
            'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    points=np.load(current/'coordinates.f32.npy')
    np.testing.assert_array_equal(np.concatenate([points[:250000],points[2000000:]]),np.load(snapshot/'evaluation.f32.npy'))
    folder=OUT/'scores';folder.mkdir(exist_ok=False)
    values,records=score(points,folder,{'coordinate_sha256':receipt['coordinates_sha256'],
        'fit_receipt_sha256':sha256(snapshot/'complete.json'),'scope':'descriptive_interim_2D400K'},metadata,truths,check)
    replay,replayed,witnesses=verify_metrics(folder,points,metadata,truths,check)
    np.testing.assert_array_equal(values,replay)
    old,old_records,old_witnesses=verify_metrics(C/'native-local-cap-v1/control-2d',
        np.load(C/'density-300k-v1/maps/2m-constant-2d-300000/coordinates.f32.npy'),metadata,truths,check)
    source=np.load(ROOT/'candidate-pool/embeddings.f16.npy',mmap_mode='r')
    torch.set_num_threads(4)
    state=audit_state(snapshot,points,rows,source)
    assert not torch.cuda.is_initialized()
    write_json(OUT/'complete.json',{'status':'passed_descriptive_interim_only','completed_utc':now(),
        'execution_sha256':sha256(OUT/'execution.json'),'worker_sha256':sha256(Path(__file__)),
        'fit_receipt_sha256':sha256(snapshot/'complete.json'),'coordinate_sha256':receipt['coordinates_sha256'],
        'metrics':METRICS,'means400k':values.mean(axis=0).tolist(),'means300k':old.mean(axis=0).tolist(),
        'difference400k_minus300k':(values-old).mean(axis=0).tolist(),
        'cohort_macro_differences':{p:{kind:{field:(np.asarray(records[p][kind][field])-old_records[p][kind][field]).tolist()
            for field in ['field','decade','type']} for kind in ['cohort_macro','continuity_cohort_macro']} for p in BUDGETS},
        'state_audit':state,'metric_witnesses':witnesses,'control_witnesses':old_witnesses,
        'successful_added_updates':read(snapshot/'complete.json')['segment_successful_updates'],
        'fit_seconds':read(snapshot/'complete.json')['fit_seconds'],
        'joint18_contrast_family_pending':True,'confidence_intervals_or_selection_decisions_computed':False,
        'scope':'Audited point estimates from completed2D endpoint only. Main3Dfit and registered joint comparison unchanged.',
        'seconds':time.monotonic()-started,'final_test_queries_used':False,'GPU_used':False})


if __name__=='__main__':
    with threadpool_limits(limits=4):
        run()
