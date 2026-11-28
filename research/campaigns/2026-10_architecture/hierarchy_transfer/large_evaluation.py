"""Same-candidate three-level zoom evaluation against two cost-covering controls."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H,guard,read,write,sha,now
from layout import similarity
from projection import project,wrapper_single
from score_math import map_recall,audit,BUDGETS


def wait(path,terminal):
    while not path.exists():
        guard()
        if terminal.exists():assert read(terminal)['status']=='complete'
        time.sleep(5)


def one(name,d,out):
    numba.set_num_threads(2)
    with threadpool_limits(limits=2):return inner(name,d,Path(out))


def inner(name,d,out):
    tick=time.monotonic();key=f'{name}-{d}d';folder=out/key;folder.mkdir()
    assert str(H)=='/data/latent-basemap/sandbox/hierarchy-transfer-20261018'
    fitroot=H/'large-maps-v1'/key;search=H/'large-source-search-v1'/name
    for root in [fitroot,search]:wait(root/'complete.json',root.parent/'terminal.json')
    fr=read(fitroot/'complete.json');sr=read(search/'complete.json')
    for filename,digest in sr['files'].items():assert sha(search/filename)==digest
    nn=np.load(search/'nearest-support.i32.npy');cos=np.load(search/'support-cosine.f64.npy')
    off=np.load(search/'truth-indptr.i64.npy');ids=np.load(search/'truth-indices.i32.npy');weights=np.load(search/'truth-weights.f64.npy')
    nref=262144;cases=['coarse200','flat263-restart','flat263-long'];scores={};records={};canaries=[]
    for label in cases:
        filename=f'{label}.f32.npy';assert sha(fitroot/filename)==fr['files'][filename]
        coordinate=np.load(fitroot/filename);assert len(coordinate)==262144
        # Actual262Kcontext parity; all queries are prospective heldout inputs.
        parallel=project(coordinate,nn[-8:],cos[-8:],batch=8,parallel=True)
        serial=project(coordinate,nn[-8:],cos[-8:],batch=4,parallel=False)
        np.testing.assert_array_equal(parallel,serial)
        np.testing.assert_array_equal(parallel[:1],wrapper_single(coordinate,nn[-8:-7],cos[-8:-7]))
        canaries.append({'case':label,'queries':8,'serial_batch4_vs_parallel_batch8_bit_exact':True,'public_single_query_witness':True})
        start=time.monotonic()
        def progress(done,total):write(folder/'progress.json',{'status':'large_projection','utc':now(),'case':label,'rows':done,'total':total})
        points=project(coordinate,nn,cos,batch=256,parallel=True,progress=progress)
        projection_seconds=time.monotonic()-start;np.save(folder/f'{label}-projected.f32.npy',points)
        start=time.monotonic();values,diag=map_recall(points[:nref],points[nref:],off,ids,weights,workers=2)
        witness=audit(points[:nref],points[nref:],off,ids,weights,values)
        np.save(folder/f'{label}-recall.f64.npy',values);scores[label]=values
        records[label]={'means':values.mean(0).tolist(),'projection_seconds':projection_seconds,
            'score_seconds':time.monotonic()-start,'ties':diag,'independent_distance_witnesses':witness}
        write(folder/'case-progress.json',{'status':'large_maps','utc':now(),'cases':records})
    zoom=H/'zoom-evaluation-v1'/key;wait(zoom/'complete.json',zoom.parent/'terminal.json')
    fine=np.load(zoom/'fine-recall.f64.npy');zr=read(zoom/'complete.json');assert sha(zoom/'fine-recall.f64.npy')==zr['files']['fine-recall.f64.npy']
    static=H/'static-evaluation-v2'/key;parent=np.load(static/'parent100-recall.f64.npy')
    assert sha(static/'parent100-recall.f64.npy')==zr['control_score_bindings'][str(static/'parent100-recall.f64.npy')]
    policies={'three_levels':np.column_stack([fine[:,0],parent[:,1],scores['coarse200'][:,2:]]),
        'fine_coarse':np.column_stack([fine[:,0],scores['coarse200'][:,1:]]),
        'medium_coarse':np.column_stack([parent[:,0],scores['coarse200'][:,1:]])}
    for label,values in policies.items():np.save(folder/f'{label}-recall.f64.npy',values);scores[label]=values
    # Training-only transition alignment; not query-based alignment or a continuity guarantee.
    medium=np.load(H/'parent-maps-v2'/key/'parent100.f32.npy');coarse=np.load(fitroot/'coarse200.f32.npy')
    aligned,transform=similarity(medium,coarse[:65536]);radius=np.sqrt(np.mean(np.sum((coarse.astype(float)-coarse.mean(0,dtype=float))**2,axis=1)))
    displacement=np.linalg.norm(aligned-coarse[:65536],axis=1)/radius
    transition={'fine':'medium65K','coarse':'coarse262K','shared_training_rows':65536,
        'transform':transform,'coarse_RMS_radius':float(radius),
        'normalized_displacement_quantiles':np.quantile(displacement,[0,.1,.5,.9,.95,1]).tolist(),
        'normalized_RMS_displacement':float(np.sqrt(np.mean(displacement**2)))}
    result={'status':'complete','utc':now(),'name':name,'dimension':d,'budgets':BUDGETS,'maps':records,
        'means':{label:values.mean(0).tolist() for label,values in scores.items()},'placement_canaries':canaries,
        'transition':transition,'query_nonmonotone_fraction':{label:float(np.any(np.diff(values,axis=1)<-1e-13,axis=1).mean()) for label,values in policies.items()},
        'fit_receipt_sha256':sha(fitroot/'complete.json'),'source_receipt_sha256':sha(search/'complete.json'),
        'zoom_receipt_sha256':sha(zoom/'complete.json'),'three_level_training_row_epochs':200*262144+250*65536,
        'flat_control_row_epochs':263*262144,'full_three_level_coordinate_payload_bytes':3*264192*d*4,
        'up_to_query_placements':3,'seconds_including_wait':time.monotonic()-tick,
        'files':{p.name:sha(p) for p in folder.glob('*.npy')},
        'scope':'Fixed endpoint policy; identicalheldoutcandidateIDs andglobaltruth atalllevels. Supports differ; source metric andevaluationpopulation unchanged. Inferencepending.'}
    write(folder/'complete.json',result);return result


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'large-evaluation-intent-v1.json');write(out/'intent.json',intent);records=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        pending=[pool.submit(one,name,d,str(out)) for name in intent['panels'] for d in [2,3]]
        for future in as_completed(pending):
            r=future.result();records.append(r);write(out/'progress.json',{'status':'three_level_comparisons','utc':now(),'completed':len(records),'total':16})
            print({'completed':r['name'],'dimension':r['dimension']},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'cases':records,'inference_pending':True})


if __name__=='__main__':run()
