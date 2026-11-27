"""Apply every frozen static candidate identically to heldout references/queries."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from common import H,guard,now,read,write,sha
from projection import project
from score_math import map_recall,audit,BUDGETS


def spawn_probe(spec):
    d,label=spec;numba.set_num_threads(4)
    assert str(H)=='/data/latent-basemap/sandbox/hierarchy-transfer-20261018'
    source=H/'source-search-v1/monet-clip512'
    nn=np.load(source/'nearest-support.i32.npy')[-2048:][:32]
    cos=np.load(source/'support-cosine.f64.npy')[-2048:][:32]
    path=H/'parent-maps-v2'/f'monet-clip512-{d}d'/'parent100.f32.npy' if label=='parent' else H/'local-maps-v2'/f'monet-clip512-{d}d'/'seam-1.f64.npy'
    projected=project(np.load(path),nn,cos,batch=32,parallel=True)
    expected=np.load(H/'placement-canary-v1'/f'{label}-{d}d-projection.f32.npy')
    np.testing.assert_array_equal(projected,expected)
    import common
    return {'dimension':d,'map':label,'current_common_module':common.__file__,'prior_canary_bit_exact':True}


def one(name,d,out):
    numba.set_num_threads(4)
    with threadpool_limits(limits=4):return inner(name,d,Path(out))


def inner(name,d,out):
    tick=time.monotonic();key=f'{name}-{d}d';source=H/'source-search-v1'/name
    while not (source/'complete.json').exists():
        guard()
        if (source.parent/'terminal.json').exists():assert read(source.parent/'terminal.json')['status']=='complete'
        time.sleep(5)
    folder=out/key;folder.mkdir();receipt=read(source/'complete.json');roles=H/'evaluation-panels-v1'/name
    assert sha(roles/'complete.json')==receipt['role_receipt_sha256']
    for filename,digest in receipt['files'].items():assert sha(source/filename)==digest
    nn=np.load(source/'nearest-support.i32.npy');cos=np.load(source/'support-cosine.f64.npy')
    offsets=np.load(source/'truth-indptr.i64.npy');ids=np.load(source/'truth-indices.i32.npy');mass=np.load(source/'truth-weights.f64.npy')
    parent=H/'parent-maps-v2'/key;local=H/'local-maps-v2'/key;intent=read(H/'static-evaluation-intent-v1.json')
    cases={'parent100':parent/'parent100.f32.npy','whole250':parent/'whole250-restart.f32.npy','stitched':local/'stitched.f64.npy'}
    cases.update({label:local/f'{label}.f64.npy' for label in intent['repair_arms']})
    nref=receipt['reference_rows'];records={}
    # Training-source-neighbor ownership uncertainty defines boundary cohorts.
    owner=np.load(parent/'owner.i16.npy');qowner=owner[nn[nref:,:15]]
    probabilities=np.stack([(qowner==k).mean(1) for k in range(16)],axis=1)
    boundary=probabilities.max(1)<.8;np.save(folder/'query-boundary.bool.npy',boundary)
    for case,path in cases.items():
        guard();reference=np.load(path).astype(np.float32);t=time.monotonic()
        def progress(done,total):write(folder/'progress.json',{'status':'projecting','utc':now(),'case':case,'rows':done,'total':total})
        projected=project(reference,nn,cos,batch=256,parallel=True,progress=progress)
        projection_seconds=time.monotonic()-t;np.save(folder/f'{case}-projected.f32.npy',projected)
        t=time.monotonic();scores,diag=map_recall(projected[:nref],projected[nref:],offsets,ids,mass)
        witness=audit(projected[:nref],projected[nref:],offsets,ids,mass,scores)
        np.save(folder/f'{case}-recall.f64.npy',scores)
        records[case]={'means':scores.mean(0).tolist(),'projection_seconds':projection_seconds,
            'score_seconds':time.monotonic()-t,'input_coordinates_sha256':sha(path),
            'boundary_queries':int(boundary.sum()),'boundary_means':scores[boundary].mean(0).tolist() if boundary.any() else None,
            'map_tie_diagnostics':diag,'independent_witnesses':witness}
        write(folder/'case-progress.json',{'status':'scoring','utc':now(),'cases':records})
    result={'status':'complete','utc':now(),'name':name,'dimension':d,'reference_rows':nref,'query_rows':len(nn)-nref,
        'budgets':BUDGETS,'cases':records,'seconds_including_wait':time.monotonic()-tick,
        'source_search_receipt_sha256':sha(source/'complete.json'),
        'files':{p.name:sha(p) for p in folder.glob('*.npy')},
        'scope':'Common65Ksupport unseen-projection comparison; fixedtrainingfit, new262Kreferencepanel; not existingincumbent orfullcorpus claim.'}
    write(folder/'complete.json',result);return result


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);intent=read(H/'static-evaluation-intent-v1.json');write(out/'intent.json',intent)
    canary=H/'placement-canary-v1'
    while not (canary/'terminal.json').exists():guard();time.sleep(5)
    assert read(canary/'terminal.json')['status']=='complete'
    records=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        probes=list(pool.map(spawn_probe,[(2,'parent'),(3,'parent'),(2,'seam'),(3,'seam')]))
        write(out/'spawn-qualification.json',{'status':'passed','utc':now(),'probes':probes})
        pending=[pool.submit(one,name,d,str(out)) for name in intent['panels'] for d in [2,3]]
        for future in as_completed(pending):
            r=future.result();records.append(r);write(out/'progress.json',{'status':'static_comparisons','utc':now(),'completed':len(records),'total':16})
            print({'completed':r['name'],'dimension':r['dimension']},flush=True)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'panels':records,
        'inference_pending':'Fixedprimarypairedcontrasts,bootstrapandcrossdatasetinterpretation remain separate.'})


if __name__=='__main__':run()
