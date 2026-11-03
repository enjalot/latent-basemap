"""Admitted2D coherent4M refinement, fitting as qualified graphs arrive."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
import time
import numpy as np
from hierarchy_common import H, C, read, write, now, sha, checked
import openalex_4m_window_pilot as pilot

OUT=H/'openalex-4m-full-fit-v1'
GRAPHS=H/'openalex-4m-window-graphs-full2d-v1'
PILOT=H/'openalex-4m-window-pilot-v1'
pilot.OUT=OUT
pilot.GRAPHS=GRAPHS


def one(w):
    while not (GRAPHS/f'2d-w{w:03d}/complete.json').exists():
        pilot.check()
        if (GRAPHS/'terminal.json').exists():assert read(GRAPHS/'terminal.json')['status']=='complete'
        time.sleep(5)
    assert read(GRAPHS/f'2d-w{w:03d}/complete.json')['graph_gate_passed']
    return pilot.one((2,w))


def assemble(records):
    folder=OUT/'fits/2d';folder.mkdir(parents=True)
    native=np.load(C/'support4m-projection-v1/native-2d.f32.npy').astype(np.float64)
    centers=np.load(C/'hierarchical-preflight-v1/centers-2d.f64.npy')
    owner=np.full(4000000,-1,np.int16);best=np.full(4000000,np.inf)
    for w in range(128):
        pilot.check();rows=np.load(GRAPHS/f'2d-w{w:03d}/anchor_indices.u32.npy')
        distance=np.linalg.norm(native[rows]-centers[w],axis=1)
        chosen=distance<best[rows];best[rows[chosen]]=distance[chosen];owner[rows[chosen]]=w
    frame=read(C/'support4m-projection-v1/complete-2d.json')
    scale=frame['scale'];center=np.asarray(frame['mean_native_coordinates'])
    parent=np.load(C/'support4m-refinement-v2/fits/2d/i00050/anchors.f64.npy')
    final=parent.copy();count=np.zeros(len(parent),np.uint8);receipts=[]
    for w in range(128):
        pilot.check();path=OUT/f'2d-w{w:03d}';record=records[w]
        for name,digest in record['files'].items():checked(path/name,digest)
        graph=GRAPHS/f'2d-w{w:03d}';checked(graph/'complete.json',record['graph_receipt_sha256'])
        rows=np.load(graph/'anchor_indices.u32.npy');raw=np.load(path/'local.f32.npy').astype(np.float64)
        a=record['alignment'];aligned=a['scale']*raw @ np.asarray(a['rotation'])+a['offset']
        np.testing.assert_array_equal(aligned,np.load(path/'aligned.f64.npy'))
        selected=owner[rows]==w
        final[rows[selected]]=(aligned[selected]-center)*scale;count[rows[selected]]+=1
        receipts.append({'window':w,'owned_rows':int(selected.sum()),'fit_receipt_sha256':sha(path/'complete.json'),
                         'graph_receipt_sha256':sha(graph/'complete.json'),'pilot_reused':w in pilot.WINDOWS})
    np.testing.assert_array_equal(count,(owner>=0).astype(np.uint8))
    np.testing.assert_array_equal(final[owner<0],parent[owner<0]);assert np.isfinite(final).all()
    np.save(folder/'hard-anchors.f64.npy',final);np.save(folder/'owner.i16.npy',owner)
    result={'status':'complete','utc':now(),'dimension':2,'support_rows':4000000,'windows':128,
            'candidate':'hard','ownership':'nearest-containing window inoriginalnative coordinates;tiesfirstwindow index',
            'covered_rows':int(count.sum()),'all_owned_rows_reconstructed_exactly':True,
            'uncovered_strong_parent_unchanged_exactly':True,'frame':'Selected4M rawtSNE frame',
            'files':{p.name:sha(p) for p in folder.glob('*.npy')},'window_receipts':receipts,
            'candidate_query_quality_computed':False,'final_test_queries_used':False}
    write(folder/'complete.json',result);return result


def run():
    tick=time.monotonic();plan=read(H/'openalex-4m-full-fit-intent-v1.json');write(OUT/'contract.json',plan)
    for path,digest in plan['input_sha256'].items():pilot.check();checked(path,digest)
    for name,digest in read(pilot.VENDOR/'manifest.json').items():checked(pilot.VENDOR/name,digest)
    assert read(PILOT/'summary.json')['dimensions']['2']['training_only_gates']['hard']['admit_full_followup']
    results={}
    for w in pilot.WINDOWS:
        old=PILOT/f'2d-w{w:03d}';record=read(old/'complete.json');path=OUT/old.name;path.mkdir()
        assert (record['dimension'],record['window'],record['epochs'],record['negative_sample_rate'])==(2,w,200,60)
        for name,digest in record['files'].items():checked(old/name,digest);os.link(old/name,path/name)
        write(path/'complete.json',record);results[w]=record
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,w) for w in range(128) if w not in pilot.WINDOWS]
        for future in as_completed(futures):
            result=future.result();results[result['window']]=result
            write(OUT/'progress.json',{'status':'fitting_coherent4M2D_hard','utc':now(),'completed':len(results),
                  'total':128,'pilot_fits_reused':8,'seconds':time.monotonic()-tick})
    fit=assemble(results)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,'fit':fit,
          'fit_receipt_sha256':sha(OUT/'fits/2d/complete.json'),'new_fits':120,'pilot_fits_reused':8,
          'candidate_query_quality_computed':False,'final_test_queries_used':False})


if __name__=='__main__':run()
