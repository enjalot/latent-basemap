"""Geometry-only qualification and timing; no map quality is evaluated."""
import json
import hashlib
import os
import resource
import shutil
import time
from pathlib import Path
from datetime import datetime,timezone
from threadpoolctl import threadpool_limits
import numpy as np
from source_lle import reconstruction_weights,kkt_weights,normalize_source,displacement_from_weights

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT=C.parent.parent
OUT=C/'source-lle-feasibility-v1'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')

def guard():
    if time.time()>=1792283127:raise TimeoutError('Campaign deadline')
    if shutil.disk_usage(C).free<151*2**30:raise OSError('Disk floor')
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>48*2**30:raise MemoryError('RSS limit')
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    if available<16*2**30:raise MemoryError('Host floor')

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    guard();OUT.mkdir(exist_ok=False);started=time.monotonic()
    for n in ['source_lle.py','benchmark_source_lle.py']:shutil.copyfile(Path(__file__).with_name(n),OUT/n)
    write(OUT/'contract.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'source_code_sha256':{n:sha(OUT/n) for n in ['source_lle.py','benchmark_source_lle.py']},
        'delta':.1,'neighbors':30,'seed':2026101781,'reference_samples':8192,'chunk':256,'cpu_threads':4,
        'purpose':'Source-vector identity, constrained solve, displacement invariances and timing only. No quality scores or candidate selection.',
        'final_test_queries_used':False})
    rng=np.random.default_rng(2026101781)
    query=rng.normal(size=(29,17));neighbors=rng.normal(size=(29,30,17))
    weights,stats=reconstruction_weights(query,neighbors)
    oracle=kkt_weights(query,neighbors)
    np.testing.assert_allclose(weights,oracle,atol=1e-10,rtol=1e-9)
    shifted,_=reconstruction_weights(query+8,neighbors+8)
    scaled,_=reconstruction_weights(query*3,neighbors*3)
    rotation=np.linalg.qr(rng.normal(size=(17,17)))[0]
    rotated,_=reconstruction_weights(query@rotation,neighbors@rotation)
    permuted,_=reconstruction_weights(query,neighbors[:,::-1])
    for candidate in [shifted,scaled,rotated]:np.testing.assert_allclose(candidate,weights,atol=1e-10,rtol=1e-9)
    np.testing.assert_allclose(permuted[:,::-1],weights,atol=1e-10,rtol=1e-9)
    flat,stats0=reconstruction_weights(np.ones((2,17)),np.ones((2,30,17)))
    np.testing.assert_allclose(flat,1/30,atol=0,rtol=0);assert stats0['zero_trace_rows']==2
    # A query outside one-dimensional support requires negative reconstruction weights.
    negative,_=reconstruction_weights(np.array([[3.]]),np.linspace(-1,1,30)[None,:,None])
    assert (negative<0).any()
    fixture_errors=[]
    for d in [2,3]:
        base=rng.normal(size=(29,d)).astype(np.float32);base[0,0]=-0.
        ids=np.arange(29*30).reshape(29,30);movement=rng.normal(size=(29*30,d))*.2
        similarity=rng.uniform(.2,.9,size=(29,30)).astype(np.float32)
        placed,status=displacement_from_weights(base,movement,ids,similarity,weights)
        assert np.all(status['correction_after']<=status['correction_limit']+1e-12)
        zero,_=displacement_from_weights(base,np.zeros_like(movement),ids,similarity,weights)
        np.testing.assert_array_equal(zero.view(np.uint32),base.view(np.uint32))
        constant=np.array([.25,-.5,.125])[:d]
        translated,_=displacement_from_weights(base,np.tile(constant,(len(movement),1)),ids,similarity,weights)
        np.testing.assert_array_equal(translated,(base.astype(np.float64)+constant).astype(np.float32))
        rotation=np.eye(d);rotation[:2,:2]=[[0,-1],[1,0]]
        rotated_out,_=displacement_from_weights((base@rotation).astype(np.float32),movement@rotation,ids,similarity,weights)
        np.testing.assert_allclose(rotated_out,placed@rotation,atol=2e-7,rtol=1e-7)
        scaled_out,_=displacement_from_weights(base*2,movement*2,ids,similarity,weights)
        np.testing.assert_array_equal(scaled_out,placed*2)
        fixture_errors.append({'dimension':d,'zero_constant_rotation_scale_and_correction_bound_passed':True})
    graph=C/'large-tsne-2m-v1/graph';search=C/'large-tsne-2m-v1/placement-search'
    receipt=json.loads((graph/'complete.json').read_text());sr=json.loads((search/'complete.json').read_text())
    anchor_path=graph/'anchor-vectors.f32.npy';pool_path=ROOT/'candidate-pool/embeddings.f16.npy'
    source_receipt=json.loads((ROOT/'candidate-pool/complete.json').read_text())
    paths={str(anchor_path):receipt['files'][anchor_path.name],str(pool_path):source_receipt['files'][pool_path.name]['sha256']}
    paths.update({str(search/n):h for n,h in sr['files'].items()})
    for p,h in paths.items():guard();assert sha(Path(p))==h,p
    pool=np.load(pool_path,mmap_mode='r');anchor=np.load(anchor_path,mmap_mode='r')
    nearest=np.load(search/'nearest.u32.npy',mmap_mode='r');sim=np.load(search/'cosine.f32.npy',mmap_mode='r')
    refs=np.load(C/'density-2m-v1/reference_store_rows.u32.npy')
    anchors=np.load(C/'large-tsne-2m-v1/anchor_store_rows.u32.npy')
    assert not np.intersect1d(refs,anchors).size
    assert not np.any((refs>=250000)&(refs<260000))
    np.testing.assert_array_equal(normalize_source(pool[anchors[:512]]),anchor[:512])
    samples=np.sort(rng.choice(2000000,8192,replace=False));np.save(OUT/'sample_reference_indices.u32.npy',samples.astype(np.uint32))
    elapsed=[];errors=[];l1=[];negative_count=zero_count=0;cosine_error=0.
    for start in range(0,len(samples),256):
        guard();rows=samples[start:start+256];tick=time.monotonic()
        q=normalize_source(pool[refs[rows]]);x=anchor[nearest[rows]]
        actual,st=reconstruction_weights(q,x)
        elapsed.append(time.monotonic()-tick)
        if start in [0,4096]:
            expected=kkt_weights(q[:4],x[:4]);np.testing.assert_allclose(actual[:4],expected,atol=1e-10,rtol=1e-9)
            errors.append(float(abs(actual[:4]-expected).max()))
        dots=np.einsum('nkd,nd->nk',x,q,dtype=np.float64)
        cosine_error=max(cosine_error,float(abs(dots-sim[rows]).max()))
        assert np.max(abs(dots-sim[rows]))<2e-6
        negative_count+=st['negative_weights'];zero_count+=st['zero_trace_rows'];l1.append(st['max_l1'])
    total=sum(elapsed);forecast=total/8192*2005000
    write(OUT/'complete.json',{'status':'passed_geometry_and_timing_only','completed_utc':datetime.now(timezone.utc).isoformat(),
        'contract_sha256':sha(OUT/'contract.json'),'input_sha256':paths,
        'independent_KKT_max_error':max([float(abs(weights-oracle).max())]+errors),
        'source_shift_rotation_scale_neighbor_permutation_passed':True,'negative_weights_and_zero_gram_fixture_passed':True,
        'displacement_fixtures':fixture_errors,'anchor_source_identity_passed':True,
        'lookup_cosine_max_error':cosine_error,'reference_samples':8192,'chunk_seconds':elapsed,
        'sample_seconds':total,'full_panel_linear_forecast_seconds':forecast,
        'forecast_with_50pct_margin_seconds':forecast*1.5+120,
        'negative_weights':negative_count,'max_weight_l1':max(l1),'zero_trace_rows':zero_count,
        'max_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/2**30,
        'whole_seconds':time.monotonic()-started,'GPU_used':False,'new_quality_scores_computed':False,'final_test_queries_used':False})
    print((OUT/'complete.json').read_text())

if __name__=='__main__':
    with threadpool_limits(limits=4):main()
