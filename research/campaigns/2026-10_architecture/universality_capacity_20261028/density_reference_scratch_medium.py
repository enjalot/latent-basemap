"""Byte-replay proof before retiring one fully consumed density coordinate cache."""
from .common import *
from .jobs import spec,enqueue
from . import sources,projections_v2,density_projections_v2,prefix_reference_scratch,density_scores,precision_overlap,original_target_profiles
import numpy as np
import gc,sys,time

REG=ROOT/'registrations/operations-density-reference-scratch-v47.json'
KEY='n1000000-w2048'
MANIFEST=ROOT/'data/monet/density-projections-v2-n1000000/complete.json'
MERGED=ROOT/'data/monet/density-projections-v1/complete.json'
OUT=ROOT/'reports/density-reference-scratch-monet-medium1M-v1.json'


def consumers():
    result=[]
    for p in sorted((ROOT/'queue').glob('*.json')):
        q=read(p);s=read(checked(q['spec']))
        if s['id'].startswith('20k-density-reference-'):continue
        direct=any(d['path'] in [str(MANIFEST),str(MERGED)] for d in q['dependencies'])
        context_reader=s['argv'][2] in [MODULE+'.density_scores',MODULE+'.precision_overlap',MODULE+'.original_target_profiles']
        if not direct and not context_reader:continue
        receipt=ROOT/'jobs'/s['id']/'receipt.json'
        assert receipt.exists(),('Unfinished density-coordinate consumer',s['id'])
        r=read(receipt);assert r['status'] in ['complete','superseded'],(s['id'],r['status'])
        outputs=[bind(f) for f in s['expected_outputs']] if r['status']=='complete' else []
        result.append(dict(id=s['id'],spec=q['spec'],receipt=bind(receipt),status=r['status'],outputs=outputs))
    assert any(v['id']=='17-density-project-merge-monet' for v in result)
    assert sum(v['id'].startswith('18-density-score-') and v['status']=='complete' for v in result)==60
    return result


def register():
    assert not REG.exists();r=read(MANIFEST);assert r['status']=='complete';model=r['models'][KEY]
    b=model['serving_coordinates'];p=checked(b);arr=np.load(p,mmap_mode='r');assert arr.shape==(r['serving_rows'],2) and arr.dtype==np.float32;del arr
    files=[__file__,sources.__file__,projections_v2.__file__,density_projections_v2.__file__,prefix_reference_scratch.__file__,density_scores.__file__,precision_overlap.__file__,original_target_profiles.__file__,REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py']
    cost=r['source_read_seconds']+r['inference_seconds'][KEY]
    immutable(REG,dict(status='registered',experiment_id='UC-operations-density-reference-scratch-v47',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(f) for f in files],
        manifest=bind(MANIFEST),merged_manifest=bind(MERGED),model_key=KEY,coordinate=dict(**b,bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512),model=model['model'],fit=model['fit'],consumers=consumers(),
        purpose='Release only MONET A1M/width2048 full-serving 2D coordinates after all density consumers complete. Preserve all per-query ranks, scores, source truth, mappings, queries, model weights, fit state and scientific manifests. Remaining16D density reads2D score arrays, not this coordinate cache.',
        replay='Same canonical source reader, stable physical-row order,20000-source chunks,4096-padded CPUFP32 inference and8 threads as the original. Compare every coordinate byte and the complete ordered source digest, then check the original full NPY hash. No sample-only or tolerance-based proof.',
        guards='Freeze direct consumers of both original group and merged manifests plus every queued call of density_scores, precision_overlap and original_target_profiles, the reviewed direct/indirect readers of density_scores.context. This conservatively includes both spaces/all widths and all60 density profiles. Native16D density only reuses dual_scores/bind_truth/summarize and existing per-query2D scores; it never calls context. Recheck identical consumer roster and completed/superseded receipts, retained outputs and privileged lsof/mmap checks before deletion. Any new reader or mismatch prevents retirement.',
        resources=dict(cpu_threads=8,memory_gib=16,seconds=7500,new_gpu_hours=0,disk_gib=.01,max_cpu_core_hours_with_controller=18.75,measured_original_read_plus_medium_inference_seconds=cost,forecast_seconds=1.5*cost+300,release_gib=p.stat().st_blocks*512/GIB),
        rationale='Retained physical allocation near16.8GiB plus later fit/checkpoint reservations approaches20GiB. This third fully consumed0.691GiB cache raises possible release across the three separately verified replays to2.073GiB. It preserves the remaining medium4M full coordinates and all scientific outcomes, and leaves room to assess a contingent two-space negative-window pilot after the core portfolio; that pilot is not admitted by this cleanup. CPU replay overlaps the current independent GPU fit; no cap, free-space floor or scientific gate changes.',
        stopping='One full replay; a numerical, identity, consumer, handle or resource failure preserves the original. Restoration must be separately scheduled with full CPU/disk/time charges and match original full-file SHA256. This is scratch retirement, not a compressed archive.'))
    enqueue(spec('20k-density-reference-monet-medium1M',MODULE+'.density_reference_scratch_medium',['verify'],threads=8,memory=16,seconds=7500,disk=.01,
        outputs=[OUT],card='U0',experiment='UC-operations-density-reference-scratch-v47',registration=REG,sources=files,category='preparation'),[dict(path=str(MERGED),status='complete')])
    immutable(ROOT/'accounting/density-reference-scratch-preparation-v47.json',dict(id='density-reference-scratch-preparation-v47',category='preparation',card='U0',cpu_seconds=30,gpu_stage_seconds=0,created_utc=now()))


def replay(restore=False):
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    r=read(checked(reg['manifest']));m=r['models'][KEY];b=m['serving_coordinates'];p=Path(b['path'])
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')
    import torch
    from threadpoolctl import threadpool_limits
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    model=ParametricUMAP.load(str(checked(dict(path=m['model']['path'],sha256=m['model']['sha256']))),device='cpu');model.model.eval()
    source=sources.Source('monet');role=source.role('reference_serving');assert len(role)==r['serving_rows'];order=np.argsort(role.rows,kind='stable')
    if restore:
        assert not p.exists();tmp=p.with_name(p.name+'.restore.tmp');assert not tmp.exists();arr=np.lib.format.open_memmap(tmp,mode='w+',shape=(len(role),2),dtype=np.float32)
    else:checked(b);arr=np.load(p,mmap_mode='r')
    digest=hashlib.sha256();load_seconds=infer_seconds=0.
    try:
        with threadpool_limits(limits=8):
            for begin in range(0,len(role),20000):
                pos=order[begin:begin+20000];t=time.monotonic();x=role[pos];load_seconds+=time.monotonic()-t
                digest.update(pos.tobytes());digest.update(x.tobytes());t=time.monotonic();z=projections_v2.forward(model,x);infer_seconds+=time.monotonic()-t
                if restore:arr[pos]=z
                else:assert z.tobytes()==np.asarray(arr[pos]).tobytes(),('Density coordinate byte mismatch',begin)
                if begin%1000000==0:write(ROOT/'density-reference-scratch-medium-live.json',dict(status='restoring' if restore else 'verifying',rows=begin+len(pos),total=len(role),source_seconds=load_seconds,inference_seconds=infer_seconds,updated_utc=now()))
        assert digest.hexdigest()==r['canonical_source_chunk_sha256']
        if restore:arr.flush()
    finally:source.close()
    del arr;gc.collect()
    timing=dict(rows=len(role),source_seconds=load_seconds,inference_seconds=infer_seconds,source_digest=digest.hexdigest(),elapsed_seconds=time.monotonic()-start)
    if restore:
        assert sha(tmp)==b['sha256']
        with tmp.open('rb') as f:os.fsync(f.fileno())
        os.replace(tmp,p)
        immutable(ROOT/'reports'/f'density-reference-restoration-monet-medium1M-{os.getpid()}.json',dict(status='complete',registration=bind(REG),restored=b,full_file_sha256_exact=True,timing=timing,completed_utc=now()))
        return
    checked(b);actual=consumers();assert {x['id'] for x in actual}=={x['id'] for x in reg['consumers']}
    handles=prefix_reference_scratch.no_open_readers([p]);proof=ROOT/'audits/density-reference-replay-monet-medium1M-v1.json'
    immutable(proof,dict(status='complete',registration=bind(REG),coordinate=b,all_coordinates_byte_exact=True,full_original_file_hash_exact=True,timing=timing,consumer_audit=actual,readers=handles,completed_utc=now()))
    # Persist the proof first; an atomic unlink then retires this single cache.
    p.unlink()
    immutable(OUT,dict(status='complete',registration=bind(REG),proof=bind(proof),retired_scratch=[b],allocated_bytes_released=reg['coordinate']['allocated_bytes'],
        retained='All scientific profile/truth/per-query/mapping/model/fit/query artifacts; other density coordinates remain.',
        reconstruction_command=f'{PYTHON} -m {MODULE}.density_reference_scratch_medium restore',reconstruction_scope='Separately admit CPU/RAM/disk/time before execution. Original source/model/arithmetic and complete NPY SHA256 are mandatory.',timing=timing,completed_utc=now()))


def verify():replay(False)
def restore():replay(True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
