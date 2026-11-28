"""Full byte-replay qualification before retiring completed prefix reference caches."""
from .common import *
from .jobs import spec,enqueue
from . import projections_v2,sources,main_fits,large_geometry
import gc,subprocess,sys,time
import numpy as np

REG=ROOT/'registrations/operations-prefix-reference-scratch-v24.json'


def report_path(ds,n):
    return ROOT/'reports'/f'prefix-reference-scratch-{ds}-n{n}-v1.json'


def consumers(manifest,ignore_prefix='20g-prefix-reference-'):
    records=[]
    for path in sorted((ROOT/'queue').glob('*.json')):
        q=read(path);s=read(checked(q['spec']))
        if s['id'].startswith(ignore_prefix):continue
        if not any(d['path']==str(manifest) for d in q['dependencies']):continue
        receipt=ROOT/'jobs'/s['id']/'receipt.json'
        if receipt.exists() and read(receipt)['status']=='complete':
            outputs=[]
            for output in s['expected_outputs']:
                p=Path(output);assert p.exists(),p
                outputs.append(bind(p))
            records.append(dict(id=s['id'],spec=q['spec'],receipt=bind(receipt),outputs=outputs,status='complete'))
        else:
            assert s['id'] in ['19-large-geometry-monet','19-large-geometry-openalex'],s['id']
            assert s['argv'][2]==MODULE+'.large_geometry'
            assert bind(large_geometry.__file__) in s['source_bindings']
            records.append(dict(id=s['id'],spec=q['spec'],status='alignment_only_pending',
                basis='Reviewed large_geometry.run reads w2048-u323102 alignment_fit/check only; its regional descendant also reads alignment coordinates. All alignment arrays and manifests remain.'))
    return records


def no_open_readers(paths):
    # lsof checks mmap as well as file descriptors, including other users.
    r=subprocess.run(['sudo','-n','lsof','-nP','-Fpn','--',*map(str,paths)],capture_output=True,text=True,timeout=30)
    assert r.returncode==1 and not r.stdout.strip(),dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
    return dict(no_open_or_mapped_files=True,returncode=r.returncode,stderr=r.stderr)


def configure():
    from basemap.run_controller import require_active_lease
    require_active_lease()
    import torch
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    sys.path.insert(0,'/data/latent-basemap/parametric-umap06-site')


def replay(ds,n,restore=False):
    """Verification compares every coordinate byte; restore reconstructs original NPY files."""
    configure();start=time.monotonic();n=int(n);reg=read(REG)
    for b in reg['sources']:checked(b)
    group=next(v for v in reg['groups'] if v['dataset']==ds and v['training_n']==n)
    manifest=checked(group['manifest']);r=read(manifest)
    for b in group['dependencies']:checked(b)
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    models={}
    for key in group['model_keys']:
        b=r['models'][key]['model'];model=ParametricUMAP.load(str(checked(dict(path=b['path'],sha256=b['sha256']))),device='cuda')
        model.model.eval();models[key]=model
    source=sources.Source(ds);timings={};restored=[]
    try:
        for policy in ['clean','serving']:
            role=source.role('reference_'+policy,4000000);order=np.argsort(role.rows,kind='stable')
            arrays={};destinations={}
            for key in models:
                binding=r['models'][key]['coordinates']['reference_'+policy];path=Path(binding['path'])
                if restore:
                    if path.exists():
                        checked(binding);restored.append(binding);continue
                    tmp=path.with_name(path.name+'.restore.tmp');assert not tmp.exists()
                    arrays[key]=np.lib.format.open_memmap(tmp,mode='w+',shape=(4000000,2),dtype=np.float32)
                    destinations[key]=(tmp,path,binding)
                else:
                    checked(binding);arrays[key]=np.load(path,mmap_mode='r')
                    assert arrays[key].shape==(4000000,2) and arrays[key].dtype==np.float32
            digest=hashlib.sha256();begin_time=time.monotonic();verified=0
            for begin in range(0,len(role),20000):
                pos=order[begin:begin+20000];x=role[pos]
                digest.update(np.asarray(pos,dtype=np.int64).tobytes());digest.update(x.tobytes())
                for key,m in models.items():
                    if key not in arrays:continue
                    values=projections_v2.forward(m,x)
                    if restore:arrays[key][pos]=values
                    else:assert values.tobytes()==np.asarray(arrays[key][pos]).tobytes(),f'Byte mismatch: {ds}/{n}/{key}/{policy}/{begin}'
                verified+=len(pos)
            assert digest.hexdigest()==r['reference_timing'][policy]['ordered_source_chunk_sha256']
            timings[policy]=dict(rows_per_model=verified,model_count=len(models),ordered_source_chunk_sha256=digest.hexdigest(),elapsed_seconds=time.monotonic()-begin_time,
                every_coordinate_byte_compared=not restore)
            if restore:
                for key in arrays:arrays[key].flush()
            arrays.clear();gc.collect()
            if restore:
                for tmp,path,binding in destinations.values():
                    assert sha(tmp)==binding['sha256'],'Restored full NPY header/payload identity mismatch'
                    with tmp.open('rb') as f:os.fsync(f.fileno())
                    os.replace(tmp,path);restored.append(binding)
    finally:source.close()
    if restore:
        output=ROOT/'reports'/f'prefix-reference-restoration-{ds}-n{n}-{os.getpid()}.json'
        immutable(output,dict(status='complete',registration=bind(REG),restored=restored,all_full_file_hashes_exact=True,timing=timings,
            elapsed_seconds=time.monotonic()-start,completed_utc=now()))
        return
    # The final full-file hash also checks original NPY headers; the GPU replay
    # above checks every coordinate, not only a witness or numerical tolerance.
    for b in group['files']:checked(dict(path=b['path'],sha256=b['sha256']))
    actual=consumers(manifest)
    assert {v['id'] for v in actual}=={v['id'] for v in group['consumers']},'Consumer roster changed; review before retirement'
    assert all(v['status']=='complete' or v['status']=='alignment_only_pending' for v in actual)
    paths=[Path(b['path']) for b in group['files']];gc.collect();closed=no_open_readers(paths)
    proof=ROOT/'audits'/f'prefix-reference-replay-{ds}-n{n}-v1.json'
    immutable(proof,dict(status='complete',registration=bind(REG),manifest=group['manifest'],timing=timings,files=group['files'],
        all_original_file_hashes_exact=True,all_coordinates_byte_exact=True,consumer_audit=actual,readers=closed,completed_utc=now()))
    retired=[];ledger=ROOT/'audits'/f'prefix-reference-retirement-progress-{ds}-n{n}.json'
    for binding in group['files']:
        path=checked(dict(path=binding['path'],sha256=binding['sha256']));path.unlink()
        retired.append(dict(path=binding['path'],sha256=binding['sha256']))
        write(ledger,dict(status='in_progress',proof=bind(proof),retired_scratch=retired,updated_utc=now()))
    result=dict(status='complete',registration=bind(REG),proof=bind(proof),dataset=ds,training_n=n,
        retired_scratch=retired,allocated_bytes_released=sum(b['allocated_bytes'] for b in group['files']),
        retained='Every model export, query/alignment array, final-horizon reference array, scientific JSON and per-query rank/profile array. Original scientific manifests are unchanged.',
        reconstruction_command=f'{PYTHON} -m {MODULE}.prefix_reference_scratch restore {ds} {n}',
        reconstruction_scope='Must be separately admitted through the leased scheduler with full source-read/GPU/time/disk charges. Same pinned environment and source/weights; complete original file SHA256 is mandatory. This is reproducible scratch retirement, not a compressed archive.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now())
    immutable(report_path(ds,n),result);write(ledger,dict(status='complete',result=bind(report_path(ds,n)),retired_scratch=retired,updated_utc=now()))


def verify(ds,n):return replay(ds,n)
def restore(ds,n):return replay(ds,n,restore=True)


def register():
    assert not REG.exists();groups=[]
    source_files=[__file__,projections_v2.__file__,sources.__file__,main_fits.__file__,large_geometry.__file__,
        REPO/'basemap/pumap/parametric_umap/core.py',REPO/'basemap/pumap/parametric_umap/models/mlp.py']
    original=read(projections_v2.REG)
    for b in original['sources']:checked(b)
    for ds in ['monet','openalex']:
        for n in [1000000,4000000]:
            manifest=ROOT/'data'/ds/f'projections-n{n}-v1/complete.json';r=read(manifest);assert r['status']=='complete'
            keys=sorted(k for k,v in r['models'].items() if v['update']<main_fits.LONG);assert len(keys)==4
            files=[];deps=[bind(projections_v2.REG),r['evaluation'],bind(ROOT/'data'/ds/'roles.json')]
            for key in keys:
                record=r['models'][key];deps.extend([record['fit'],dict(path=record['model']['path'],sha256=record['model']['sha256'])])
                for policy in ['clean','serving']:
                    b=record['coordinates']['reference_'+policy];p=checked(b);a=np.load(p,mmap_mode='r');assert a.shape==(4000000,2) and a.dtype==np.float32
                    files.append(dict(**b,bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512,model_key=key,policy=policy));del a
            consumers_now=consumers(manifest)
            assert sum(v['id'].startswith('16-score-') and '-u650874-' not in v['id'] for v in consumers_now)==16
            groups.append(dict(dataset=ds,training_n=n,manifest=bind(manifest),model_keys=keys,files=files,dependencies=deps,consumers=consumers_now))
    immutable(REG,dict(status='registered',experiment_id='UC-operations-prefix-reference-scratch-v24',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in source_files],groups=groups,
        purpose='Release only completed prefix reference caches after full fixed-arithmetic GPU replay equality. Preserve all scientific outcomes and inputs needed by remaining architecture comparisons.',
        authorization='Owner explicitly requested a cleanup subagent for repeatable research assets. Its read-only dependency audit found32 eligible arrays and did not delete them; this prospective job performs the required full replay before retirement.',
        replay='Original source reader, stable physical-row order,20k chunks, fixed4096 padded FP32 GPU batches, four CPU threads, deterministic algorithms, no autocast or TF32. Compare every coordinate byte and ordered input digest, plus original full NPY hashes. Tolerance is exactly zero.',
        guards='All64 prefix score jobs completed with successful receipts and retained outcomes. Only pending direct manifest consumers are reviewed alignment-only large-geometry jobs. Recheck consumer identities, retained outputs and privileged open/mmap handles before retirement. Any mismatch prevents deletion.',
        forecast=dict(jobs=4,monet_each_seconds=900,openalex_each_seconds=300,threads=4,host_gib=16,each_disk_gib=.01,total_gpu_hours_bound=2/3,total_cpu_core_hours_bound=10/3,eligible_allocated_bytes=sum(v['allocated_bytes'] for g in groups for v in g['files']),
            original_full_projection_gpu_seconds=[718.03,703.10,176.50,144.45],basis='Measured original projection-stage costs include all6models plus query/alignment/latency work. Replay retains original source/PCA cost but evaluates only4prefix models.'),
        campaign_forecast='Current closedGPU charge17.93h; firstlargeWshort measured18.6updates/s projects about4.9h including preparation; otherlarge about4.9h; two native16D small fits about2.4h plus their projection/scoring and native index search. Existing total forecast30.5–32h becomes31.17–32.67h including the full0.667h replay bound, below34h. Every job still needs its complete live reservation. No extension or scientific work is displaced by an automatic cap change.',
        stopping='Any source/model/hash/input-digest/coordinate-byte/consumer/handle mismatch stops that group with originals retained. No retry with weaker precision. Failed attempts are charged. Ordinary resource and deadline admission applies. Future restoration is separately admitted, never free.',
        scientific_recipe_targets_or_gates_changed=False,resource_caps_changed=False))
    for g in groups:
        ds,n=g['dataset'],g['training_n'];j=spec(f'20g-prefix-reference-{ds}-n{n}',MODULE+'.prefix_reference_scratch',['verify',ds,n],threads=4,memory=16,
            seconds=900 if ds=='monet' else 300,gpu=True,disk=.01,outputs=[report_path(ds,n)],card='U0',experiment='UC-operations-prefix-reference-scratch-v24',registration=REG,sources=source_files,category='preparation')
        j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        enqueue(j,[dict(path=g['manifest']['path'],status='complete')])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
