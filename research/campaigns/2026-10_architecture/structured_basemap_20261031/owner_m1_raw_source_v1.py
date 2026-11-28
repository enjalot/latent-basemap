"""Frozen MONET raw-embedding preprocessing boundary for saved M1 maps."""
from pathlib import Path
import hashlib,sys,time,traceback
from .durable_common import bind,checked,read,write


def preprocess(values,mean,components,np):
    if values.dtype!=np.float32 or values.ndim!=2 or values.shape[1]!=1536 or not np.isfinite(values).all():raise ValueError('Finite FP32 MONET1536 input required')
    result=np.empty((len(values),768),np.float32)
    for first in range(0,len(values),20000):
        count=min(20000,len(values)-first);padded=np.zeros((20000,1536),np.float32);padded[:count]=values[first:first+count]
        projected=(padded-mean)@components
        projected/=np.linalg.norm(projected,axis=1,keepdims=True)+np.float32(1e-12)
        canonical=projected[:count].astype(np.float16).astype(np.float32)
        norm=np.linalg.norm(canonical,axis=1,keepdims=True)
        if not np.isfinite(norm).all() or np.any(norm<=0):raise ValueError('Invalid canonical PCA norm')
        result[first:first+count]=canonical/norm
    return result


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);start=time.monotonic();source=None
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec)
        from .sources import Source
        from .p1_pipeline_v1 import clamp_known_import_effects
        from .owner_r4_assets_v1 import save_array
        source=Source('monet');guard2,_=clamp_known_import_effects();science=read(checked(spec['scientific']))
        original=read(spec['source_result'])['result'];evaluation=read(spec['evaluation_source_result'])['result']
        if bind(source.role_path)!=original['source_identity']['roles']:raise ValueError('Source roles changed')
        pieces=[];expected=[];ids=[];read_start=time.monotonic()
        for role,count in [('dev',4096),('fitted_A',512)]:
            allowed=source.role(role,count);raw=source.store.read_rows(allowed.rows,dtype=np.float32)
            pieces.append(raw);ids.extend(allowed.ids.tolist())
            expected.append(np.load(checked(evaluation['roles'][role]['canonical_parent']),allow_pickle=False))
        raw=np.concatenate(pieces);target=np.concatenate(expected);source_read_seconds=time.monotonic()-read_start
        if raw.shape!=(4608,1536):raise ValueError('Complete original serving raw panel required')
        digest=hashlib.sha256(raw.tobytes()).hexdigest();begin=time.monotonic();actual=preprocess(raw,source.mean,source.components,np);full_seconds=time.monotonic()-begin
        if actual.tobytes()!=target.tobytes():raise AssertionError('Original raw→canonical bytes differ')
        checks=[]
        for count in (1,17,511,1024,4097):
            positions=((np.arange(count,dtype=np.int64)*17)%4097)[::-1].copy()
            begin=time.monotonic();got=preprocess(raw[positions],source.mean,source.components,np)
            if got.tobytes()!=target[positions].tobytes():raise AssertionError('Preprocessing batch/order/duplicate drift')
            checks.append(dict(rows=count,exact=True,seconds=time.monotonic()-begin))
        warm={}
        for count in (1,32,256,1024):
            clocks=[]
            for _ in range(5):
                begin=time.monotonic();got=preprocess(raw[:count],source.mean,source.components,np);clocks.append(time.monotonic()-begin)
                if got.tobytes()!=target[:count].tobytes():raise AssertionError('Warm canonical bytes drift')
            warm[str(count)]=dict(repeats_seconds=clocks,median_seconds=float(np.median(clocks)))
        if hashlib.sha256(raw.tobytes()).hexdigest()!=digest:raise AssertionError('Input changed')
        model=out/'retained/preprocessing.npz'
        with model.open('xb') as f:np.savez(f,mean=source.mean,components=source.components)
        write(out/'result.json',dict(status='complete',result=dict(raw_input=save_array(out/'retained/raw1536.npy',raw),canonical_input=save_array(out/'retained/canonical768.npy',target),
            ordered_ids=save_array(out/'retained/ids.npy',np.asarray(ids,np.int64)),preprocessing=bind(model),preprocessing_serialized_bytes=model.stat().st_size,
            preprocessing_tensor_bytes=source.mean.nbytes+source.components.nbytes,original_source_bindings=source.source_bindings,
            full_panel_seconds=full_seconds,source_read_seconds=source_read_seconds,checks=checks,warm=warm,exact_original_canonical_bytes=True,
            scientific=spec['scientific'],scope='Supplied finite FP32 MONET1536 embedding → original fixed20000 FP32 PCA/normalize → FP16 canonical quantization → FP32 unit normalization. No source index, graph, reference population or neighbor lookup needed for new input. Raw-content encoder is upstream and unmeasured. Actual input rows are only original dev4096/fitted512. Warm CPU preprocessing timing separate from GPU placement, not an end-to-end latency sum. Mean/components inherited fitting scope reported by producer; no new preprocessing fit.'),elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise
    finally:
        if source is not None:source.close()


if __name__=='__main__':main(sys.argv[1])
