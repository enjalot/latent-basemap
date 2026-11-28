"""UNADMITTED P1 canonical feature projection and training-only PCA.

The admitted wrapper authenticates models, source roles and producer receipts.
These routines freeze the numerical path; numerical parity and complete costs
still require actual qualification before any scientific consumer is bound.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import p1_assets, p1_components
from .durable_common import ROOT, bind, checked, immutable, now, read, sync_directory
from .p1_source_assets_v1 import save_array


BATCH=4096
POLICY={
    'source': 'Existing guarded canonical FP32 source; no changed embedding or row normalization.',
    'pca_fit': 'Two-pass FP64 mean/covariance on exact train_A_1000000,4096-row blocks,NumPy eigh,32 descending components,deterministic signs.',
    'pca_projection': 'Pad each requested block to4096 source rows in FP64,subtract frozen FP64 mean,FP64 GEMM with frozen FP64 components,round once to FP32.',
    'model_projection': 'Evaluation-mode FP32 model,autocast off,TF32 off,source rows padded to4096; retain actual rows only.',
    'cache': 'Raw FP32 root2/PCA32/learned32 for initialP1; separate R4 code caches allow learned2,learned32 or their pair at explicitly bound states without PCA refitting. Router normalization never changes decoder inputs.',
    'normalization': 'Full-support FP64 mean and one vector RMS; frozen FP32 mean/scalar for router arithmetic. Finite RMS>1e-8.',
    'consumer_gate': 'Exact registered singleton,reorder,mixed-batch,reload and duplicate-vector tests must pass before consumer bindings. Otherwise unresolved numerical path; no silent fallback.',
}


def validate_environment():
    if torch.get_default_dtype()!=torch.float32 or torch.get_num_threads()!=1 or torch.get_num_interop_threads()!=1:
        raise ValueError('Registered FP32 single-thread execution required')
    if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):
        raise ValueError('Canonical features cannot inherit autocast')
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise ValueError('Canonical features require TF32 off')
    if not torch.are_deterministic_algorithms_enabled():
        raise ValueError('Deterministic numerical policy required')
    from threadpoolctl import threadpool_info
    if any(pool['num_threads']!=1 for pool in threadpool_info()):
        raise ValueError('Numerical library pools exceed one thread')


def input_block(values):
    values=np.asarray(values)
    if values.ndim!=2 or values.shape[1]!=768 or not 1<=len(values)<=BATCH or values.dtype!=np.float32:
        raise ValueError('One canonical FP32 source block of1..4096 complete768D rows required')
    if not np.isfinite(values).all():raise ValueError('Nonfinite canonical input')
    return values


def pca_block(values,mean,components):
    """Explicit fixed-shape arithmetic, including singleton placement."""
    values=input_block(values);mean=np.asarray(mean);components=np.asarray(components)
    if mean.shape!=(768,) or components.shape!=(768,32) or mean.dtype!=np.float64 or components.dtype!=np.float64:
        raise ValueError('Exact frozen FP64 training PCA state required')
    if not np.isfinite(mean).all() or not np.isfinite(components).all():raise ValueError('Invalid PCA state')
    padded=np.zeros((BATCH,768),np.float64);padded[:len(values)]=values
    projected=((padded-mean)@components)[:len(values)].astype(np.float32)
    if not np.isfinite(projected).all():raise FloatingPointError('Nonfinite PCA projection')
    return np.ascontiguousarray(projected)


@torch.no_grad()
def model_block(model,values,dimension):
    values=input_block(values)
    if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu') or torch.backends.cuda.matmul.allow_tf32:
        raise ValueError('Canonical model projection cannot inherit autocast/TF32')
    if dimension not in (2,32) or model.training:raise ValueError('Declared evaluation-mode2D/32D model required')
    parameters=list(model.parameters())
    if not parameters or any(p.dtype!=torch.float32 for p in parameters):raise ValueError('FP32 model parameters required')
    device=parameters[0].device
    if any(p.device!=device for p in parameters):raise ValueError('Model parameters span devices')
    data=torch.as_tensor(np.ascontiguousarray(values),device=device)
    result=p1_components.canonical_projection(model,data,batch_size=BATCH)
    if result.shape!=(len(values),dimension) or result.dtype!=torch.float32 or not bool(torch.isfinite(result).all()):
        raise FloatingPointError('Canonical model output shape/precision/finite check failed')
    return np.ascontiguousarray(result.cpu().numpy())


def new_scope(output):
    output=Path(output)
    if output.resolve()!=output or not output.is_relative_to(ROOT/'phase-b') or output.exists():
        raise ValueError('New canonical owned phase-b scope required')
    output.mkdir(parents=True)
    return output


def exact_training_role(role,role_binding):
    if role.source.ds!='openalex' or role.name!='train_A_1000000' or len(role)!=1000000:
        raise ValueError('Only exact OpenAlex1M fitting support may construct PCA/normalization')
    if role.source.roles['records'][role.name]!=role_binding:
        raise ValueError('Training-role metadata differs')
    rows=np.load(checked(role_binding['selector']),mmap_mode='r',allow_pickle=False)
    ids=np.load(checked(role_binding['ids']),mmap_mode='r',allow_pickle=False)
    if not np.array_equal(role.rows,rows) or not np.array_equal(role.ids,ids):
        raise ValueError('Training role was reordered/subsetted')


def fit_pca(role,role_binding,registration,output):
    validate_environment();exact_training_role(role,role_binding)
    if read(checked(registration)).get('p1_feature_policy')!=POLICY:
        raise ValueError('Exact prospective feature policy required')
    output=new_scope(output);started=time.monotonic()
    state=p1_assets.training_pca(role,dimension=32,chunk_rows=BATCH)
    arrays={key:save_array(output/(key+'.npy'),state.pop(key)) for key in ('mean','components','eigenvalues')}
    result=dict(schema='p1-training-pca-v1',status='complete',scientific_registration=registration,
        training_role=role_binding,source_roles=bind(role.source.role_path),policy=POLICY,
        arrays=arrays,diagnostics=state,elapsed_before_receipt_seconds=time.monotonic()-started,completed_utc=now())
    immutable(output/'complete.json',result)
    return result


def load_pca(binding,*,role_binding,registration):
    result=read(checked(binding))
    if result.get('schema')!='p1-training-pca-v1' or result.get('status')!='complete' or result['training_role']!=role_binding:
        raise ValueError('Completed exact training PCA producer required')
    if result['scientific_registration']!=registration or result['policy']!=POLICY:
        raise ValueError('PCA policy/registration mismatch')
    arrays={name:np.load(checked(value),allow_pickle=False) for name,value in result['arrays'].items()}
    for name,value in arrays.items():
        b=result['arrays'][name]
        if list(value.shape)!=b['shape'] or str(value.dtype)!=b['dtype'] or value.nbytes!=b['logical_bytes']:
            raise ValueError('PCA state schema changed')
    return arrays,result


def training_cache(role,role_binding,registration,output,*,pca,models,model_bindings,
                   expected_input_sha256,producer_bindings,purpose):
    """Stream raw feature caches without a full FP32 source duplicate.

    InitialP1 requires root2/PCA32/learned32. SeparateR4 invocations may
    produce learned2,learned32 or their pair. Bind each actual state/producer in the
    caller; a bare state fingerprint here is not model provenance proof.
    """
    function_started=time.monotonic()
    validate_environment();exact_training_role(role,role_binding)
    if read(checked(registration)).get('p1_feature_policy')!=POLICY:
        raise ValueError('Exact prospective feature policy required')
    names=set(models)
    if set(model_bindings)!=names:raise ValueError('Every model requires an exact binding')
    if purpose=='p1_full':
        if names!={'root2','learned32'} or pca is None:raise ValueError('Complete initialP1 cache roster required')
    elif purpose=='r4_codes':
        if names not in ({'learned2'},{'learned32'},{'learned2','learned32'}) or pca is not None:
            raise ValueError('Only learned2/32 code-cache subsets are permitted for R4, with no PCA refit')
    else:raise ValueError('Explicit initialP1 or R4 code-cache purpose required')
    if pca is not None:
        if producer_bindings.get('pca')!=pca:raise ValueError('PCA producer must be an exact declared dependency')
        pca,_=load_pca(pca,role_binding=role_binding,registration=registration)
    for binding in [*model_bindings.values(),*producer_bindings.values()]:checked(binding)
    output=new_scope(output);started=time.monotonic();dimensions={name:(32 if name=='learned32' else 2) for name in names}
    if pca is not None:dimensions['pca32']=32
    paths={name:output/(name+'.npy') for name in dimensions}
    arrays={name:np.lib.format.open_memmap(paths[name],mode='w+',shape=(len(role),dimension),dtype=np.float32)
            for name,dimension in dimensions.items()}
    input_digest=hashlib.sha256();timings={name:0. for name in dimensions};read_seconds=0.
    state_hash_seconds={name:0. for name in dimensions}
    def timed_model_states():
        result={}
        for name,model in models.items():
            before=time.monotonic()
            result[name]={key:p1_components.tensor_digest(value) for key,value in model.state_dict().items()}
            state_hash_seconds[name]+=time.monotonic()-before
        return result
    initial_model_state=timed_model_states()
    for begin in range(0,len(role),BATCH):
        end=min(begin+BATCH,len(role));before=time.monotonic();values=np.ascontiguousarray(role[begin:end])
        read_seconds+=time.monotonic()-before;input_digest.update(memoryview(values).cast('B'))
        for name,model in models.items():
            before=time.monotonic();arrays[name][begin:end]=model_block(model,values,dimensions[name]);timings[name]+=time.monotonic()-before
        if pca is not None:
            before=time.monotonic();arrays['pca32'][begin:end]=pca_block(values,pca['mean'],pca['components']);timings['pca32']+=time.monotonic()-before
    if input_digest.hexdigest()!=expected_input_sha256:
        raise ValueError('Feature producer source bytes differ from exact inherited graph input')
    final_model_state=timed_model_states()
    if final_model_state!=initial_model_state:raise ValueError('Frozen model state mutated during feature construction')
    records={}
    for name,value in arrays.items():
        finalize_started=time.monotonic()
        value.flush()
        with paths[name].open('rb') as stream:os.fsync(stream.fileno())
        normalization=p1_assets.vector_normalization(value)
        if (not np.isfinite(normalization['mean_fp32']).all() or
            not np.isfinite(normalization['vector_rms_fp32']) or
            float(normalization['vector_rms_fp32'])<=1e-8):
            raise ValueError('Actual frozen FP32 router normalization is invalid')
        records[name]=dict(array=dict(**bind(paths[name]),shape=list(value.shape),dtype='float32',logical_bytes=value.nbytes),
            mean_fp64=normalization['mean_fp64'].tolist(),vector_rms_fp64=normalization['vector_rms_fp64'],
            mean_fp32=normalization['mean_fp32'].tolist(),vector_rms_fp32=float(normalization['vector_rms_fp32']),
            projection_and_cache_seconds=timings[name])
        records[name]['feature_finalization_seconds']=time.monotonic()-finalize_started
        records[name]['model_state_authentication_seconds']=state_hash_seconds[name]
        records[name]['exclusive_feature_seconds']=(timings[name]+records[name]['feature_finalization_seconds']+state_hash_seconds[name])
    sync_directory(output)
    before_receipt=time.monotonic()-function_started
    shared=before_receipt-sum(value['exclusive_feature_seconds'] for value in records.values())
    if shared<0:raise AssertionError('Feature timing intervals overlap')
    result=dict(schema='p1-training-features-v1',status='complete',scientific_registration=registration,
        training_role=role_binding,source_roles=bind(role.source.role_path),policy=POLICY,
        purpose=purpose,model_bindings=model_bindings,model_state_sha256=initial_model_state,producer_bindings=producer_bindings,
        canonical_source_sha256=input_digest.hexdigest(),features=records,source_read_seconds=read_seconds,
        timings=dict(function_seconds_before_receipt=before_receipt,shared_before_receipt_seconds=shared,
            own_feature_pipeline_seconds={name:shared+value['exclusive_feature_seconds'] for name,value in records.items()},
            policy='Own projection/cache writes, array flush/fsync/normalization/hash, and pre/post model-state authentication are timed per feature. Exact role/input authentication, source reads/hash, allocation and shared bookkeeping are attributed fully to each arm. The caller records receipt serialization and entire outer-stage preparation/closure separately. No other feature work is included in an own-feature interval.'),
        elapsed_before_receipt_seconds=time.monotonic()-started,completed_utc=now(),
        cost_scope='Whole supervised task receipt includes source authentication/model loading/all serialization/hash/finalization; per-feature times do not replace that charge.')
    immutable(output/'complete.json',result)
    return result
