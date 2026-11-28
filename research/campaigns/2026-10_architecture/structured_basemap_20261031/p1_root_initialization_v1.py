"""UNADMITTED P1 two-root-regression initializer, before local objectives.

The caller must authenticate the full training root/PCA/learned feature assets,
normalization and task identity. No data discovery or standalone execution.
Source review and actual qualification remain prerequisites to use.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import torch

from . import p1_components as components,p1_training as training,p1_events as events


MODEL_SEED=172903
ROW_SEED=91013
UPDATES=1024
BATCH=1024


def constant_decoder(device):
    """Same explicit initializer policy for PCA and learned feature fits."""
    model=components.LocalDecoder(False)
    generator=torch.Generator(device='cpu').manual_seed(MODEL_SEED)
    with torch.no_grad():
        model.embedding.weight.zero_()
        for name in ('first','second','output'):
            layer=getattr(model,name);bound=math.sqrt(3/layer.in_features)
            layer.weight.uniform_(-bound,bound,generator=generator);layer.bias.zero_()
    return model.to(device)


def checked_assets(features,root,normalization):
    if torch.get_default_dtype()!=torch.float32 or torch.is_autocast_enabled(root.device.type):
        raise ValueError('Explicit FP32 initialization without ambient autocast required')
    if set(features)!={'pca32','learned32'}:raise ValueError('Both initializer arms are compulsory')
    if root.shape!=(1000000,2) or root.dtype!=torch.float32:raise ValueError('Exact1M FP32 root2 required')
    for value in [root,*features.values()]:
        if value.requires_grad or value.device!=root.device or value.dtype!=torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError('Common finite FP32 asset boundary required')
    if any(value.shape!=(1000000,32) for value in features.values()):raise ValueError('Exact1M32D features required')
    mean=normalization['mean'];rms=normalization['vector_rms']
    if mean.shape!=(2,) or rms.ndim!=0 or mean.dtype!=torch.float32 or rms.dtype!=torch.float32:
        raise ValueError('One FP32 root mean/vector RMS required')
    if mean.requires_grad or rms.requires_grad or mean.device!=root.device or rms.device!=root.device or not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(rms)) or float(rms)<=1e-8:
        raise ValueError('Invalid shared root normalization')


def initialize(features,root,normalization,identity,output):
    """Exactly two1024-update fits on identical uniform training-ID draws.

    Minimize FP32 mean squared vector error to the single normalized root.
    Features remain raw frozen FP32 PCA/code outputs; no chart-specific
    transform or source normalization is introduced. A partial paired update
    halts without acceptance. Failed runs require a new reviewed identity;
    this short initialization has no automatic continuation or retry.
    """
    checked_assets(features,root,normalization)
    identity=json.loads(json.dumps(identity,allow_nan=False))
    if set(identity)!={'training_role','families','parent','pca_features','learned_features','root_features','normalization','implementation'}:
        raise ValueError('Complete immutable initialization identity required')
    output=Path(output)
    if output.exists():raise FileExistsError('Initializer must own a new output directory')
    output.mkdir(parents=True)
    start=training.synchronized_time(root.device)
    models={name:constant_decoder(root.device) for name in ('pca32','learned32')}
    optimizers={name:components.adam(model.parameters()) for name,model in models.items()}
    if any(not torch.equal(value,models['learned32'].state_dict()[name]) for name,value in models['pca32'].state_dict().items()):
        raise AssertionError('Two initializer policies differ')
    generator=torch.Generator(device=root.device).manual_seed(ROW_SEED)
    row_bounds=torch.full((BATCH,),len(root),dtype=torch.int64,device=root.device)
    accepted_digest=hashlib.sha256();seen=torch.zeros(len(root),dtype=torch.bool,device=root.device)
    losses={name:[] for name in models};successful=0;attempted=0
    identity_initial=training.state_identity(models)
    def checkpoint():
        value=dict(schema='p1-root-initialization-v1',identity=identity,successful_updates=successful,
            attempted_updates=attempted,initial_model_sha256=identity_initial,model_seed=MODEL_SEED,row_seed=ROW_SEED,
            row_generator=generator.get_state(),accepted_rows_sha256=accepted_digest.hexdigest(),
            seen_training_rows=seen,models={name:model.state_dict() for name,model in models.items()},
            optimizers={name:opt.state_dict() for name,opt in optimizers.items()},losses=losses,
            root_normalization={k:v.detach().clone() for k,v in normalization.items()},
            objective='mean(sum((decoder(raw_features,constant_chart)-(root-mean)/vector_rms)**2,axis=coordinate))',
            numerical_policy='FP32; no AMP; Adam0.001/.9/.999/1e-8; no weight decay; global gradient clip5; same paired rows; all-or-halt',
            elapsed_seconds=training.synchronized_time(root.device)-start)
        training.atomic_torch_save(output/f'initialization-u{successful}.pt',value)
    checkpoint()
    with (output/'accepted-row-batches.sha256').open('xb',buffering=0) as tape:
        for _ in range(UPDATES):
            attempted+=1
            rows=events.uniform_below(row_bounds,generator)
            row_bytes=rows.detach().cpu().contiguous().numpy().tobytes()
            ids=torch.zeros(BATCH,dtype=torch.int64,device=root.device)
            target=(root[rows]-normalization['mean'])/normalization['vector_rms']
            records={}
            for name,model in models.items():
                predicted=model(features[name][rows],ids)
                loss=(predicted-target).square().sum(-1).mean()
                norm=components.checked_update(model,optimizers[name],loss)
                records[name]=dict(loss=float(loss.detach()),gradient_norm=float(norm))
            # Both model/optimizer updates succeeded. No changed state from a
            # failed paired update is ever a committed warm start.
            accepted_digest.update(row_bytes);tape.write(hashlib.sha256(row_bytes).digest())
            seen[rows]=True;successful+=1
            for name,record in records.items():losses[name].append(record)
            if successful in (512,1024):
                tape.flush()
                os.fsync(tape.fileno());checkpoint()
    if successful!=UPDATES:raise AssertionError('Both full root initializations are mandatory')
    return models,dict(status='complete',successful_updates_per_arm=successful,attempted_paired_updates=attempted,
        record_events_per_arm=successful*BATCH,unique_training_rows=int(seen.sum()),
        initial_model_sha256=identity_initial,final_model_sha256=training.state_identity(models),
        accepted_rows_sha256=accepted_digest.hexdigest(),model_seed=MODEL_SEED,row_seed=ROW_SEED,
        elapsed_seconds=training.synchronized_time(root.device)-start,
        scope='Root regression initialization only; local source loss and router eligibility have not been tested.')


def clone_four_heads(constants):
    """H2/H3/H4 start with exactly one common learned-feature function."""
    if set(constants)!={'pca32','learned32'} or any(model.conditioned for model in constants.values()):
        raise ValueError('Two completed constant-chart initializers required')
    device=next(constants['learned32'].parameters()).device
    result={name:components.LocalDecoder(name!='H4').to(device) for name in ('H1','H2','H3','H4')}
    for name,model in result.items():
        model.clone_constant_start(constants['pca32' if name=='H1' else 'learned32'])
    for name in ('H2','H3'):
        for layer in ('first','second','output'):
            for key,value in getattr(result[name],layer).state_dict().items():
                if not torch.equal(value,getattr(result['H4'],layer).state_dict()[key]):raise AssertionError('Clone state mismatch')
        if not torch.equal(result[name].embedding.weight,result['H4'].embedding.weight.expand(16,-1)):
            raise AssertionError('Chart embedding clone mismatch')
    return result
