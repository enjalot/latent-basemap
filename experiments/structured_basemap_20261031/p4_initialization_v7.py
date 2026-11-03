"""UNINSTALLED second-tranche P4 construction and training-only calibration.

The exact guarded MONET role is copied once to resident native FP32. No H
cache, source-neighbor inference or exposed development outcome is involved.
A supervised caller binds source/calibration/initializer evidence and budgets.
"""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
import time
import numpy as np
import torch
from .durable_common import bind,immutable,read,checked
from .p1_features_v2 import validate_environment
from .p4_model_assets_v2 import construct
from .p4_observer_v7 import make_fixed_packs,ordered_squared
from .p4_training_v5 import atomic_torch_save,cpu_copy,tree_digest


def resident_source(role,device,*,expected_sha256,on_progress=None):
    """Same canonical source bytes; full20000-row transforms in physical order.

    This changes placement work only. Whole-role digest and per-row inherited
    PCA byte gates remain mandatory. Record exactly completed blocks so a
    bounded failure cannot be mistaken for a throughput measurement.
    """
    validate_environment();started=time.monotonic()
    if role.name!='train_A_1000000' or role.source.ds!='monet' or role.shape!=(1000000,768):
        raise ValueError('Exact MONET A1M canonical role required')
    device=torch.device(device);values=torch.empty((1000000,768),device=device,dtype=torch.float32)
    order=np.argsort(role.rows,kind='stable');blocks=[]
    read_start=float(role.source.read_seconds);pca_start=float(role.source.pca_seconds)
    for begin in range(0,len(role),20000):
        positions=np.ascontiguousarray(order[begin:begin+20000]);before=time.monotonic()
        block=np.ascontiguousarray(role[positions]);read_normalize_seconds=time.monotonic()-before
        if block.shape!=(len(positions),768) or block.dtype!=np.float32 or not np.isfinite(block).all():
            raise ValueError('Canonical role source boundary differs')
        before=time.monotonic();indices=torch.from_numpy(positions).to(device=device,dtype=torch.int64)
        values.index_copy_(0,indices,torch.from_numpy(block).to(device))
        returned=values.index_select(0,indices).cpu().numpy()
        if not np.array_equal(returned.view(np.uint32),block.view(np.uint32)):
            raise ValueError('Resident FP32 scattered copy differs from exact canonical source block')
        blocks.append(dict(complete_rows=begin+len(positions),read_and_normalize_seconds=read_normalize_seconds,
            transfer_scatter_verify_seconds=time.monotonic()-before,elapsed_seconds=time.monotonic()-started))
        del returned,indices,block,positions
        if on_progress is not None:on_progress(dict(status='materializing',complete_rows=blocks[-1]['complete_rows'],
            total_rows=len(role),chunk_rows=20000,order='stable_physical_source_rows',completed_blocks=list(blocks),
            source_read_seconds=float(role.source.read_seconds)-read_start,source_pca_seconds=float(role.source.pca_seconds)-pca_start,
            full_canonical_digest_complete=False))
    del order
    # Final hashing is in frozen ROLE order, never the changed physical order.
    digest=hashlib.sha256();hash_start=time.monotonic()
    for begin in range(0,len(role),4096):
        block=np.ascontiguousarray(values[begin:begin+4096].cpu().numpy())
        digest.update(memoryview(block).cast('B'))
    if digest.hexdigest()!=expected_sha256:raise ValueError('Complete canonical source hash differs from source graph')
    if values.device.type=='cuda':torch.cuda.synchronize(values.device)
    record=dict(rows=len(role),dimensions=768,dtype='float32',canonical_sha256=digest.hexdigest(),
        data_bytes=values.numel()*values.element_size(),elapsed_seconds=time.monotonic()-started,
        source_roles=bind(role.source.role_path),source_role=role.source.roles['records']['train_A_1000000'],
        tensor_version=values._version,device=str(values.device),complete_resident_copy_parity=True,
        copy_parity_rule='Exact FP32 uint32 bit patterns including signed zero for every scattered block, then whole inherited canonical hash in frozen role order.',
        construction_chunk_rows=20000,construction_order='stable_physical_source_rows',completed_blocks=blocks,
        source_read_seconds=float(role.source.read_seconds)-read_start,source_pca_seconds=float(role.source.pca_seconds)-pca_start,
        canonical_hash_seconds=time.monotonic()-hash_start,
        input_boundary='Guarded original-source/PCA/FP16/canonical FP32 reader to resident FP32; subsequent training has no source read/cache lookup.',
        memory_scope='Includes source mappings, stable row permutation, full20000-row PCA padding and transfer/verification blocks in actual process peaks; tensor bytes are not complete memory.',
        interpretation='Combined chunk/order intervention. Source counters time guarded raw reads and PCA; they do not isolate cold page-cache effects or prove a5x speedup.')
    if on_progress is not None:on_progress(dict(status='complete',complete_rows=len(role),total_rows=len(role),full_canonical_digest_complete=True,canonical_sha256=digest.hexdigest(),elapsed_seconds=record['elapsed_seconds']))
    return values,record


def freeze_calibration_events(graph_arrays,output):
    output=Path(output)
    if output.exists():raise FileExistsError('New exact calibration scope required')
    output.mkdir(parents=True)
    ids=np.asarray(graph_arrays['ordered_ids']);n=len(ids)
    if n!=1000000 or ids.dtype!=np.int64:raise ValueError('Exact A1M canonical support required')
    rng=np.random.Generator(np.random.PCG64(2026110140))
    left=rng.integers(0,n,size=32768,dtype=np.int64)
    right=rng.integers(0,n-1,size=32768,dtype=np.int64);right+=right>=left
    pairs=dict(left=torch.from_numpy(left),right=torch.from_numpy(right),
        left_ids=torch.from_numpy(ids[left].copy()),right_ids=torch.from_numpy(ids[right].copy()),
        law='PCG64seed2026110140; vector32768left draws, then vector32768other draws shifted at left; no same-ID pair.',
        generator_final_state=rng.bit_generator.state)
    fixed=make_fixed_packs(np.asarray(graph_arrays['offsets']),np.asarray(graph_arrays['targets']),ids)
    atomic_torch_save(output/'latent-pairs.pt',pairs)
    atomic_torch_save(output/'diagnostic-packs.pt',fixed)
    record=dict(schema='p4-frozen-training-calibration-events-v1',status='complete',
        latent_pairs=bind(output/'latent-pairs.pt'),diagnostic_packs=bind(output/'diagnostic-packs.pt'),
        latent_pair_state_sha256=tree_digest(pairs),diagnostic_pack_state_sha256=tree_digest(fixed),
        source_ids_sha256=hashlib.sha256(ids.astype('<i8',copy=False).tobytes()).hexdigest(),
        stage='Frozen before parent calibration and initial code outcomes',protected_outcomes_opened=False)
    immutable(output/'events.json',record)
    return pairs,fixed,record


@torch.no_grad()
def parent_rows(parent,source,positions):
    out=[]
    for begin in range(0,len(positions),4096):
        chosen=positions[begin:begin+4096];n=len(chosen)
        padded=torch.zeros((4096,768),device=source.device,dtype=torch.float32)
        padded[:n]=source[chosen.to(source.device)];y,_=parent(padded);out.append(y[:n].cpu().clone())
    return torch.cat(out)


@torch.no_grad()
def code_rows(parent,model,source,positions):
    out=[]
    for begin in range(0,len(positions),4096):
        chosen=positions[begin:begin+4096];n=len(chosen)
        padded=torch.zeros((4096,768),device=source.device,dtype=torch.float32)
        padded[:n]=source[chosen.to(source.device)];_,h=parent(padded)
        z=model.latent(padded,h)
        if z.shape!=(4096,32) or not bool(torch.isfinite(z).all()):raise FloatingPointError('Nonfinite initial latent code')
        out.append(z[:n].cpu().clone())
    return torch.cat(out)


def initialize(parent,source,pairs,output,*,source_identity,event_binding,resident_record):
    validate_environment();output=Path(output)
    if output.exists():raise FileExistsError('New exact P4 initializer scope required')
    roles=read(checked(source_identity['roles']));graph=read(checked(source_identity['graph']))
    role=roles['records']['train_A_1000000']
    if (source.shape!=(1000000,768) or source.dtype!=torch.float32
        or source.device!=next(parent.parameters()).device or source._version!=resident_record['tensor_version']
        or resident_record['rows']!=1000000 or resident_record['dimensions']!=768 or resident_record['dtype']!='float32'
        or resident_record['device']!=str(source.device) or not resident_record['complete_resident_copy_parity']
        or resident_record['source_role']!=role or resident_record['source_roles']!=source_identity['roles']
        or resident_record['canonical_sha256']!=graph['normalized_input_sha256']):
        raise ValueError('Exact authenticated resident P4 source/role required')
    events=read(checked(event_binding))
    if events['schema']!='p4-frozen-training-calibration-events-v1' or events['status']!='complete':
        raise ValueError('Complete pre-outcome calibration-event freeze required')
    stored=torch.load(checked(events['latent_pairs']),map_location='cpu',weights_only=False)
    if tree_digest(pairs)!=events['latent_pair_state_sha256'] or tree_digest(stored)!=tree_digest(pairs):
        raise ValueError('Actual latent pairs differ from frozen payload')
    ids=np.load(checked(role['ids']),mmap_mode='r',allow_pickle=False).astype(np.int64)
    if hashlib.sha256(ids.astype('<i8',copy=False).tobytes()).hexdigest()!=events['source_ids_sha256']:
        raise ValueError('Frozen calibration support IDs differ')
    for name in ('left','right'):
        positions=pairs[name];identity=pairs[name+'_ids']
        if (not isinstance(positions,torch.Tensor) or positions.device.type!='cpu' or positions.dtype!=torch.int64
            or positions.shape!=(32768,) or bool(((positions<0)|(positions>=1000000)).any())
            or not isinstance(identity,torch.Tensor) or identity.device.type!='cpu' or identity.dtype!=torch.int64
            or identity.shape!=(32768,) or not np.array_equal(ids[positions.numpy()],identity.numpy())):
            raise ValueError('Exact32768 canonical nonself latent pairs required')
    if bool((pairs['left']==pairs['right']).any()):raise ValueError('Self pair in frozen calibration')
    output.mkdir(parents=True);started=time.monotonic()
    overview=parent_rows(parent,source,torch.arange(16384)).numpy().astype(np.float64)
    center=np.array([math.fsum(float(v) for v in overview[:,j])/16384 for j in range(3)],np.float64)
    delta=overview-center;distance=ordered_squared(delta,np.zeros_like(delta))
    radius64=math.sqrt(math.fsum(float(v) for v in distance)/16384);radius=float(np.float32(radius64))
    if not math.isfinite(radius) or radius<=0:raise FloatingPointError('Degenerate fixed parent calibration radius')
    with torch.random.fork_rng(devices=[]):
        models={name:construct(name,radius).to(source.device) for name in ('warm-JC','warm-R_HX')}
    initial_bindings={};lengths={};records={}
    for name,model in models.items():
        # Save exact initialized FP32 weights before evaluating their geometry.
        path=output/(name+'-initial.pt');atomic_torch_save(path,cpu_copy(model.state_dict()))
        initial_bindings[name]=bind(path)
        left=code_rows(parent,model,source,pairs['left']).numpy().astype(np.float64)
        right=code_rows(parent,model,source,pairs['right']).numpy().astype(np.float64)
        distances=np.sqrt(ordered_squared(left,right));ordered=np.sort(distances)
        median=(float(ordered[16383])+float(ordered[16384]))/2
        scale64=1.9328**(1/(2*.7905))*median;scale=float(np.float32(scale64))
        if not math.isfinite(scale) or scale<=0:raise FloatingPointError('Degenerate initial latent length '+name)
        lengths[name]=scale;records[name]=dict(median_initial_distance=median,length_fp64=scale64,length_fp32=scale,
            distances_sha256=hashlib.sha256(distances.tobytes()).hexdigest(),
            left_initial_code_sha256=hashlib.sha256(left.tobytes()).hexdigest(),right_initial_code_sha256=hashlib.sha256(right.tobytes()).hexdigest())
    record=dict(schema='p4-initial-model-calibration-v1',status='complete',source_identity=source_identity,
        frozen_events=event_binding,resident_source=resident_record,initializers=initial_bindings,radius_rows=16384,
        radius_fp64=radius64,radius_fp32=radius,center_diagnostic_only=center.tolist(),
        parent_calibration_sha256=hashlib.sha256(overview.tobytes()).hexdigest(),
        lengths=lengths,code_diagnostics=records,elapsed_seconds=time.monotonic()-started,
        policy='No parent recenter/rescale; one radius; initial fixed code scales; no recalibration after warm or residual fitting.')
    immutable(output/'complete.json',record)
    return models,lengths,record
