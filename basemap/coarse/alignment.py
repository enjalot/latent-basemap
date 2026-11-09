"""Fixed training-only frame alignment for an unchanged initial map function."""
from pathlib import Path
import math
import numpy as np
import torch
from .io import read, write, bind, checked, load


def prepare_alignment(root, roster, spec):
    root=Path(root); ds=spec['dataset']; block=spec['block_rows']
    source=load(checked(spec['source_coordinates']))
    target_record=read(checked(spec['target_manifest']))
    target=load(checked(target_record['normalized_training']))
    model=torch.load(checked(spec['source_model']),map_location='cpu',weights_only=False)
    package=torch.load(checked(spec['source_package']),map_location='cpu',weights_only=False)
    assert source.shape==target.shape==(2000000,3)
    assert model['frame']==package['frame'] and model['config']==package['config']
    total=np.zeros(3,np.float64)
    for lo in range(0,len(source),block):
        total+=np.asarray(source[lo:lo+block],np.float64).sum(axis=0,dtype=np.float64)
    mean=total/len(source); radius2=0.
    for lo in range(0,len(source),block):
        z=np.asarray(source[lo:lo+block],np.float64)-mean
        radius2+=float(np.square(z).sum(dtype=np.float64))
    radius=math.sqrt(radius2/len(source))
    assert math.isfinite(radius) and radius>0
    cross=np.zeros((3,3),np.float64)
    for lo in range(0,len(source),block):
        x=(np.asarray(source[lo:lo+block],np.float64)-mean)/radius
        y=np.asarray(target[lo:lo+block],np.float64)
        cross+=x.T@y
    cross/=len(source)
    u,s,vt=np.linalg.svd(cross,full_matrices=False); rotation=u@vt
    frame=model['frame']
    matrix=frame['scale']/radius*rotation
    shift=(np.asarray(frame['mean'],np.float64)-mean)/radius@rotation
    before=0.; after=0.
    for lo in range(0,len(source),block):
        x=(np.asarray(source[lo:lo+block],np.float64)-mean)/radius
        y=np.asarray(target[lo:lo+block],np.float64)
        before+=float(np.square(x-y).sum(dtype=np.float64))
        after+=float(np.square(x@rotation-y).sum(dtype=np.float64))
    out=root/'targets'/ds/spec['alignment_name']
    write(out/'manifest.json',dict(
        dataset=ds,spec=spec,training_rows=len(source),source_mean=mean.tolist(),source_radius=radius,
        cross_moment=cross.tolist(),singular_values=s.tolist(),rotation=rotation.tolist(),
        matrix_fp64=matrix.tolist(),shift_fp64=shift.tolist(),
        matrix_fp32=matrix.astype(np.float32).tolist(),shift_fp32=shift.astype(np.float32).tolist(),
        source_request_frame=frame,target=spec['target_manifest'],
        diagnostics=dict(singular_ratio=float(s[-1]/s[0]),orthogonality_max_abs=float(np.max(np.abs(rotation.T@rotation-np.eye(3)))),
                         determinant=float(np.linalg.det(rotation)),mse_before=before/(len(source)*3),mse_after=after/(len(source)*3)),
        scope='A-only fixed loss transform; source request function and fixed M1 labels remain unchanged. Float64 diagnostics are finite training-population readouts, not unseen quality.'
    ))


def verify_alignment(root,roster,spec):
    root=Path(root);ds=spec['dataset'];path=root/'targets'/ds/spec['alignment_name']/'manifest.json';v=read(path)
    for key in ['source_coordinates','source_coordinate_manifest','source_model','source_package','target_manifest','training_ids']:checked(v['spec'][key])
    source_manifest=read(v['spec']['source_coordinate_manifest']['path'])
    for key in ['path','sha256']:
        assert source_manifest['coordinates']['train'][key]==v['spec']['source_coordinates'][key]
        assert source_manifest['package'][key]==v['spec']['source_package'][key]
    target_record=read(v['spec']['target_manifest']['path'])
    assert target_record['source_training']==roster['data'][ds]['source_train']
    assert v['spec']['training_ids']==roster['data'][ds]['training_ids']
    source=load(v['spec']['source_coordinates']);target=load(checked(target_record['normalized_training']))
    ids=load(v['spec']['training_ids'])
    assert source.shape==target.shape==(2000000,3) and source.dtype==target.dtype==np.float32
    assert np.isfinite(source).all() and np.isfinite(target).all()
    assert len(ids)==2000000 and len(np.unique(ids))==len(ids)
    model=torch.load(v['spec']['source_model']['path'],map_location='cpu',weights_only=False)
    package=torch.load(v['spec']['source_package']['path'],map_location='cpu',weights_only=False)
    assert model['config']==package['config'] and model['frame']==package['frame']==v['source_request_frame']
    assert model['model'].keys()==package['model'].keys()
    assert all(torch.equal(value,package['model'][key]) for key,value in model['model'].items())
    rotation=np.asarray(v['rotation'],np.float64);matrix=np.asarray(v['matrix_fp64'],np.float64);shift=np.asarray(v['shift_fp64'],np.float64)
    assert np.isfinite(rotation).all() and np.isfinite(matrix).all() and np.isfinite(shift).all()
    assert v['diagnostics']['singular_ratio']>spec['minimum_singular_ratio']
    assert v['diagnostics']['orthogonality_max_abs']<=spec['orthogonality_tolerance']
    assert np.allclose(rotation.T@rotation,np.eye(3),atol=spec['orthogonality_tolerance'],rtol=0)
    assert np.array_equal(matrix.astype(np.float32),np.asarray(v['matrix_fp32'],np.float32))
    assert np.array_equal(shift.astype(np.float32),np.asarray(v['shift_fp32'],np.float32))
    frame=v['source_request_frame'];mean=np.asarray(v['source_mean']);radius=v['source_radius']
    assert math.isfinite(frame['scale']) and frame['scale']>0
    assert np.array_equal(matrix,frame['scale']/radius*rotation)
    assert np.array_equal(shift,(np.asarray(frame['mean'])-mean)/radius@rotation)
    assert v['diagnostics']['mse_after']<=v['diagnostics']['mse_before']+spec['residual_tolerance']
    witness_error=0.
    for row in spec['witness_positions']:
        q=np.asarray(source[row],np.float64)
        # Source coordinates already include the unchanged request frame.
        raw=(q-np.asarray(frame['mean']))/frame['scale']
        left=raw@matrix+shift;right=(q-mean)/radius@rotation
        witness_error=max(witness_error,float(np.max(np.abs(left-right))))
    assert witness_error<=spec['witness_tolerance']
    write(root/'verification'/f'alignment-{ds}-{spec["alignment_name"]}.json',dict(
        status='pass',manifest=bind(path),training_rows=v['training_rows'],diagnostics=v['diagnostics'],
        witness_count=len(spec['witness_positions']),max_affine_identity_error=witness_error,
        source_package_state_exact=True,source_frame_exact=True,input_shapes_finite=True,
        canonical_training_provenance_exact=True,unique_training_ids=len(ids),
        scope='Root-owned post-run transform/cast/witness audit; no query/reference alignment or independent numerical replication.'
    ))
