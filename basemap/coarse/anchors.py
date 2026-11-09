"""Training-only coordinate anchors in an already fixed loss frame."""
from pathlib import Path
import numpy as np
from .io import read, write, checked, bind, load


def transformed_blocks(source, alignment, block):
    mean=np.asarray(alignment['source_mean'],np.float64)
    radius=alignment['source_radius']
    rotation=np.asarray(alignment['rotation'],np.float64)
    for lo in range(0,len(source),block):
        value=(np.asarray(source[lo:lo+block],np.float64)-mean)/radius
        yield lo,(value@rotation).astype(np.float32)


def prepare_anchor(root,roster,spec):
    root=Path(root);ds=spec['dataset'];out=root/'targets'/ds/spec['anchor_name']
    out.mkdir(parents=True,exist_ok=True)
    alignment=read(checked(spec['alignment']))
    source=load(checked(spec['source_coordinates']))
    target=read(checked(spec['target']))
    assert source.shape==(2000000,3) and source.dtype==np.float32
    assert alignment['spec']['source_coordinates']==spec['source_coordinates']
    assert alignment['spec']['source_model']==spec['source_model']
    assert alignment['target']==spec['target']
    labels=np.lib.format.open_memmap(out/'normalized-training.npy',mode='w+',dtype=np.float32,shape=source.shape)
    difference=0.;baseline=load(checked(target['normalized_training']))
    for lo,value in transformed_blocks(source,alignment,spec['block_rows']):
        labels[lo:lo+len(value)]=value
        difference+=float(np.square(value.astype(np.float64)-baseline[lo:lo+len(value)]).sum(dtype=np.float64))
    labels.flush();del labels
    write(out/'manifest.json',dict(dataset=ds,spec=spec,training_rows=len(source),
        normalized_training=bind(out/'normalized-training.npy'),target=spec['target'],
        alignment=spec['alignment'],source_model=spec['source_model'],
        source_coordinates=spec['source_coordinates'],mse_from_teacher_labels=difference/(len(source)*3),
        scope='Initial map coordinates on 2M A rows, transformed in FP64 by the existing fixed loss-frame alignment and cast once to FP32. Training-only labels; no query/reference coordinates or new learned transform.'))


def verify_anchor(root,roster,spec):
    root=Path(root);ds=spec['dataset'];path=root/'targets'/ds/spec['anchor_name']/'manifest.json';v=read(path)
    for key in ['alignment','source_coordinates','source_model','target','normalized_training']:checked(v[key])
    alignment=read(v['alignment']['path']);source=load(v['source_coordinates']);labels=load(v['normalized_training'])
    assert labels.shape==source.shape==(2000000,3) and labels.dtype==source.dtype==np.float32
    assert np.isfinite(labels).all() and np.isfinite(source).all()
    assert alignment['spec']['source_coordinates']==v['source_coordinates']
    assert alignment['spec']['source_model']==v['source_model'] and alignment['target']==v['target']
    source_manifest=read(checked(v['spec']['source_coordinate_manifest']))
    assert all(source_manifest['coordinates']['train'][key]==value for key,value in v['source_coordinates'].items())
    assert v['spec']['training_ids']==roster['data'][ds]['training_ids']
    target=read(v['target']['path'])
    assert target['source_training']==roster['data'][ds]['source_train']
    ids=load(checked(v['spec']['training_ids']));assert len(ids)==2000000 and len(np.unique(ids))==len(ids)
    for lo,expected in transformed_blocks(source,alignment,v['spec']['block_rows']):
        assert np.array_equal(labels[lo:lo+len(expected)].view(np.uint32),expected.view(np.uint32))
    write(root/'verification'/f'anchor-{ds}-{spec["anchor_name"]}.json',dict(status='pass',
        manifest=bind(path),training_rows=len(labels),finite=True,all_labels_replay_exact=True,
        unique_training_ids=len(ids),canonical_training_provenance_exact=True,
        mse_from_teacher_labels=v['mse_from_teacher_labels'],
        scope='Root-owned post-run full-array label formula and provenance audit, not unseen quality or independent replication.'))
