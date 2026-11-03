"""Bounded source-distance cache for already-qualified training anchors."""
from .common import *
from .prepare import setup
import numpy as np
import sys
import time


def run(role,first='0',count='4096'):
    torch=setup();start=time.monotonic();first=int(first);count=int(count)
    regp=ROOT/'registrations/anchor-affinity-preparation-v1.json';reg=read(regp)
    assert role in reg['roles'] and count<=1000000
    manifest=read(ROOT/'data/scale2m/manifest.json');gather=read(manifest['gather_receipt']['path'])
    from experiments.benchmark_20261019.parametric_fit import NormalizedRole
    from experiments.tile_zoom_round2_20261022.sources import Source
    from experiments.tile_zoom_round2_20261022.insertion import fixed_sum
    source=Source('openalex-denseon');x=NormalizedRole({},dict(vectors=gather['output']['path'],rows=2000000))
    probes=np.linspace(0,1999999,128,dtype=np.int64)
    np.testing.assert_array_equal(x[probes],source.vectors('train_2m',probes,normalize=True))
    tx=torch.empty((2000000,768),device='cuda',dtype=torch.float32)
    for i in range(0,2000000,8192):tx[i:i+8192]=torch.from_numpy(x[i:i+8192]).cuda()
    anchor_binding=manifest['anchors'][role]['neighbors'];assert bind(anchor_binding['path'])==anchor_binding
    anchors=np.load(anchor_binding['path'],mmap_mode='r');assert first+count<=len(anchors)
    rows,ids,_,idp=source.arrays(role);order=np.argsort(rows[first:first+count],kind='stable')+first
    out=ROOT/'data/anchor-features';out.mkdir(exist_ok=True);path=out/f'{role}.{first:08d}-{count}.distances.f32.npy';assert not path.exists()
    values=np.lib.format.open_memmap(path,mode='w+',dtype='<f4',shape=(count,15))
    def evaluate(selection):
        query=source.vectors(role,selection,normalize=True);aa=np.asarray(anchors[selection],np.int64)
        with torch.inference_mode():
            product=torch.from_numpy(query).cuda()[:,None,:]*tx[torch.from_numpy(aa).cuda()]
            distance=(1-fixed_sum(product.transpose(1,2))).clamp_min(0)
        return distance.cpu().numpy()
    t=time.monotonic()
    for begin in range(0,count,1024):
        selection=order[begin:begin+1024];values[selection-first]=evaluate(selection)
        if begin%262144==0:print('anchor source distances',role,begin,count,flush=True)
    values.flush();compute_seconds=time.monotonic()-t
    witness=np.unique([first,first+count//2,first+count-1]);actual=evaluate(witness)
    np.testing.assert_array_equal(actual,values[witness-first])
    np.testing.assert_array_equal(evaluate(witness[::-1]),actual[::-1])
    for i,row in enumerate(witness):np.testing.assert_array_equal(evaluate(np.array([row]))[0],actual[i])
    q=source.vectors(role,witness,normalize=True).astype(np.float64)
    xx=x[np.asarray(anchors[witness]).ravel()].reshape(len(witness),15,768).astype(np.float64)
    scalar=np.maximum(0,1-np.sum(q[:,None,:]*xx,axis=2));error=float(np.max(abs(scalar-actual)))
    assert error<2e-6;np.testing.assert_array_equal(np.load(path,mmap_mode='r'),values)
    write(path.with_suffix('.json'),dict(status='complete',role=role,first=first,rows=count,distances=bind(path),
        anchors=anchor_binding,source_training_gather=manifest['gather_receipt'],role_manifest=manifest['role_manifest'],
        stable_ids_prefix_of=bind(idp),metric='FP32 normalized cosine to fixed exact source15 training anchors; fixed binary-tree dot reductions, TF32off',
        independent_requests_bitwise=True,witness_role_indices=witness.tolist(),fp64_scalar_max_abs_error=error,
        no_new_neighbor_selection=True,compute_seconds=compute_seconds,elapsed_seconds=time.monotonic()-start,
        source=bind(Path(__file__)),registration=bind(regp),protected_roles_opened=False,completed_utc=now()))
    source.close();print('ANCHOR AFFINITIES READY',role,first,count,compute_seconds,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
