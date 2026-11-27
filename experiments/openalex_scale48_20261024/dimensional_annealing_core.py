"""Reference-only block relaxation while a fixed third axis is contracted."""
import numpy as np
from experiments.openalex_windows_20261024.joint_bh_core import layout


ARMS=['native250','abrupt250','anneal250']
STAGE_UPDATES=50
FRACTIONS=(1.,.75,.5,.25)


def frame(points,pca,metadata):
    points=np.asarray(points,np.float64);pca=np.asarray(pca,np.float32)
    center=np.asarray(metadata['center'],np.float64);basis=np.asarray(metadata['basis'],np.float64)
    assert points.shape==(len(pca),3) and pca.shape==(len(points),2)
    assert np.isfinite(points).all() and np.isfinite(pca).all()
    np.testing.assert_allclose(basis.T@basis,np.eye(2),rtol=0,atol=1e-12)
    normal=np.cross(basis[:,0],basis[:,1]);normal/=np.linalg.norm(normal)
    # Reuse the saved PCA plane exactly, avoiding another eigensolver choice.
    z=((points-center)@normal).astype(np.float32)
    return np.column_stack([pca,z]).astype(np.float32)


def rms(values):
    values=np.asarray(values,np.float64)
    return float(np.sqrt(np.mean(values*values)))


def contract(points,maximum_rms):
    assert np.isfinite(maximum_rms) and maximum_rms>=0
    value=np.array(points,dtype=np.float64,copy=True)
    assert value.ndim==2 and value.shape[1]==3 and np.isfinite(value).all()
    height=value[:,2]-value[:,2].mean();actual=rms(height)
    if actual>maximum_rms:height*=maximum_rms/actual
    value[:,2]=height
    return value


def run(native,rotated,neighbors,seed):
    native=np.asarray(native,np.float32);rotated=np.asarray(rotated,np.float32)
    assert native.shape==(len(rotated),2) and rotated.shape==(len(native),3)
    assert len(neighbors)==len(native)>=16 and np.isfinite(native).all() and np.isfinite(rotated).all()
    outputs={};traces={}
    for arm,initial in [('native250',native),('abrupt250',rotated[:,:2])]:
        value=initial;trace=[]
        for index in range(5):
            value=layout(value,neighbors,seed,updates=STAGE_UPDATES)
            trace.append(dict(stage=index,dimension=2,updates=STAGE_UPDATES))
        outputs[arm]=value;traces[arm]=trace
    value=np.asarray(rotated,np.float64);initial_rms=rms(value[:,2]-value[:,2].mean());trace=[]
    for index,fraction in enumerate(FRACTIONS):
        cap=initial_rms*fraction
        value=contract(value,cap)
        before=rms(value[:,2]);value=layout(value,neighbors,seed,updates=STAGE_UPDATES)
        unconstrained=rms(value[:,2]-np.asarray(value[:,2],np.float64).mean())
        value=contract(value,cap);after=rms(value[:,2])
        assert after<=cap+1e-12*max(initial_rms,1.)
        trace.append(dict(stage=index,dimension=3,updates=STAGE_UPDATES,fraction=fraction,
            height_rms_cap=cap,height_rms_before=before,height_rms_unconstrained=unconstrained,height_rms_after=after))
    # The last 50 updates use the same 2D objective as the controls.
    value=layout(value[:,:2],neighbors,seed,updates=STAGE_UPDATES)
    trace.append(dict(stage=4,dimension=2,updates=STAGE_UPDATES,fraction=0.,height_rms_after=0.))
    outputs['anneal250']=value;traces['anneal250']=trace
    assert all(x.shape==native.shape and x.dtype==np.float32 and np.isfinite(x).all() for x in outputs.values())
    return outputs,dict(stages=traces,initial_height_rms=initial_rms,
        updates_per_arm=250,optimizer_state_reset_each_50_updates=True,
        same_update_count_not_same_flops=True,fixed_PCA_frame=True)
