"""UNEXECUTED R0 primitive fixtures. Real inherited producer remains separate."""
import numpy as np

from .p1_root_regions_v1 import RootRegions


def qualify():
    axes=np.zeros(512,np.int64);cuts=np.zeros(512,np.float64)
    # An alternating grid with exact, independently interpretable leaves.
    axes[1]=0;cuts[1]=0
    axes[2:4]=1;cuts[2:4]=0
    axes[4:8]=0;cuts[4:8]=[-2,-2,2,2]
    axes[8:16]=1;cuts[8:16]=[-2,-2,2,2,-2,-2,2,2]
    tree=RootRegions(axes,cuts,8)
    points=np.array([[-3,-3],[-3,-1],[-1,-3],[-1,-1],[-3,1],[-3,3],[-1,1],[-1,3],
                     [1,-3],[1,-1],[3,-3],[3,-1],[1,1],[1,3],[3,1],[3,3]],np.float32)
    expected=np.arange(16,dtype=np.int32)
    assert np.array_equal(tree.route(points),expected)
    assert np.array_equal(tree.route(points[::-1])[::-1],expected)
    assert np.array_equal(np.concatenate([tree.route(p[None]) for p in points]),expected)
    assert np.array_equal(tree.route(np.tile(points,(2,1))),np.tile(expected,2))
    # Exact boundary points go right at every level.
    boundary=np.array([[0,0],[-2,-2],[2,2]],np.float32)
    assert np.array_equal(tree.route(boundary),np.array([12,3,15],np.int32))
    # A cut between adjacent FP32 values must not be rounded to an endpoint.
    fine_cuts=cuts.copy();fine_cuts[1]=1+2**-25
    fine=RootRegions(axes,fine_cuts,8)
    assert fine.route(np.array([[1,0],[np.nextafter(np.float32(1),np.float32(2)),0]],np.float32)).tolist()==[6,12]
    axes[:]=1;cuts[:]=999
    assert np.array_equal(tree.route(points),expected)  # Own immutable state.
    out=tree.route(points);out[:]=-1
    assert np.array_equal(tree.route(points),expected)
    assert tree.route(np.empty((0,2),np.float32)).shape==(0,)
    failures=0
    bad=[lambda:RootRegions(np.zeros(32,np.int64),np.zeros(32,np.float32),4),
         lambda:RootRegions(np.zeros(31,np.int64),np.zeros(31,np.float64),4),
         lambda:RootRegions(np.full(32,2,np.int64),np.zeros(32,np.float64),4),
         lambda:RootRegions(np.zeros(32,np.int64),np.full(32,np.nan),4),
         lambda:RootRegions(np.zeros(32,np.int64),np.zeros(32,np.float64),True),
         lambda:tree.route(points.astype(np.float64)),
         lambda:tree.route(np.zeros((2,3),np.float32)),
         lambda:tree.route(np.array([[np.nan,0]],np.float32))]
    for run in bad:
        try:run()
        except (ValueError,TypeError):failures+=1
        else:raise AssertionError('Malformed R0 input was accepted')
    return dict(status='passed',leaf_cases=16,boundary_cases=3,rejected_cases=failures,
        scope='Synthetic routing arithmetic and ownership only; inherited archive authentication, root producer and real projection parity remain separate.')
