"""UNADMITTED inherited R0 routing, with no tree fitting or quality reads.

The caller binds the exact registered root model and its canonical FP32
coordinates. This adapter reads only the inherited tree's axis/cut/depth
arrays. The selected tree binding must equal the scientific scoring record.
"""
import numpy as np

from .durable_common import checked


class RootRegions:
    """Depth-four zero-based labels from the frozen binary tree.

    The predecessor labels leaves 16..31. Subtracting16 preserves exactly
    the same partitions and provides the scorer's declared0..15 labels.
    A point equal to a cut goes right, as in hierarchy_windows_v2.route.
    """
    def __init__(self, axes, cuts, original_depth):
        if type(original_depth) is not int or original_depth < 4 or original_depth > 20:
            raise ValueError('A completed inherited tree of depth at least4 required')
        axes=np.asarray(axes);cuts=np.asarray(cuts);size=2**(original_depth+1)
        if axes.dtype!=np.int64 or cuts.dtype!=np.float64 or axes.shape!=(size,) or cuts.shape!=(size,):
            raise ValueError('Exact original tree shape and axis/cut dtypes required')
        if np.any(axes[1:16]<0) or np.any(axes[1:16]>1) or not np.isfinite(cuts[1:16]).all():
            raise ValueError('Finite 2D routing tree required')
        # Deeper branches cannot affect the registered depth-four experiment.
        self.axes=axes[:16].copy();self.cuts=cuts[:16].copy()
        self.axes.flags.writeable=False;self.cuts.flags.writeable=False
        self.original_depth=original_depth

    def route(self, root_coordinates):
        x=np.asarray(root_coordinates)
        if x.dtype!=np.float32 or x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(x).all():
            raise ValueError('Canonical finite FP32 root coordinates required')
        # Explicit promotion preserves each FP32 coordinate while comparing
        # against the original FP64 cut without rounding the tree to FP32.
        x=x.astype(np.float64);node=np.ones(len(x),np.int64);rows=np.arange(len(x))
        for _ in range(4):
            node=2*node+(x[rows,self.axes[node]]>=self.cuts[node])
        return np.array(node-16,dtype=np.int32,copy=True)


def load_registered_tree(binding, scoring):
    expected=scoring['region_tree']
    if expected.get('depth')!=4 or binding!={key:expected[key] for key in ('path','sha256')}:
        raise ValueError('Exact registered inherited R0 tree binding required')
    path=checked(binding)
    with np.load(path,allow_pickle=False) as archive:
        depth=archive['depth']
        if depth.shape!=() or depth.dtype!=np.int64:
            raise ValueError('Original scalar int64 tree depth required')
        result=RootRegions(archive['axes'],archive['cuts'],int(depth))
    checked(binding)
    return result
