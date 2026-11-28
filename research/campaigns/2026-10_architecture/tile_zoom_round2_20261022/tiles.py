"""Immutable dyadic ownership with an identity-initialized bounded decoder.

Bounds are fixed from frozen overview coordinates. Each learned displacement
interpolates between that overview value and a representable point on the
chosen side of its owner cell. It never clips an unconstrained fitted layout.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn

def grid_from_training(base):
    base = np.asarray(base)
    assert base.ndim == 2 and base.shape[1] in (2,3) and np.isfinite(base).all()
    radius = max(float(np.abs(base).max()), 1.)
    width = 2.**(math.floor(math.log2(radius))+2)
    return dict(origin=[-width/2]*base.shape[1], root_width=width, levels=[2,3],
        dimensions=base.shape[1], definition='half-open dyadic cells; frozen overview routing',
        unseen_overflow='unbounded integer owner indices, no clipping to training extent')

def numpy_owner(base, grid, level):
    if level < 0:
        raise ValueError('negative level')
    width = grid['root_width']/(2**level)
    # Divide before subtracting the integer origin. Subtracting a large
    # origin first would erase tiny signed values beside the zero face.
    offset = np.asarray(grid['origin'],np.float64)/width
    assert np.equal(offset,np.floor(offset)).all()
    return np.floor(np.asarray(base,np.float64)/width).astype(np.int64)-offset.astype(np.int64)

def owner_bounds(base, grid, level):
    width = grid['root_width']/(2**level)
    origin = torch.tensor(grid['origin'],dtype=torch.float64,device=base.device)
    owner = torch.floor(base.double()/width).long()-(origin/width).long()
    lo = (origin+owner.double()*width).float()
    hi = (origin+(owner.double()+1)*width).float()
    upper = torch.nextafter(hi,lo)
    if not torch.all((base.float() >= lo) & (base.float() < hi) & (upper >= lo)):
        raise ValueError('base coordinate or export precision cannot represent its owner cell')
    return owner, lo, hi, upper

def bounded_residual(base, delta, grid, level):
    if level == 0:
        return base
    _, lo, _, upper = owner_bounds(base, grid, level)
    # All interpolation arithmetic uses FP64. The exported FP32 value lies in
    # [lo,nextafter(hi,lo)] even when tanh saturates to exactly +/-1.
    v = torch.tanh(delta.double())
    b = base.double()
    positive = torch.where(v < .5, b+v*(upper.double()-b),
                           upper.double()+(1-v)*(b-upper.double()))
    negative = torch.where(v > -.5, b+v*(b-lo.double()),
                           lo.double()+(1+v)*(b-lo.double()))
    return torch.where(v >= 0,positive,negative).float()

class TileResidual(nn.Module):
    def __init__(self, input_dim, dimensions=2, hidden=256, conditioned=True):
        super().__init__()
        self.conditioned = conditioned
        # The same input width/parameter count is used by the unconditioned
        # task mixture: its explicit two-channel level code is held at zero.
        self.net = nn.Sequential(nn.Linear(input_dim+dimensions+2,hidden),nn.SiLU(),
            nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,dimensions))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, base, grid, level, constrained=True):
        if level == 0:
            return base
        _,lo,hi,_ = owner_bounds(base,grid,level)
        local = ((base.double()-lo.double())/(hi.double()-lo.double())).float()
        code = torch.zeros((len(x),2),dtype=x.dtype,device=x.device)
        if self.conditioned:
            code[:,0] = float(level == 2)
            code[:,1] = float(level == 3)
        delta = self.net(torch.cat((x,local.to(x.dtype),code),dim=1)).float()
        if constrained:
            return bounded_residual(base,delta,grid,level)
        return base.float()+delta*(grid['root_width']/(2**level))

def audit_coordinates(base, coords, grid, level):
    owner = numpy_owner(base,grid,level)
    output_owner = numpy_owner(coords,grid,level)
    violations = int(np.count_nonzero(np.any(owner != output_owner,axis=1)))
    width = grid['root_width']/(2**level)
    local = (np.asarray(coords,np.float64)-np.asarray(grid['origin']))/width-owner
    return dict(rows=len(base),level=level,ownership_violations=violations,
        near_wall_fraction=float(np.mean(np.min(np.minimum(local,1-local),axis=1)<.001)),
        finite=bool(np.isfinite(coords).all()),
        exact_coordinate_collision_excess=int(len(coords)-len(np.unique(coords,axis=0))))
