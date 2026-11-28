"""Training-only uniform and occupancy-adaptive immutable ownership."""
import numpy as np
from .tiles import numpy_owner


def row_membership(values,keys):
    a=np.ascontiguousarray(values,dtype=np.int64);b=np.ascontiguousarray(keys,dtype=np.int64)
    if not len(b):return np.zeros(len(a),bool)
    dt=np.dtype((np.void,a.dtype.itemsize*a.shape[1]))
    return np.isin(a.view(dt).ravel(),b.view(dt).ravel())


class Geometry:
    def __init__(self,grid,level,tree=None):
        self.grid=grid;self.level=int(level);self.tree=tree

    def route(self,base):
        if self.tree is None:
            levels=np.full(len(base),self.level,np.int64);cells=numpy_owner(base,self.grid,self.level)
        else:
            levels=np.full(len(base),3,np.int64);cells=numpy_owner(base,self.grid,3)
            for depth in range(3,6):
                keys=np.array([r['cell'] for r in self.tree['splits'] if r['level']==depth],np.int64)
                mask=(levels==depth)&row_membership(cells,keys)
                if mask.any():
                    levels[mask]+=1;cells[mask]=numpy_owner(np.asarray(base)[mask],self.grid,depth+1)
        width=self.grid['root_width']/np.exp2(levels.astype(np.float64))
        lo=(np.asarray(self.grid['origin'],np.float64)+cells*width[:,None]).astype(np.float32)
        hi=(np.asarray(self.grid['origin'],np.float64)+(cells+1)*width[:,None]).astype(np.float32)
        up=np.nextafter(hi,lo)
        assert np.all((base>=lo)&(base<hi)&(up>=lo))
        return np.column_stack((levels,cells)),lo,up

    def audit(self,base,coords):
        owner,lo,up=self.route(base);other,_,_=self.route(coords)
        violations=np.any(owner!=other,axis=1)
        width=self.grid['root_width']/np.exp2(owner[:,0].astype(np.float64))
        u=(coords.astype(np.float64)-lo)/width[:,None]
        return dict(rows=len(base),level=self.level,adaptive=self.tree is not None,
            ownership_violations=int(violations.sum()),finite=bool(np.isfinite(coords).all()),
            near_wall_fraction=float((np.minimum(u,1-u).min(1)<.001).mean()),
            exact_coordinate_collision_excess=int(len(coords)-len(np.unique(coords,axis=0))))


def adaptive_tree(base,grid):
    assert base.shape[1]==2
    target=len(np.unique(numpy_owner(base,grid,5),axis=0))
    owner=numpy_owner(base,grid,3);cells,counts=np.unique(owner,axis=0,return_counts=True)
    leaves={(3,*map(int,c)):int(n) for c,n in zip(cells,counts)};splits=[]
    while True:
        eligible=[(n,key) for key,n in leaves.items() if key[0]<6]
        if not eligible:break
        _,key=min(eligible,key=lambda x:(-x[0],x[1]));depth=key[0]
        mask=np.all(numpy_owner(base,grid,depth)==key[1:],axis=1)
        child,cc=np.unique(numpy_owner(base[mask],grid,depth+1),axis=0,return_counts=True)
        if len(leaves)+len(child)-1>target:break
        del leaves[key];splits.append(dict(level=depth,cell=list(key[1:]),training_rows=int(mask.sum())))
        for c,n in zip(child,cc):leaves[(depth+1,*map(int,c))]=int(n)
    return dict(status='frozen',starting_level=3,maximum_level=6,occupied_leaf_budget=target,
        occupied_leaves=len(leaves),unused_leaf_budget=target-len(leaves),splits=splits,
        leaves=[dict(level=k[0],cell=list(k[1:]),training_rows=v) for k,v in sorted(leaves.items())],
        split_rule='densest occupied leaf; lexicographic tie; stop before exceeding occupied uniform-level5 budget',
        unseen_routing='follow recorded split nodes from level3, including empty children; no ownership changes after fit')
