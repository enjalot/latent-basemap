"""Cached immutable training context; canonical independent 1024-row insertion."""
from __future__ import annotations
import numpy as np
from .tiles import numpy_owner, owner_bounds


def fixed_sum(values):
    """Sum axis one with the same binary tree at every record position."""
    import torch
    width = values.shape[1]; padded = 1 << (width-1).bit_length()
    if width != padded:
        values = torch.cat((values, values.new_zeros((len(values),padded-width,*values.shape[2:]))),1)
    while values.shape[1] > 1:
        values = values[:,0::2] + values[:,1::2]
    return values[:,0]


def independent_difference(y, targets):
    import torch
    class Difference(torch.autograd.Function):
        @staticmethod
        def forward(ctx, points, fixed):
            return points[:,None,:]-fixed
        @staticmethod
        def backward(ctx, gradient):
            return fixed_sum(gradient), None
    return Difference.apply(y,targets)


def decode_bounds(base, delta, lower, upper):
    import torch
    v = torch.tanh(delta.double()); b = base.double()
    positive = torch.where(v < .5, b+v*(upper.double()-b),
                           upper.double()+(1-v)*(b-upper.double()))
    negative = torch.where(v > -.5, b+v*(b-lower.double()),
                           lower.double()+(1+v)*(b-lower.double()))
    return torch.where(v >= 0, positive, negative).float()


class CachedInsertion:
    def __init__(self, train_base, train_coords, grid, level, arm='tile_only', seed=42,
                 geometry=None):
        import torch
        self.grid, self.level, self.arm, self.seed = grid, int(level), arm, int(seed)
        self.n = len(train_base); self.geometry = geometry
        self.owner = (numpy_owner(train_base, grid, self.level) if geometry is None
                      else geometry.route(train_base)[0])
        cells, inverse = np.unique(self.owner, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind='stable'); counts = np.bincount(inverse)
        begins = np.r_[0, np.cumsum(counts)[:-1]]
        self.mapping = {tuple(c): (int(b), int(n)) for c,b,n in zip(cells,begins,counts)}
        self.order = torch.as_tensor(order, device='cuda')
        self.tc = torch.as_tensor(np.array(train_coords,copy=True), device='cuda')

    def insert(self, base, ids, anchors, steps=256):
        import torch
        count = len(base); assert 0 < count <= 1024
        take = np.minimum(np.arange(1024), count-1)
        base = np.asarray(base)[take]; ids = np.asarray(ids)[take]
        anchors = np.asarray(anchors)[take]
        if self.geometry is None:
            qo = numpy_owner(base, self.grid, self.level)
        else:
            qo, lower, upper = self.geometry.route(base)
        starts = np.array([self.mapping.get(tuple(c),(0,0))[0] for c in qo])
        sizes = np.array([self.mapping.get(tuple(c),(0,0))[1] for c in qo])
        positive = (np.ones(anchors.shape,bool) if self.arm != 'tile_only' else
                    np.all(self.owner[anchors] == qo[:,None,:], axis=2))
        active = positive.any(axis=1)
        b = torch.as_tensor(base, device='cuda')
        if self.geometry is None:
            _, lower, _, upper = owner_bounds(b, self.grid, self.level)
        else:
            lower = torch.as_tensor(lower, device='cuda')
            upper = torch.as_tensor(upper, device='cuda')
        aa = torch.as_tensor(anchors.astype(np.int64), device='cuda')
        pm = torch.as_tensor(positive, device='cuda', dtype=torch.float32)
        starts = torch.as_tensor(starts, device='cuda'); sizes = torch.as_tensor(sizes, device='cuda')
        qid = torch.as_tensor(np.asarray(ids,dtype=np.int64)%2147483647, device='cuda')[:,None]
        slot = torch.arange(135, device='cuda')[None,:]
        is_global = slot>=101 if self.arm!='tile_only' else torch.zeros_like(slot,dtype=torch.bool)
        is_global = is_global.expand(len(base),-1) | ((sizes[:,None]==0) & (self.arm!='tile_only'))
        local_weight = (sizes.float()/self.n).pow(.75)[:,None]
        nw = torch.where(is_global,torch.ones_like(local_weight),local_weight).expand(-1,135)
        mask = torch.as_tensor(active,device='cuda',dtype=torch.float32)
        if steps == 0:
            assert self.arm == 'tile_only', 'Anchor mean is registered only for same-owner anchors'
            # Uniform same-owner anchor average is a distinct cheap baseline.
            value = fixed_sum(self.tc[aa].double()*pm[:,:,None].double())/fixed_sum(pm).clamp_min(1)[:,None].double()
            value = value.float()
            value = torch.where(mask[:,None].bool(),value,b)
            assert torch.all((value>=lower)&(value<=upper))
            output = value.cpu().numpy()
            losses = [None,None]
        else:
            delta = torch.nn.Parameter(torch.zeros_like(b)); opt = torch.optim.Adam([delta],lr=.05)
            losses = []
            for step in range(steps):
                draw = (qid*48271+(step+1)*104729+(slot+1)*13007+(self.level+1)*7919+self.seed)%2147483647
                for _ in range(3): draw = (draw*48271)%2147483647
                local = self.order[starts[:,None]+draw%sizes[:,None].clamp_min(1)]
                neg = torch.where(is_global,draw%self.n,local)
                opt.zero_grad(set_to_none=True)
                for group in opt.param_groups: group['lr'] = .05*.5*(1+np.cos(np.pi*step/steps))
                y = decode_bounds(b,delta,lower,upper)
                targets = torch.cat((self.tc[aa],self.tc[neg]),dim=1)
                diff = independent_difference(y,targets)
                r2 = diff[:,:,0].square()
                for axis in range(1,diff.shape[2]):r2 = r2+diff[:,:,axis].square()
                radial = torch.where(r2==0,torch.zeros_like(r2),r2.clamp_min(torch.finfo(r2.dtype).tiny).pow(.7905))
                probability = (1+1.9328*radial).reciprocal().clamp(1e-7,1-1e-7)
                weights = torch.cat((pm,nw),dim=1)
                labels = torch.cat((torch.ones_like(pm),torch.zeros_like(nw)),dim=1)
                loss = torch.nn.functional.binary_cross_entropy(probability,labels,reduction='none')
                per_row = fixed_sum(loss*weights)/fixed_sum(weights).clamp_min(1)
                total = (per_row*mask).sum(); total.backward()
                assert torch.isfinite(delta.grad).all(); opt.step()
                if step in (0,steps-1):
                    actual = per_row[:count][mask[:count].bool()]
                    losses.append(float(actual.detach().mean()) if len(actual) else 0.)
            with torch.no_grad(): output = decode_bounds(b,delta,lower,upper).cpu().numpy()
        assert np.isfinite(output).all()
        np.testing.assert_array_equal(output[~active],base[~active])
        return output[:count], dict(identity_fallback_rows=int((~active[:count]).sum()),
            retained_source_anchor_fraction=float(positive[:count].mean()),
            initial_sampled_loss=losses[0],final_sampled_loss=losses[-1])
