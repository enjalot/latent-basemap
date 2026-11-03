"""UNADMITTED M2 canonical standardization, residual routing and fallback.

The three stages carry FP64 residuals, including between books. Eager scalar
component operations deliberately forbid a dot-product reduction or fused FMA.
Corpus statistics, anchored Lloyd fitting, source roles and registry support
counts are separately authenticated producers, not inferred by this module.
"""
from __future__ import annotations

import torch
from torch import nn


def finite(value,label):
    if not bool(torch.isfinite(value).all()):raise FloatingPointError('Nonfinite M2 '+label)
    return value


class Standardization(nn.Module):
    def __init__(self,mean_h,denom_h,mean_y,sigma,raw_h_rms):
        super().__init__()
        for value in (mean_h,denom_h,mean_y,sigma,raw_h_rms):
            if value.dtype!=torch.float64:raise ValueError('Serialized FP64 training-only statistics required')
            finite(value,'normalization statistic')
        if mean_h.shape!=(16,) or denom_h.shape!=(16,) or mean_y.shape not in ((2,),(3,)) or sigma.ndim or raw_h_rms.ndim:
            raise ValueError('Invalid normalization statistic shape')
        if bool(raw_h_rms<0) or bool(sigma<1e-6) or bool((denom_h<1e-6*raw_h_rms.clamp_min(1.)).any()):
            raise ValueError('Normalization floors were not applied')
        for name,value in dict(mean_h=mean_h,denom_h=denom_h,mean_y=mean_y,sigma=sigma,raw_h_rms=raw_h_rms).items():
            self.register_buffer(name,value.detach().clone())

    def forward(self,raw_h,root_y):
        if raw_h.dtype!=torch.float32 or raw_h.ndim!=2 or raw_h.shape[1]!=16 or root_y.dtype!=torch.float32 or root_y.shape!=(len(raw_h),len(self.mean_y)):
            raise ValueError('Canonical FP32 parent outputs required')
        finite(raw_h,'parent h16');finite(root_y,'parent overview')
        h=finite((raw_h.to(torch.float64)-self.mean_h)/self.denom_h,'standardized h64').to(torch.float32)
        y=finite((root_y.to(torch.float64)-self.mean_y)/self.sigma,'standardized overview64').to(torch.float32)
        return finite(h,'standardized h32'),finite(y,'standardized overview32')


def prefix_ids(codes):
    if codes.dtype!=torch.int64 or codes.ndim!=2 or codes.shape[1]!=3 or bool(((codes<0)|(codes>=16)).any()):
        raise ValueError('Three ordered residual code IDs in0..15 required')
    return torch.stack((1+codes[:,0],17+16*codes[:,0]+codes[:,1],
                        273+256*codes[:,0]+16*codes[:,1]+codes[:,2]),dim=1)


def validate_active(active):
    if active.dtype!=torch.bool or active.shape!=(4369,) or not bool(active[0]):raise ValueError('Frozen root-inclusive prefix registry required')
    device=active.device
    parent2=1+torch.arange(256,device=device)//16
    parent3=17+torch.arange(4096,device=device)//16
    if bool((active[17:273]&~active[parent2]).any()) or bool((active[273:]&~active[parent3]).any()):
        raise ValueError('Active prefix registry must be ancestor-closed')
    return active


def selected_prefix(codes,active,requested_level=2):
    if type(requested_level) is not int or not 1<=requested_level<=3:raise ValueError('Registered requested level1,2 or3 required')
    validate_active(active);paths=prefix_ids(codes)
    selected=torch.zeros(len(codes),dtype=torch.int64,device=codes.device);depth=torch.zeros_like(selected)
    for level in range(requested_level):
        eligible=active[paths[:,level]]
        selected=torch.where(eligible,paths[:,level],selected)
        depth=torch.where(eligible,torch.full_like(depth,level+1),depth)
    return selected,depth,paths


class ResidualRouter(nn.Module):
    def __init__(self,books,*,kind):
        super().__init__()
        expected=(3,16,16) if kind=='shared' else (273,16,16) if kind=='unshared' else None
        if expected is None or books.shape!=expected or books.dtype!=torch.float32:raise ValueError('Registered shared or unshared FP32 books required')
        finite(books,'serialized books')
        if bool((books[:,0]!=0).any()) or bool(torch.signbit(books[:,0]).any()):raise ValueError('Every entry zero must be positive zero')
        self.kind=kind;self.register_buffer('books',books.detach().clone())

    @torch.no_grad()
    def forward(self,h):
        if h.dtype!=torch.float32 or h.ndim!=2 or h.shape[1]!=16:raise ValueError('Canonical standardized FP32 h16 required')
        residual=finite(h,'router input').to(torch.float64)
        codes=[];margins=[];winning_distances=[];carried=[]
        for stage in range(3):
            carried.append(residual.clone())
            if self.kind=='shared':centers=self.books[stage].to(torch.float64).expand(len(h),-1,-1)
            else:
                indices=torch.zeros(len(h),dtype=torch.int64,device=h.device) if stage==0 else 1+codes[0] if stage==1 else 17+16*codes[0]+codes[1]
                centers=self.books[indices].to(torch.float64)
            distances=[]
            for center in range(16):
                total=torch.zeros(len(h),dtype=torch.float64,device=h.device)
                for component in range(16):
                    delta=residual[:,component]-centers[:,center,component]
                    square=delta*delta;total=total+square
                distances.append(finite(total,'ordered center distance'))
            distances=torch.stack(distances,dim=1)
            # Torch argmin specifies the first minimum, matching strict replacement.
            winner=distances.argmin(dim=1);codes.append(winner)
            row=torch.arange(len(h),device=h.device);best=distances[row,winner]
            winning_distances.append(best)
            chosen=centers[row,winner]
            margin=torch.full_like(best,float('inf'))
            for center in range(16):
                norm2=torch.zeros_like(best)
                for component in range(16):
                    delta=centers[:,center,component]-chosen[:,component]
                    square=delta*delta;norm2=norm2+square
                finite(norm2,'ordered center separation')
                # Identical centers define no separating bisector. Other exact
                # ties have zero margin; positive infinity is an explicit flag.
                safe=torch.where(norm2>0,norm2,torch.ones_like(norm2))
                candidate=(distances[:,center]-best)/(2*torch.sqrt(safe))
                candidate=torch.where(norm2>0,candidate,torch.full_like(candidate,float('inf')))
                margin=torch.minimum(margin,candidate)
            margins.append(margin)
            residual=finite(residual-chosen,'carried residual64')
        return dict(codes=torch.stack(codes,dim=1),margins=torch.stack(margins,dim=1),
                    winning_distances=torch.stack(winning_distances,dim=1),
                    residuals_before=torch.stack(carried,dim=1),final_residual=residual)
