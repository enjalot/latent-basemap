"""Matched dense coordinate optimizer; masking changes motion, not claimed work."""
import math
import torch


def step(coords,opt,data,i,arm,origin,radius,horizon):
    pair=data['pairs'][i].long();z=coords[pair];d2=(z[:,0]-z[:,1]).square().sum(1)
    q=1/(1+1.9328083975541204*d2.clamp_min(1e-12).pow(.7904949734010681))
    loss=.5*(-torch.log(q[:512].clamp_min(1e-7)).mean()-torch.log((1-q[512:]).clamp_min(1e-7)).mean())
    ap=data['anchor_draws'][i].long();anchor=((coords[ap]-origin[ap])/radius).square().mean()
    total=loss+anchor if arm=='soft' else loss
    if not torch.isfinite(total):raise FloatingPointError(arm)
    for group in opt.param_groups:group['lr']=.02*.5*(1+math.cos(math.pi*i/horizon))
    opt.zero_grad(set_to_none=True);total.backward()
    if arm=='hard':coords.grad.mul_((~data['oldmask'])[:,None])
    if arm=='soft':coords.grad.mul_(data['affected'][:,None])
    norm=torch.nn.utils.clip_grad_norm_([coords],float('inf'),error_if_nonfinite=True);opt.step()
    return torch.stack((loss.detach(),anchor.detach(),norm.detach()))
