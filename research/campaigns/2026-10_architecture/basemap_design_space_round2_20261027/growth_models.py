"""Hard-old coordinate updates with actual compact optimizer state."""
import torch,math

def paircoords(new,old,pair,dense=False):
    if dense:return new[pair]
    mask=pair>=len(old);return torch.where(mask[:,:,None],new[(pair-len(old)).clamp(0,len(new)-1)],old[pair.clamp(0,len(old)-1)])

def step(new,old,opt,pair,a,b,step,horizon,dense=False):
    z=paircoords(new,old,pair,dense);d=(z[:,0]-z[:,1]).square().sum(1).clamp_min(1e-12);q=(1/(1+a*d.pow(b))).clamp(1e-7,1-1e-7);loss=.5*(-torch.log(q[:512]).mean()-torch.log1p(-q[512:]).mean())
    for g in opt.param_groups:g['lr']=.02*.5*(1+math.cos(math.pi*step/horizon))
    opt.zero_grad(set_to_none=True);loss.backward()
    if dense:new.grad[:len(old)]=0
    if not torch.isfinite(new.grad).all():raise FloatingPointError('gradient')
    opt.step();return loss.detach()

def sample(data,visible):
    draw=torch.rand(512,device='cuda');ix=torch.searchsorted(data['cdf'],draw).clamp_max(len(data['cdf'])-1);pos=data['edges'][ix]
    ni=visible[torch.randint(len(visible),(512,),device='cuda')]+data['old_count'];jj=torch.randint(data['old_count']+len(visible)-1,(512,),device='cuda')
    # Uniform nonself candidate, mapped from compact visible population.
    first_compact=torch.searchsorted(data['visible_sorted'],ni-data['old_count'])+data['old_count'];jj+=jj>=first_compact
    actual=torch.where(jj>=data['old_count'],data['visible_sorted'][(jj-data['old_count']).clamp(0,len(visible)-1)]+data['old_count'],jj)
    return torch.cat((pos,torch.stack((ni,actual),1)))
