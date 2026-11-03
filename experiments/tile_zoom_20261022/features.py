"""The one diagnosed repair: reuse frozen parent bottleneck features.

The original source embedding remains an input. The hidden width changes from
256 to 109 to keep the number of trainable residual parameters within 0.2% in
2D. No parent parameter is updated. Training-only moments standardize features.
"""
from .common import *

def register():
    initial=read(ROOT/'registrations/residual-mechanism-v1.json')
    diagnosis=ROOT/'reports/small65k-mechanism-readout-v1.json'
    assert read(diagnosis)['status']=='complete'
    config={**initial,'schema':'tile-zoom-feature-reuse-repair-v1',
        'architecture':{**initial['architecture'],'hidden':109,
            'input':'original source embedding plus frozen parent 1536-dimensional bottleneck features, local overview coordinates and level code'},
        'arms':['reuse_'+a for a in initial['arms']],
        'repair':dict(number=1,maximum=1,diagnosis=bind(diagnosis),
            reason='No residual arm passed the 65K screen, including unconstrained geometry, while DINO flat continuation gained 2.23pp B15. Test access to already learned source features before attributing failure to ownership bounds.',
            hypothesis='A freshly initialized compact head may not learn useful source geometry at the small update budget.',
            feature_location='after frozen parent down projection and residual bottleneck blocks, before up projection',
            feature_width=1536,feature_storage='temporary GPU FP32; not persisted as new corpus copy',
            normalization='training-only FP64 moments; per-feature standard deviation floor 0.001',
            original_trainable_parameters_2d=264194,repair_trainable_parameters_2d=263891,
            parent_state='frozen and shared with overview',new_capacity_claim=False)}
    immutable(ROOT/'registrations/feature-reuse-repair-v1.json',config)

def features(network,x):
    import torch.nn.functional as F
    h=network.down(F.relu(network.proj_in(x)))
    for block in network.blocks:h=h+block(h)
    return h

def load_frozen(dataset,parent):
    import torch
    from .project import load_parent_network
    net=load_parent_network(dataset,parent['model_path']).model
    net.eval()
    for p in net.parameters():p.requires_grad_(False)
    assert net.down[0].out_features==1536
    return net

def training_features(network,x):
    import torch
    h=torch.empty((len(x),1536),device=x.device,dtype=torch.float32)
    total=torch.zeros(1536,device=x.device,dtype=torch.float64)
    square=torch.zeros_like(total)
    with torch.inference_mode():
        probe=x[:32];hp=features(network,probe)
        assert torch.equal(network.proj_out(network.up(hp)),network(probe))
        for start in range(0,len(x),8192):
            block=features(network,x[start:start+8192]);h[start:start+len(block)]=block
            total+=block.double().sum(0);square+=block.double().square().sum(0)
        mean=total/len(x);scale=(square/len(x)-mean.square()).clamp_min(0).sqrt().clamp_min(.001)
        mean=mean.float();scale=scale.float()
        h.sub_(mean).div_(scale)
        # Finite-check temporaries must also respect the large-support cap.
        # The original all-at-once check allocated another feature matrix at
        # 2M and caused both optional pilots to fail before any training.
        for start in range(0,len(h),8192):
            assert torch.isfinite(h[start:start+8192]).all()
    return h,mean,scale

if __name__=='__main__':register()
