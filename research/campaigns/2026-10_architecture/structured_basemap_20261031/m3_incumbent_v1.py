"""Authentic F0 loader and its original zero-padded4096 FP32 inference path."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .durable_common import checked, read
from .p1_model_assets_v2 import load_exact_state, parent_state_digest


def load(definition, dataset, device='cuda:0'):
    fit = read(checked(definition['fit']))
    registration = read(checked(definition['registration']))
    expected_id = dataset+'-A4000000-w1024-d3-s42'
    if (fit['status'] != 'complete' or fit['scientific_horizon_status'] != 'complete'
        or fit['successful_updates'] != 650874 or fit['actual_n'] != 4000000
        or fit['cell']['id'] != expected_id or not fit['inference_reload_exact']
        or fit['source_roles'] != definition['source_roles']
        or fit['registration'] != definition['registration']
        or registration['roles'][dataset] != definition['source_roles']):
        raise ValueError('F0 original producer identity differs')
    published = fit['inference_models']['650874']
    if any(published[k] != definition['model'][k] for k in ('path','sha256')):
        raise ValueError('F0 exported model identity differs')
    saved = torch.load(checked(definition['model']), map_location='cpu', weights_only=False)
    required = dict(architecture='residual_bottleneck', hidden_dim=1024, input_dim=768,
                    n_components=3, n_layers=3, use_batchnorm=False, use_dropout=False, neck_fraction=.75)
    if any(saved[k] != v for k,v in required.items()):
        raise ValueError('F0 serialized constructor differs')
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    model = ResidualBottleneckMLP(768,1024,3,num_layers=3,neck_fraction=.75)
    load_exact_state(model, saved['model_state_dict'])
    if (sum(p.numel() for p in model.parameters()) != 3546371
        or parent_state_digest(model) != fit['final_state_sha256']):
        raise ValueError('F0 original tensor identity differs')
    return model.to(device=device,dtype=torch.float32).eval()


def project(model, reader):
    # This exact file/hash is bound by the inherited evaluation registration.
    from experiments.universality_capacity_20261029.evaluate import forward
    output = np.empty((len(reader),3),np.float32)
    wrapper = SimpleNamespace(model=model, n_components=3, device=next(model.parameters()).device)
    for first in range(0,len(reader),4096):
        last=min(first+4096,len(reader))
        values=np.array(reader[np.arange(first,last)],np.float32,copy=True)
        output[first:last]=forward(wrapper,values)
    return output
