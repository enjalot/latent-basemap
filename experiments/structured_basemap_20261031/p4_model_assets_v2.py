"""UNINSTALLED P4 exact inherited parent and fixed-state point map.

No discovery, serving index or execution authority. The supervised caller
binds its complete scientific roster and successful producer dependencies.
"""
from __future__ import annotations

import numpy as np
import torch

from .durable_common import checked, read
from . import p4_components_v1 as components
from .p1_model_assets_v2 import load_exact_state, parent_state_digest
from .p1_features_v2 import input_block, validate_environment


BATCH = 4096
CELL = 'monet-A4000000-w1024-d3-s42'
FIT_SHA = '36604bc34c9907cab240ab311c392ec368906e33f31e2334c6d7dbbd1187ee35'
REGISTRATION_SHA = 'd565659dc7bf27b6b0b85080cf26461456d6197d5eccfbe329e8af41fa771e77'
MODEL_SHA = 'be517afe9923e795ed7cebbef636a09af01e6917579d1f54ced1941d49d693d5'


def parent(bindings, *, expected_roles, device):
    """Load only the completed small native3D MONET parent at650874."""
    if bindings['fit']['sha256'] != FIT_SHA or bindings['registration']['sha256'] != REGISTRATION_SHA:
        raise ValueError('Different inherited P4 completion or registration')
    fit = read(checked(bindings['fit']))
    registration = read(checked(bindings['registration']))
    model_binding = bindings['model']
    if model_binding['sha256'] != MODEL_SHA:
        raise ValueError('Different inherited P4 parent model')
    if registration['roles']['monet'] != expected_roles:
        raise ValueError('P4 parent registration/source roles differ')
    cell = fit['cell']; constructor = fit['constructor']
    if (fit['status'] != 'complete' or fit['scientific_horizon_status'] != 'complete'
        or fit['successful_updates'] != 650874 or fit['actual_n'] != 4000000
        or fit['source_roles'] != expected_roles or not fit['inference_reload_exact']
        or fit['registration'] != bindings['registration']
        or cell['id'] != CELL or cell['dataset'] != 'monet' or cell['role'] != 'train_A_4000000'
        or cell['n'] != 4000000 or cell['width'] != 1024 or cell['dimension'] != 3
        or cell['stop_update'] != 650874
        or {k:fit['inference_models']['650874'][k] for k in ('path','sha256')} != model_binding):
        raise ValueError('P4 inherited parent completion/provenance differs')
    # The historical per-cell constructor, not its generic recipe kwargs,
    # is the actual1024-wide architecture. Serialized shape must also agree.
    expected = dict(architecture='residual_bottleneck', hidden_dim=1024,
                    n_components=3, n_layers=3, use_batchnorm=False, use_dropout=False)
    if any(constructor[k] != v for k,v in expected.items()):
        raise ValueError('Actual inherited parent constructor differs')
    if not any(isinstance(c,dict) and c.get('id') == CELL and c == cell
               for c in registration.get('cells', [])):
        raise ValueError('Actual parent cell absent from inherited registration')
    roles = read(checked(expected_roles))
    if cell['training_role_binding'] != roles['records']['train_A_4000000']:
        raise ValueError('Inherited4M exposure role differs')
    saved = torch.load(checked(model_binding), map_location='cpu', weights_only=False)
    if (any(saved[k] != v for k,v in expected.items())
        or saved['input_dim'] != 768 or saved['neck_fraction'] != .75):
        raise ValueError('Serialized native3D constructor differs')
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    native = ResidualBottleneckMLP(768,1024,3,num_layers=3,neck_fraction=.75)
    load_exact_state(native, saved['model_state_dict'])
    if (sum(p.numel() for p in native.parameters()) != 3546371
        or fit['parameter_count'] != 3546371
        or parent_state_digest(native) != fit['final_state_sha256']):
        raise ValueError('Native parent weights/count differ from completed producer')
    model = components.FrozenParent(native.to(device=device, dtype=torch.float32))
    return model, dict(model=model_binding, fit=bindings['fit'],
        registration=bindings['registration'], source_roles=expected_roles,
        inherited_fitting_rows=4000000, successful_updates=650874,
        parent_state_sha256=fit['final_state_sha256'], output_dimension=3,
        scope='Exact inherited parent only; serving parity and runtime still require native qualification.')


def construct(arm, radius):
    if arm in ('warm-JC', 'J', 'C'):
        return components.BottleneckResidual(radius, stop_display=arm=='C', seed=20261030)
    if arm in ('warm-R_HX', 'R_HX'):
        return components.DirectResidual(radius, seed=20261031)
    raise ValueError('Unknown selected P4 arm')


def module_configuration(modules):
    """Current object identities/configuration, independent of retained references."""
    result=[]
    for root_name,root in modules:
        for name,module in root.named_modules():
            scalar=tuple(sorted((k,v) for k,v in vars(module).items()
                if not k.startswith('_') and isinstance(v,(str,bool,int,float,type(None)))))
            result.append((root_name,name,id(module),type(module),scalar))
        for kind,values in [('parameter',root.named_parameters()),('buffer',root.named_buffers())]:
            for name,value in values:
                result.append((root_name,kind,name,id(value),value.dtype,value.device,
                    tuple(value.shape),value.requires_grad,value._version))
    return tuple(result)


class PointMap:
    """Canonical fixed4096-row FP32 serving for parent or one residual.

    The parent and residual use the same padded forward shape. Source/PCA
    preparation belongs to the caller's measured input boundary. No record
    IDs, arrival peers or source neighbors affect coordinates.
    """
    def __init__(self, frozen_parent, residual=None):
        if type(frozen_parent) is not components.FrozenParent:
            raise ValueError('Exact authenticated frozen P4 parent required')
        if residual is not None and type(residual) not in (
                components.BottleneckResidual, components.DirectResidual):
            raise ValueError('Exact selected fixed-state residual required')
        self.parent = frozen_parent; self.residual = residual
        modules = [frozen_parent] + ([] if residual is None else [residual])
        self.device = next(frozen_parent.parameters()).device
        self.versions = []
        self.modules=[('parent',self.parent)]+([] if residual is None else [('residual',self.residual)])
        for module in modules:
            if module.training or any(p.requires_grad for p in module.parameters()):
                raise ValueError('Serving modules must already be frozen/eval')
            for value in list(module.parameters()) + list(module.buffers()):
                if (value.dtype != torch.float32 or value.device != self.device
                    or not bool(torch.isfinite(value).all())):
                    raise ValueError('One-device finite FP32 serving state required')
                self.versions.append((value, value._version))
        self.configuration=module_configuration(self.modules)

    def check_state(self):
        current=[('parent',self.parent)]+([] if self.residual is None else [('residual',self.residual)])
        if module_configuration(current)!=self.configuration or any(value._version != version for value,version in self.versions):
            raise RuntimeError('Frozen P4 serving state was mutated')

    @torch.no_grad()
    def project(self, values, *, state=1, include_code=False):
        validate_environment(); self.check_state(); values=input_block(values)
        if type(state) is not int or state not in (0,1) or type(include_code) is not bool:
            raise ValueError('Only exact registered s0/s1 states and explicit code flag')
        if not len(values):
            raise ValueError('Nonempty canonical source block required')
        if include_code and (state == 0 or self.residual is None):
            raise ValueError('Parent state has no new residual code')
        coordinates=[]; codes=[]
        for start in range(0,len(values),BATCH):
            block=values[start:start+BATCH]; n=len(block)
            padded=torch.zeros((BATCH,768),device=self.device,dtype=torch.float32)
            padded[:n]=torch.as_tensor(block,device=self.device)
            y0,h=self.parent(padded)
            if state == 0 or self.residual is None:
                y=y0
            else:
                y,z,_=self.residual(padded,h,y0,scale=1)
                if include_code:codes.append(z[:n].cpu().numpy().copy())
            coordinates.append(y[:n].cpu().numpy().copy())
        result={'coordinates':np.concatenate(coordinates)}
        if include_code:result['code']=np.concatenate(codes)
        for name,value in result.items():
            if (value.dtype != np.float32 or not np.isfinite(value).all()
                or value.shape != (len(values),3 if name=='coordinates' else 32)):
                raise FloatingPointError('Invalid canonical P4 output '+name)
        self.check_state()
        return result
