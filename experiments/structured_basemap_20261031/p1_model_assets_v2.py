"""UNADMITTED P1 inference reconstruction v2 with exact producer provenance.

Successor adds exported initial code/head states and the fixed1024-step router
grid required by R4 equal-time diagnostics. It does not choose a state, load
partial producers, admit historical reuse or weaken tensor/provenance checks.

No discovery, automatic checkpoint choice or standalone execution. The
supervised caller authenticates inherited inputs/completed B dependencies
before calling these numerical loaders, then rechecks them after use. Runtime
reload/serving equivalence remains a separately measured qualification.
"""
from __future__ import annotations

import hashlib

import torch

from . import p1_components as components
from .durable_common import checked, read


PARENT_FIT={'path':'/data/latent-basemap/sandbox/universality-capacity-20261028/fits/openalex-A4000000-w1024-d2-s42/fit.json',
    'sha256':'9b5537366c92ce0e03e6100d721d607341606f414a6d2b22b4ffcb3443298d2d'}
PARENT_MODEL={'path':'/data/latent-basemap/sandbox/universality-capacity-20261028/fits/openalex-A4000000-w1024-d2-s42/model-u650874.pt',
    'sha256':'954727136aea0e689653f389b084ff332e6726b86ebd28984af6e07a208ad7c0'}
PARENT_REGISTRATION={'path':'/data2/latent-basemap-research/universality-capacity-20261028/registrations/U2-capacity-support-v1.json',
    'sha256':'78ec53ee7c9e25126e34bf4d02f6f9780d166fffeda81f5805e108f2a1f7ddb0'}


def file_binding(value):
    return {key:value[key] for key in ('path','sha256')}


def freeze_model(model,device):
    for value in model.state_dict().values():
        if value.dtype!=torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError('Exact finite FP32 inference state required')
    model=model.to(device=device,dtype=torch.float32).eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    return model


def load_exact_state(model,state):
    """Check serialized tensors before load_state_dict can cast them."""
    expected=model.state_dict()
    if not isinstance(state,dict) or set(state)!=set(expected):
        raise ValueError('Serialized model state keys differ from the exact constructor')
    for name,value in state.items():
        if (not isinstance(value,torch.Tensor) or value.dtype!=torch.float32 or
            value.shape!=expected[name].shape or value.layout!=torch.strided or not bool(torch.isfinite(value).all())):
            raise ValueError('Serialized model tensor is not exact finite FP32 with its required shape: '+name)
    model.load_state_dict(state,strict=True)
    if any(not torch.equal(value.detach().cpu(),state[name].detach().cpu()) for name,value in model.state_dict().items()):
        raise ValueError('Model reconstruction changed serialized values')


def parent_state_digest(model):
    """Exact inherited dose_fit.model_state_sha policy, without its imports."""
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def root2(model_binding,fit_binding,*,expected_roles,device):
    """The completed OpenAlex A4M width1024 2D parent at650874 only."""
    if model_binding!=PARENT_MODEL or fit_binding!=PARENT_FIT:raise ValueError('The one frozen inherited parent is required')
    fit=read(checked(fit_binding));cell=fit['cell'];constructor=fit['constructor']
    if fit['registration']!=PARENT_REGISTRATION:raise ValueError('Inherited producer registration differs')
    registration=read(checked(PARENT_REGISTRATION));construction=registration['construction']
    if (construction['neck_fraction']!=.75 or construction['fit_seed']!=42 or construction['input_dimension']!=768 or
        construction['output_dimension']!=2 or construction['layers']!=3 or
        registration['roles']['openalex']!=expected_roles or cell not in registration['cells']):
        raise ValueError('Authenticated inherited construction/cell/roles differ')
    if (fit.get('status')!='complete' or fit['scientific_horizon_status']!='complete' or
        fit['successful_updates']!=650874 or fit['actual_n']!=4000000 or
        cell['dataset']!='openalex' or cell['n']!=4000000 or cell['width']!=1024 or
        cell['id']!='openalex-A4000000-w1024-d2-s42' or
        fit['source_roles']!=expected_roles or fit['inference_reload_exact'] is not True or
        file_binding(fit['inference_models']['650874'])!=model_binding):
        raise ValueError('Exact completed A4M small2D parent provenance differs')
    expected=dict(architecture='residual_bottleneck',hidden_dim=1024,n_components=2,n_layers=3,
                  neck_fraction=.75,use_batchnorm=False,use_dropout=False)
    # This exact historical fit omitted neck_fraction from constructor; its
    # immutable scientific construction explicitly supplied the .75 default.
    if any((constructor.get(key,construction['neck_fraction']) if key=='neck_fraction' else constructor[key])!=value
           for key,value in expected.items()):
        raise ValueError('Inherited parent constructor differs')
    # Only an already hash-authenticated trusted campaign artifact is loaded.
    saved=torch.load(checked(model_binding),map_location='cpu',weights_only=False)
    if any(saved[key]!=value for key,value in expected.items()) or saved['input_dim']!=768:
        raise ValueError('Serialized parent constructor differs from its fit')
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    model=ResidualBottleneckMLP(768,1024,2,num_layers=3,neck_fraction=.75)
    load_exact_state(model,saved['model_state_dict'])
    if sum(value.numel() for value in model.parameters())!=3545346 or fit['parameter_count']!=3545346:
        raise ValueError('Inherited parent parameter count differs')
    if parent_state_digest(model)!=fit['final_state_sha256']:
        raise ValueError('Reconstructed parent state differs from complete fit')
    model=freeze_model(model,device)
    return model,dict(model=model_binding,fit=fit_binding,source_roles=expected_roles,
        inherited_fitting_rows=4000000,successful_updates=650874,output_dimension=2,
        parent_state_sha256=fit['final_state_sha256'],
        scope='Exact frozen inherited parent; its4M fitting exposure is additional to new1M code/router/head fitting. Native FP32 placement parity and costs remain required.')


def construct_stage_model(constructor):
    kind=constructor.get('kind')
    if kind=='p1_code':
        if set(constructor)!={'kind','dimension','seed'} or constructor['seed']!=1729 or type(constructor['dimension']) is not int or constructor['dimension'] not in (2,32):
            raise ValueError('Exact coupled learned2/32 constructor required')
        return components.Code(constructor['dimension'],seed=1729),'code'
    if kind=='p1_affine_router':
        if set(constructor)!={'kind','dimension','charts','feature'} or constructor['charts']!=16:
            raise ValueError('Exact K16 affine router constructor required')
        feature=constructor['feature'];dimension=constructor['dimension']
        if feature not in ('root2','pca32','learned2','learned32') or type(dimension) is not int or dimension!=(2 if feature in ('root2','learned2') else 32):
            raise ValueError('Router feature/dimension differs')
        return components.AffineRouter(dimension,16),'router'
    if kind=='p1_local_decoder':
        if set(constructor)!={'kind','conditioned','charts'} or type(constructor['conditioned']) is not bool or constructor['charts']!=16:
            raise ValueError('Exact actual-ID or single-constant K16 decoder required')
        return components.LocalDecoder(constructor['conditioned'],16),'local'
    raise ValueError('Unregistered P1 stage constructor')


def stage_model(model_binding,stage_binding,*,registration,constructor,arm,update,device):
    """Reconstruct an explicitly requested initial/half/full or router-grid production state.

    The complete terminal producer task receipt must be joined separately by
    the supervised context. A merely visible JSON/model pair is insufficient.
    Cross-card reuse requires the exact producing scientific registration in
    the consumer's prospective dependency roster; this function does not
    decide scientific compatibility or shared-cost allocation.
    """
    kind=constructor.get('kind')
    permitted=(type(update) is int and (
        (kind=='p1_affine_router' and 0<=update<=81920 and update%1024==0) or
        (kind in ('p1_code','p1_local_decoder') and update in (0,40960,81920))))
    if not permitted:
        raise ValueError('Only declared initial/half/full code/head or0:1024:81920 router production states')
    stage=read(checked(stage_binding))
    if (stage.get('schema')!='p1-supervised-stage-v1' or stage.get('status')!='complete' or
        stage['mode']!='production' or stage['card_registration']!=registration):
        raise ValueError('Completed exact production stage required')
    scientific=read(checked(registration));request=read(checked(stage['request']))
    if (scientific.get('status')!='registered' or request.get('schema')!='structured-architecture-stage-v1' or
        request.get('status')!='registered' or request['phase']!='B' or request['kind']!='production' or
        request['card_registration']!=registration or request['operation']!=stage['operation'] or
        request['output']!=stage_binding['path']):
        raise ValueError('Producer scientific registration/request does not join the exact completed stage')
    result=stage['result']
    if result['status']!='complete' or result['fit']['status']!='complete' or result['fit']['successful_updates']!=81920:
        raise ValueError('A partial fit cannot supply this completed-stage consumer')
    matches=[value for value in result['models'].values() if value==model_binding]
    if len(matches)!=1:raise ValueError('Requested model is not a unique producer output')
    saved=torch.load(checked(model_binding),map_location='cpu',weights_only=False)
    if (saved.get('schema')!='p1-stage-inference-v1' or saved['mode']!='production' or
        saved['constructor']!=constructor or saved['arm']!=arm or saved['successful_updates']!=update or
        saved['identity']!=result['identity'] or saved['identity']['scientific_registration']!=registration or
        saved['identity']['stage_registration']!=stage['request']):
        raise ValueError('Export does not join the declared stage/arm/update/scientific identity')
    history=[value for value in result['fit']['history'] if value['successful_updates']==update]
    if len(history)!=1 or any(saved[key]!=history[0][key] for key in ('event_hash_chain','accepted_tape_sha256')):
        raise ValueError('Export event boundary differs from the selected production history')
    if update==81920 and any(saved[key]!=result['fit'][key] for key in ('event_hash_chain','accepted_tape_sha256')):
        raise ValueError('Full export event boundary differs from the completed fit')
    model,kind=construct_stage_model(constructor)
    if saved['stage']!=kind or stage['operation']!=kind+'_fit':raise ValueError('Constructor and stage kind differ')
    load_exact_state(model,saved['model'])
    if kind=='router' and float(model.vector_rms)<=1e-8:
        raise ValueError('Serialized router normalization RMS is invalid')
    model=freeze_model(model,device)
    return model,dict(model=model_binding,completed_stage=stage_binding,registration=registration,
        constructor=constructor,arm=arm,successful_updates=update,identity=saved['identity'],
        state_sha256={key:components.tensor_digest(value) for key,value in model.state_dict().items()},
        scope='Exact requested reconstruction only; provenance compatibility, native reload/output parity, routing constraints and full serving cost require their separate registered checks.')
