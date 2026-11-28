"""UNADMITTED P1 hard-routing qualification and exact local-event assets.

Numerical callers require an independently admitted B stage. These helpers do
not select model checkpoints, change memberships to meet loads, or grant a
failed router permission to train a decoder. Native parity/cost remain gates.
"""
from __future__ import annotations

from pathlib import Path
from fractions import Fraction
import time

import numpy as np
import torch

from . import p1_assets as assets, p1_components as components, p1_events as events
from . import p1_features_v1 as features, p1_source_assets_v1 as source_assets
from .durable_common import bind, checked, immutable, now, read


def cache_feature(cache_binding,name):
    producer=read(checked(cache_binding))
    if producer.get('schema')!='p1-training-features-v1' or producer.get('status')!='complete' or producer['policy']!=features.POLICY:
        raise ValueError('Complete exact feature producer required')
    if name not in ('root2','pca32','learned32','learned2') or name not in producer['features']:
        raise ValueError('Undeclared routing feature')
    record=producer['features'][name];binding=record['array']
    value=np.load(checked(binding),mmap_mode='r',allow_pickle=False)
    dimension=2 if name in ('root2','learned2') else 32
    if (value.shape!=(1000000,dimension) or value.dtype!=np.float32 or
        list(value.shape)!=binding['shape'] or str(value.dtype)!=binding['dtype'] or value.nbytes!=binding['logical_bytes']):
        raise ValueError('Exact1M raw feature array required')
    mean=np.asarray(record['mean_fp32'],np.float32);scale=float(record['vector_rms_fp32'])
    if mean.shape!=(dimension,) or not np.isfinite(mean).all() or not np.isfinite(scale) or scale<=1e-8:
        raise ValueError('Invalid actual frozen router normalization')
    return producer,record,value


def initialize_router(cache_binding,name,device):
    features.validate_environment();producer,record,value=cache_feature(cache_binding,name)
    # Seed geometry and trained normalization use the same frozen FP32 state.
    seeds=assets.kmeanspp_no_lloyd(value,np.asarray(record['mean_fp32'],np.float32),
                                 record['vector_rms_fp32'],charts=16,seed=8675309)
    model=components.AffineRouter(value.shape[1],16).to(device)
    model.set_normalization(torch.as_tensor(record['mean_fp32'],device=device,dtype=torch.float32),record['vector_rms_fp32'])
    model.set_centers(torch.as_tensor(seeds['centers'],device=device))
    initialization=dict(cache=cache_binding,feature=name,feature_array=record['array'],
        selected_training_rows=seeds['selected_rows'].tolist(),centers_fp32=seeds['centers'].tolist(),
        zero_distance_fills=seeds['zero_distance_fills'],generator_state=seeds['generator_state'],
        seed=seeds['seed'],generator=seeds['generator'],panel_rows=seeds['panel_rows'],
        initial_state_sha256={key:components.tensor_digest(v) for key,v in model.state_dict().items()})
    return model,initialization


def distribution(value):
    value=np.asarray(value,np.float64)
    if not len(value) or not np.isfinite(value).all():raise ValueError('Finite nonempty distribution required')
    return dict(mean=float(value.mean()),minimum=float(value.min()),maximum=float(value.max()),
                quantiles=dict(zip(('p01','p05','p50','p95','p99'),np.quantile(value,[.01,.05,.5,.95,.99]).tolist())))


@torch.no_grad()
def qualify_router(model,model_binding,cache_binding,feature_name,graph_binding,output):
    """All1M training loads/margins and original directed-edge coverage.

    A completed producer may explicitly fail the hard-load alarm. The caller
    can report that routing result, but local preparation rejects that branch.
    This does not qualify external query/reference loads or serving parity.
    """
    features.validate_environment();checked(model_binding)
    cache,record,value=cache_feature(cache_binding,feature_name)
    graph,data=source_assets.load(graph_binding)
    if graph['rows']!=1000000 or cache['canonical_source_sha256']!=graph['canonical_input_sha256']:
        raise ValueError('Feature and original source-graph populations differ')
    role_record=read(checked(graph['identity']['roles']))['records'][graph['identity']['role_name']]
    if cache['training_role']!=role_record or cache['source_roles']!=graph['identity']['roles']:
        raise ValueError('Feature and original graph role identities differ')
    if (not isinstance(model,components.AffineRouter) or model.charts!=16 or model.training or
        model.affine.in_features!=value.shape[1]):raise ValueError('Exact frozen affineK16 model required')
    device=model.affine.weight.device
    expected_mean=torch.as_tensor(record['mean_fp32'],device=device,dtype=torch.float32)
    if not torch.equal(model.mean,expected_mean) or float(model.vector_rms)!=float(np.float32(record['vector_rms_fp32'])):
        raise ValueError('Router uses a different feature normalization')
    if model.affine.weight.dtype!=torch.float32 or model.affine.bias.dtype!=torch.float32:
        raise ValueError('Actual serialized FP32 router parameters required')
    weight=model.affine.weight.detach().cpu().numpy();bias=model.affine.bias.detach().cpu().numpy()
    if not np.isfinite(weight).all() or not np.isfinite(bias).all():raise ValueError('Nonfinite router state')
    # Each FP32 coordinate has an exact dyadic representation. Test its
    # squared row norm exactly against64, so a floating tolerance cannot
    # silently widen the scientific8/16 norm/Lipschitz contract.
    squared=[sum((Fraction.from_float(float(v))**2 for v in row),Fraction(0)) for row in weight]
    row_norms=np.sqrt(np.square(weight.astype(np.float64)).sum(1))
    constraint_failures=[dict(row=i,squared_norm_exact=str(value),norm_fp64=float(row_norms[i]))
                         for i,value in enumerate(squared) if value>Fraction.from_float(8.0+1e-6)**2]
    bias_failures=np.flatnonzero(np.abs(bias)>8+1e-6).tolist()
    constraint_qualified=not constraint_failures and not bias_failures
    output=features.new_scope(output);started=time.monotonic()
    membership=np.empty(len(value),np.int32);pmax=np.empty(len(value),np.float32);gap=np.empty(len(value),np.float32)
    soft_sum=np.zeros(16,np.float64);entropy_sum=0.
    state_before={key:components.tensor_digest(v) for key,v in model.state_dict().items()}
    for begin in range(0,len(value),features.BATCH):
        end=min(begin+features.BATCH,len(value))
        x=torch.as_tensor(np.array(value[begin:end],copy=True),device=device)
        logits=components.canonical_projection(model,x,batch_size=features.BATCH)
        if logits.shape!=(end-begin,16) or logits.dtype!=torch.float32 or not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('Invalid canonical router logits')
        probabilities=logits.softmax(-1);top=torch.topk(logits,2,dim=-1).values
        membership[begin:end]=logits.argmax(-1).cpu().numpy()
        pmax[begin:end]=probabilities.max(-1).values.cpu().numpy();gap[begin:end]=(top[:,0]-top[:,1]).cpu().numpy()
        soft_sum+=probabilities.double().sum(0).cpu().numpy()
        entropy_sum+=float((-(probabilities*probabilities.clamp_min(torch.finfo(torch.float32).tiny).log()).sum(-1)).double().sum())
    if state_before!={key:components.tensor_digest(v) for key,v in model.state_dict().items()}:
        raise ValueError('Router mutated during hard qualification')
    counts=np.bincount(membership,minlength=16);fractions=counts/len(value)
    load_qualified=bool(np.all(counts>0) and np.all(fractions>=.25/16) and np.all(fractions<=4/16))
    hard_qualified=load_qualified and constraint_qualified
    # Recover original directed source order once; no changed relation search.
    a=np.repeat(np.arange(graph['rows'],dtype=np.int32),np.diff(data['offsets']))
    retained_mass=0.;total_mass=0.;retained_edges=0;chart_mass=np.zeros(16,np.float64)
    for begin in range(0,len(a),1000000):
        end=min(begin+1000000,len(a));left=a[begin:end];right=data['targets'][begin:end]
        weight=data['original_weights'][begin:end];same=membership[left]==membership[right]
        retained_mass+=float(weight[same].sum(dtype=np.float64));total_mass+=float(weight.sum(dtype=np.float64));retained_edges+=int(same.sum())
        chart_mass+=np.bincount(membership[left[same]],weights=weight[same].astype(np.float64),minlength=16)
    if not total_mass>0:raise ValueError('Original graph has no positive mass')
    result=dict(schema='p1-training-router-qualification-v1',status='complete',model=model_binding,
        model_state_sha256=state_before,feature_cache=cache_binding,feature=feature_name,graph=graph_binding,
        rows=len(value),charts=16,hard_route_qualified=hard_qualified,
        training_load_alarm_passed=load_qualified,constraint_qualified=constraint_qualified,
        constraint_failures=constraint_failures,bias_constraint_failure_rows=bias_failures,
        qualification_rule='FP64 projected row norms<=8 with 1e-6 rounding tolerance and absolute biases<=8 with the same tolerance; all16 charts nonempty and every complete-training fraction in[.25/16,4/16]; no quota repair or silent rescaling.',
        counts=counts.tolist(),fractions=fractions.tolist(),empty_charts=int(np.count_nonzero(counts==0)),
        memberships=source_assets.save_array(output/'memberships.npy',membership),
        maximum_probability=distribution(pmax),eta=distribution(1-pmax),top_two_logit_gap=distribution(gap),
        soft_mean=(soft_sum/len(value)).tolist(),mean_entropy=entropy_sum/len(value),
        row_norms_fp64=row_norms.tolist(),biases=bias.tolist(),
        directed_source_edge_coverage=retained_mass/total_mass,retained_mass=retained_mass,
        excluded_mass=total_mass-retained_mass,retained_edges=retained_edges,total_edges=len(a),
        chart_positive_mass=chart_mass.tolist(),
        elapsed_before_receipt_seconds=time.monotonic()-started,completed_utc=now(),
        scope='Training-load alarm and original training-edge coverage only; not canonical source-top15 development coverage, utility, deployment parity or promotion.')
    immutable(output/'complete.json',result)
    return result


def prepare_local(graph_binding,route_binding,output):
    """Prepare exact local positives and complements only for a valid router."""
    route=read(checked(route_binding));graph,data=source_assets.load(graph_binding)
    if (route.get('schema')!='p1-training-router-qualification-v1' or route.get('status')!='complete' or
        route['graph']!=graph_binding or route['rows']!=1000000 or route['charts']!=16 or
        route['hard_route_qualified'] is not True):
        raise ValueError('This exact router did not pass the full training-load alarm')
    membership=np.load(checked(route['memberships']),mmap_mode='r',allow_pickle=False)
    if membership.shape!=(1000000,) or membership.dtype!=np.int32 or np.any((membership<0)|(membership>=16)):
        raise ValueError('Exact top-oneK16 training memberships required')
    counts=np.bincount(membership,minlength=16)
    if counts.tolist()!=route['counts'] or np.any(counts<1000000*.25/16) or np.any(counts>1000000*4/16):
        raise ValueError('Actual membership loads differ from the qualified router')
    output=features.new_scope(output);started=time.monotonic()
    a=np.repeat(np.arange(graph['rows'],dtype=np.int32),np.diff(data['offsets']))
    member=np.arange(16)[None,:]==membership[:,None]
    local=assets.local_incidence_graph(a,data['targets'],data['original_weights'],member)
    if local['retained_original_mass']<=0:raise ValueError('Local objective is undefined at zero retained mass')
    union_a,union_b=assets.bidirectional_positive_union(a,data['targets'],graph['rows'])
    complement=assets.complement_counts(data['families'],union_a,union_b,membership=membership,charts=16)
    del a,union_a,union_b,member
    csr=local['csr'];arrays={key:csr[key] for key in ('offsets','targets','row_cdf','row_mass')}
    arrays.update({key:local[key] for key in ('incidence_rows','incidence_charts','chart_mass')})
    arrays.update({key:complement[key] for key in ('allowed_counts','membership','posting_offsets','posting_rows')})
    bindings={key:source_assets.save_array(output/(key+'.npy'),value) for key,value in arrays.items()}
    result=dict(schema='p1-local-event-assets-v1',status='complete',graph=graph_binding,router=route_binding,
        arrays=bindings,maximum_degree=csr['maximum_degree'],finite_cdf=csr['finite_cdf'],
        retained_original_edges=local['retained_original_edges'],retained_original_mass=local['retained_original_mass'],
        excluded_original_mass=local['excluded_original_mass'],zero_positive_incidences=local['zero_positive_incidences'],
        empty_complement_records=complement['empty_complement_records'],chart_sizes=complement['chart_sizes'].tolist(),
        scope='Exact top-one local law; original graph in both directions still excludes negatives. No source graph search or local-weight clipping.',
        elapsed_before_receipt_seconds=time.monotonic()-started,completed_utc=now())
    immutable(output/'complete.json',result)
    return result


def device_graph(producer,arrays,device):
    values={key:torch.as_tensor(np.array(arrays[key],copy=True),device=device)
            for key in ('offsets','targets','row_cdf','row_mass')}
    return events.CSR(**values,maximum_degree=producer['maximum_degree'])


def original_on_device(graph_binding,device):
    producer,arrays=source_assets.load(graph_binding)
    graph=device_graph(producer,arrays,device)
    families=torch.as_tensor(np.array(arrays['families'],dtype=np.int64),device=device)
    allowed=torch.as_tensor(np.array(arrays['global_allowed_counts'],copy=True),device=device)
    return producer,graph,families,allowed


def event_identity(graph_binding,producer,*,local=None,local_binding=None):
    role=read(checked(producer['identity']['roles']))['records'][producer['identity']['role_name']]
    return dict(positive_graph=graph_binding if local is None else local_binding,
        original_exclusion_graph=graph_binding,ordered_source_rows=role,
        families=producer['arrays']['families'],memberships=None if local is None else local['arrays']['membership'],
        event_implementation=bind(events.__file__),rng_implementation=dict(torch_version=torch.__version__,
            generator='Stage-local Torch device generators; seeds fixed in the bound event implementation; exact accepted packs/checkpoints remain authoritative.'))


def global_stream(graph_binding,device,stage):
    if stage not in ('code','router'):raise ValueError('Only declared global code/router stage')
    producer,graph,families,allowed=original_on_device(graph_binding,device)
    complement=events.Complement(graph,families,allowed)
    return events.Stream(graph,complement,stage,identity=event_identity(graph_binding,producer))


def local_stream(graph_binding,local_binding,device):
    local=read(checked(local_binding))
    if local.get('schema')!='p1-local-event-assets-v1' or local.get('status')!='complete' or local['graph']!=graph_binding:
        raise ValueError('Completed exact local graph producer required')
    producer,original,families,_=original_on_device(graph_binding,device)
    arrays={key:np.load(checked(binding),mmap_mode='r',allow_pickle=False) for key,binding in local['arrays'].items()}
    for key,value in arrays.items():
        binding=local['arrays'][key]
        if list(value.shape)!=binding['shape'] or str(value.dtype)!=binding['dtype'] or value.nbytes!=binding['logical_bytes']:
            raise ValueError('Local event-array schema changed')
    graph=device_graph(local,arrays,device)
    values={key:torch.as_tensor(np.array(arrays[key],copy=True),device=device) for key in
            ('allowed_counts','membership','posting_offsets','posting_rows','incidence_rows','incidence_charts','chart_mass')}
    complement=events.Complement(original,families,values['allowed_counts'],memberships=values['membership'],
        posting_offsets=values['posting_offsets'],posting_rows=values['posting_rows'])
    return events.LocalStream(graph,complement,values['incidence_rows'],values['incidence_charts'],values['chart_mass'],
                              identity=event_identity(graph_binding,producer,local=local,local_binding=local_binding))
