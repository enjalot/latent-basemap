"""UNADMITTED v2 P1/R4 caches with per-feature equal-time preparation records.

No CLI or data discovery. The supervised caller must admit/authenticate every
inherited binding and completed producer before invocation. This helper does
not grant cross-card reuse, select a checkpoint from outcomes or qualify the
numerical placement path. Those decisions precede its use.
"""
from __future__ import annotations

import time

import torch

from . import p1_features_v2 as features,p1_model_assets_v2 as models
from . import p1_source_assets_v1 as source_assets
from .durable_common import bind,checked,immutable,now,read


def prepare(source,source_identity,registration,graph_binding,code_stage_binding,
            code_registration,code_exports,*,purpose,update,device,output,
            root_model=None,root_fit=None,pca=None):
    """Cache final P1 features, or the fresh paired R4 half/full code state."""
    started=time.monotonic();features.validate_environment()
    if purpose=='p1_full':
        if set(code_exports)!={'learned32'} or update!=81920 or any(value is None for value in (root_model,root_fit,pca)):
            raise ValueError('InitialP1 needs final learned32, the exact root and training PCA')
    elif purpose=='r4_codes':
        if set(code_exports)!={'learned2','learned32'} or type(update) is not int or update not in (40960,81920) or any(value is not None for value in (root_model,root_fit,pca)):
            raise ValueError('This R4 integration supports only fresh paired half/full codes without PCA/root refitting')
    else:raise ValueError('Only initialP1 or fresh pairedR4 cache preparation')
    scientific=read(checked(registration))
    if (scientific.get('status')!='registered' or scientific.get('p1_source_identity')!=source_identity or
        scientific.get('p1_feature_policy')!=features.POLICY):
        raise ValueError('Consumer source/feature policy differs from its scientific registration')
    graph,arrays=source_assets.load(graph_binding);del arrays
    if graph['identity']!=source_identity:raise ValueError('Consumer graph differs from the registered source')
    role,_,_=source_assets.authenticate(source,source_identity)
    training_role=source.roles['records'][source_identity['role_name']]
    loaded={};provenance={};model_preparation_seconds={}
    for arm,binding in code_exports.items():
        if torch.device(device).type=='cuda':torch.cuda.synchronize(device)
        arm_started=time.monotonic()
        dimension=2 if arm=='learned2' else 32
        model,record=models.stage_model(binding,code_stage_binding,registration=code_registration,
            constructor=dict(kind='p1_code',dimension=dimension,seed=1729),arm=arm,update=update,device=device)
        identity=record['identity']
        if (identity['source_graph']!=graph_binding or identity['source_role']!=training_role or
            identity['families']!=graph['arrays']['families']):
            raise ValueError('Producing code graph/ordered role/families differ from the cache source')
        loaded[arm]=model;provenance[arm]=record
        if torch.device(device).type=='cuda':torch.cuda.synchronize(device)
        model_preparation_seconds[arm]=time.monotonic()-arm_started
    bindings=dict(code_exports);producers=dict(graph=graph_binding,code_stage=code_stage_binding)
    if purpose=='p1_full':
        loaded['root2'],provenance['root2']=models.root2(root_model,root_fit,expected_roles=source_identity['roles'],device=device)
        bindings['root2']=root_model;producers.update(root_fit=root_fit,pca=pca)
    # Output creation follows the exact scientific/producer checks above.
    output=features.new_scope(output)
    cache_started=time.monotonic()
    result=features.training_cache(role,training_role,registration,output/'features',pca=pca,
        models=loaded,model_bindings=bindings,expected_input_sha256=graph['canonical_input_sha256'],
        producer_bindings=producers,purpose=purpose)
    cache_ended=time.monotonic()
    cache_receipt_seconds=cache_ended-cache_started-result['timings']['function_seconds_before_receipt']
    common_outer=cache_started-started-sum(model_preparation_seconds.values())
    if min(cache_receipt_seconds,common_outer)<0:raise AssertionError('Cache timing intervals overlap')
    receipt=dict(schema='p1-training-cache-stage-v1',status='complete',scientific_registration=registration,
        purpose=purpose,code_successful_updates=update,cache=bind(output/'features/complete.json'),
        source_identity=source_identity,graph=graph_binding,models=provenance,
        timings=dict(model_preparation_seconds=model_preparation_seconds,shared_outer_preparation_seconds=common_outer,
            cache_call_seconds=cache_ended-cache_started,shared_cache_receipt_seconds=cache_receipt_seconds,
            own_code_cache_pipeline_seconds={arm:common_outer+model_preparation_seconds[arm]+cache_receipt_seconds+
                result['timings']['own_feature_pipeline_seconds'][arm] for arm in code_exports},
            policy='Own authenticated code loading/reconstruction/placement plus its measured projection/normalization; shared source/cache preparation and receipt are attributed fully. Other code-arm loading and feature work excluded. Parent/PCA preparation appears only on initialP1; it is absent from freshR4 code caches. Caller must add the supervised stage wrapper/authentication/closure and prior code preparation/training exactly once.'),
        elapsed_before_receipt_seconds=time.monotonic()-started,completed_utc=now(),
        root_cached_here=purpose=='p1_full',cached_root_fitting_rows=4000000 if purpose=='p1_full' else 0,
        inherited_system_parent_fitting_rows=4000000,
        system_parent_obligation=dict(model=models.PARENT_MODEL,fit=models.PARENT_FIT,
            status='authenticated_and_cached_here' if purpose=='p1_full' else 'required_system_parent_not_loaded_by_this_code_cache'),
        scope='Training-only raw FP32 feature cache. Separate completed terminal producer checks, native parity, shared-cost attribution, canonical serving and development scoring remain caller prerequisites/obligations.')
    immutable(output/'complete.json',receipt)
    return receipt
