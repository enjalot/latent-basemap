"""UNEXECUTED composition fixtures; supervised post-controls native use only.

Small linear feature producers isolate composition from encoder qualification.
The real completed root/code/PCA/router/head loaders and canonical full-shape
native serving still require their own identities, measurements and checks.
"""
import copy

import numpy as np
import torch

from . import p1_components as components,p1_point_map_v1 as maps
from . import p1_features_v2 as features


def qualify(device):
    features.validate_environment()
    def freeze(model):
        model=model.to(device).eval()
        for parameter in model.parameters():parameter.requires_grad_(False)
        return model
    def linear(dimension):
        model=torch.nn.Linear(768,dimension)
        with torch.no_grad():
            model.weight.zero_();model.bias.zero_()
            for index in range(dimension):model.weight[index,index]=1
        return freeze(model)
    def router(chart,dimension=32):
        model=components.AffineRouter(dimension,16)
        with torch.no_grad():model.affine.weight.zero_();model.affine.bias.zero_();model.affine.bias[chart]=1
        return freeze(model)
    def head(conditioned):
        model=components.LocalDecoder(conditioned,16)
        with torch.no_grad():
            for parameter in model.parameters():parameter.zero_()
            if conditioned:model.embedding.weight[7,0]=1
            else:model.embedding.weight[0,0]=1
            model.first.weight[0,32]=1;model.second.weight[0,0]=1;model.output.weight[0,0]=1
        return freeze(model)
    values=np.zeros((19,768),np.float32)
    values[:,:32]=np.arange(19*32,dtype=np.float32).reshape(19,32)/1024
    root=linear(2);code=linear(32);r0=router(0);r7=router(7)
    simple=maps.PointMap('root2',{'root2':root})
    direct=simple.project(values)
    assert np.array_equal(direct['coordinates'],values[:,:2]) and direct['membership'] is None
    routed=maps.PointMap('root2',{'root2':root,'learned32':code},router=r7,router_feature='learned32')
    out=routed.project(values)
    assert np.array_equal(out['coordinates'],direct['coordinates']) and np.all(out['membership']==7)
    assert np.all(out['routing']['top_two_logit_gap']==1) and np.all(out['routing']['eta']==1-out['routing']['maximum_probability'])
    # Stable lowest chart ID wins a logit tie, including singleton input.
    tied=router(0)
    with torch.no_grad():tied.affine.bias.zero_()
    tied_map=maps.PointMap('root2',{'root2':root,'learned32':code},router=tied,router_feature='learned32')
    assert np.all(tied_map.project(values)['membership']==0)
    constant=head(False);conditioned=head(True)
    def local(decoder,route=None):
        return maps.PointMap('local',{'learned32':code},decoder=decoder,decoder_feature='learned32',
            router=route,router_feature='learned32' if route is not None else None)
    all_coordinates=local(constant).project(values)['coordinates']
    for route in (r0,r7):
        assert np.array_equal(local(constant,route).project(values)['coordinates'],all_coordinates)
    left=local(conditioned,r0).project(values);right=local(conditioned,r7).project(values)
    assert np.all(left['coordinates']==0) and np.all(right['coordinates'][:,0]>0)
    assert np.all(right['coordinates'][:,1]==0)
    # One fixed point maps identically as a singleton, in another order and
    # when repeated; output arrays do not alias the source or each other.
    selected=np.asarray([7,2,7,18,0],np.int64)
    for model in (routed,tied_map,local(constant,r7),local(conditioned,r7)):
        batch=model.project(values);mixed=model.project(values[selected])
        for key in ('coordinates','membership'):
            assert np.array_equal(batch[key][selected],mixed[key])
            assert np.array_equal(model.project(values[7:8])[key][0],batch[key][7])
        assert not np.shares_memory(batch['coordinates'],values)
        batch['coordinates'].fill(-999)
        assert not np.any(model.project(values)['coordinates']==-999)
    axes=np.zeros((768,32),np.float64);axes[:32]=np.eye(32)
    pca=dict(mean=np.zeros(768,np.float64),components=axes)
    projected=maps.PointMap('pca32',{},pca=pca)
    pca['components'].fill(0)
    assert np.array_equal(projected.project(values)['coordinates'],values[:,:32])
    # Nontrivial mixed charts independently expose wrong feature selection,
    # omitted mean/RMS, broadcast chart IDs and normalized decoder inputs.
    mixed=values.copy();mixed[:,0]=np.arange(19,dtype=np.float32)-9;mixed[:,1]=9-np.arange(19,dtype=np.float32)
    mixed_code=linear(32)
    with torch.no_grad():mixed_code.weight[0,0]=2;mixed_code.bias[0]=1
    mixed_axes=np.zeros((768,32),np.float64);mixed_axes[1,0]=1
    for i in range(1,32):mixed_axes[i+1,i]=1
    mixed_mean=np.zeros(768,np.float64);mixed_mean[1]=2
    mixed_pca={'mean':mixed_mean,'components':mixed_axes}
    def mixed_router(mean,rms):
        model=components.AffineRouter(32,16)
        with torch.no_grad():
            model.affine.weight.zero_();model.affine.bias.fill_(-8)
            model.affine.weight[0,0]=1;model.affine.bias[0]=0;model.affine.bias[1]=1.5
            model.mean.zero_();model.mean[0]=mean;model.vector_rms.fill_(rms)
        return freeze(model)
    code_route=mixed_router(3,2);pca_route=mixed_router(-1,4)
    raw_head=head(False);actual_head=head(True)
    with torch.no_grad():
        raw_head.first.weight[0,0]=1;raw_head.embedding.weight.zero_()
        actual_head.first.weight[0,0]=1;actual_head.embedding.weight.zero_();actual_head.embedding.weight[1,0]=1
    expected_code=mixed[:,:32].copy();expected_code[:,0]=2*mixed[:,0]+1
    expected_pca=np.zeros((19,32),np.float32);expected_pca[:,0]=mixed[:,1]-2;expected_pca[:,1:]=mixed[:,2:33]
    expected_code_ids=np.where(np.arange(19)>=12,0,1).astype(np.int32)
    expected_pca_ids=np.where(np.arange(19)<=2,0,1).astype(np.int32)
    def mixed_map(decoder,route_name):
        route={'code':code_route,'pca':pca_route,None:None}[route_name]
        return maps.PointMap('local',{'learned32':mixed_code},pca=mixed_pca if route_name=='pca' else None,
            router=route,router_feature={'code':'learned32','pca':'pca32',None:None}[route_name],
            decoder=decoder,decoder_feature='learned32')
    expected_raw=components.canonical_projection(raw_head,torch.as_tensor(expected_code,device=device),
        torch.zeros(19,device=device,dtype=torch.long)).cpu().numpy()
    for route_name,expected_ids in [('code',expected_code_ids),('pca',expected_pca_ids),(None,None)]:
        model=mixed_map(raw_head,route_name);output=model.project(mixed)
        assert np.array_equal(output['coordinates'],expected_raw)
        assert (output['membership'] is None) if expected_ids is None else np.array_equal(output['membership'],expected_ids)
        assert np.array_equal(model.project(mixed[selected])['coordinates'],expected_raw[selected])
        for row in (0,2,7,12,18):
            one=model.project(mixed[row:row+1]);assert np.array_equal(one['coordinates'][0],expected_raw[row])
            if expected_ids is not None:assert one['membership'][0]==expected_ids[row]
        if expected_ids is not None:
            assert np.array_equal(model.project(mixed[selected])['membership'],expected_ids[selected])
            conditioned_output=mixed_map(actual_head,route_name).project(mixed)
            expected=components.canonical_projection(actual_head,torch.as_tensor(expected_code,device=device),
                torch.as_tensor(expected_ids,device=device,dtype=torch.long)).cpu().numpy()
            assert np.array_equal(conditioned_output['coordinates'],expected)
    pca_head=maps.PointMap('local',{},pca=mixed_pca,router=pca_route,router_feature='pca32',
        decoder=actual_head,decoder_feature='pca32')
    expected=components.canonical_projection(actual_head,torch.as_tensor(expected_pca,device=device),
        torch.as_tensor(expected_pca_ids,device=device,dtype=torch.long)).cpu().numpy()
    assert np.array_equal(pca_head.project(mixed)['coordinates'],expected)
    rejected=0
    def reject(operation):
        nonlocal rejected
        try:operation()
        except (ValueError,TypeError,FloatingPointError):rejected+=1;return
        raise AssertionError('Invalid composed map accepted')
    reject(lambda:maps.PointMap('root2',{'root2':root,'learned32':code}))
    reject(lambda:maps.PointMap('root2',{'root2':root},router=r0))
    reject(lambda:maps.PointMap('root2',{'root2':root},router=r0,router_feature='root2'))
    reject(lambda:maps.PointMap('local',{'learned32':code},decoder=conditioned,decoder_feature='learned32'))
    reject(lambda:maps.PointMap('root2',{'root2':root},decoder=constant,decoder_feature='learned32'))
    reject(lambda:maps.PointMap('pca32',{},pca={'mean':np.zeros(768,np.float32),'components':axes}))
    bad=copy.deepcopy(root).train();reject(lambda:maps.PointMap('root2',{'root2':bad}))
    bad=copy.deepcopy(root);next(bad.parameters()).requires_grad_(True)
    reject(lambda:maps.PointMap('root2',{'root2':bad}))
    bad_router=copy.deepcopy(r0)
    with torch.no_grad():bad_router.vector_rms.zero_()
    reject(lambda:maps.PointMap('root2',{'root2':root,'learned32':code},router=bad_router,router_feature='learned32'))
    reject(lambda:simple.project(values.astype(np.float64)))
    malformed=values.copy();malformed[0,0]=np.nan;reject(lambda:simple.project(malformed))
    reject(lambda:simple.project(values[:0]))
    overflow_router=router(0)
    with torch.no_grad():
        overflow_router.affine.bias.zero_();overflow_router.affine.weight.zero_()
        overflow_router.affine.weight[:,0]=-1;overflow_router.affine.weight[0,0]=1
    overflow_values=np.zeros((1,768),np.float32);overflow_values[0,0]=np.float32(2e38)
    overflow_map=maps.PointMap('root2',{'root2':root,'learned32':code},router=overflow_router,router_feature='learned32')
    reject(lambda:overflow_map.project(overflow_values))
    return dict(status='passed',device=str(device),malformed_cases_rejected=rejected,
        pointwise_singleton_reorder_duplicate_parity=True,constant_head_coordinates_equal_across_views=True,
        conditioned_head_uses_actual_selected_chart=True,lowest_chart_tie=True,output_and_pca_state_owned=True,
        mixed_chart_feature_normalization_and_raw_decoder_oracles=True,finite_logit_gap_overflow_rejected=True,
        scope='Composed numerical law only; no actual learned-map quality, complete producer identity, full-shape serving latency or scientific promotion claim.')
