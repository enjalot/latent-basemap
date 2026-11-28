"""UNADMITTED fixed-shape pointwise P1/R4 map composition.

No lookup, neighbor search, training, dataset or artifact discovery. The caller
authenticates exact completed model producers, scientific map/role rosters and
training normalization before constructing this object. This primitive does
not decide which map or checkpoint is scientifically permitted.
"""
import numpy as np
import torch

from . import p1_components as components,p1_features_v2 as features


DIMENSIONS={'root2':2,'learned2':2,'learned32':32,'pca32':32}


class PointMap:
    def __init__(self,coordinate_feature,models,*,pca=None,router=None,router_feature=None,
                 decoder=None,decoder_feature=None):
        if coordinate_feature not in (*DIMENSIONS,'local'):
            raise ValueError('Unknown explicit coordinate feature')
        if (router is None)!=(router_feature is None):
            raise ValueError('Router and its raw feature must be declared together')
        if router_feature is not None and router_feature not in DIMENSIONS:
            raise ValueError('Unknown pointwise routing feature')
        if (coordinate_feature=='local')!=(decoder is not None) or (decoder is None)!=(decoder_feature is None):
            raise ValueError('Local coordinate map requires exactly one declared decoder/feature')
        if decoder is not None:
            if not isinstance(decoder,components.LocalDecoder) or decoder.charts!=16 or decoder_feature not in ('pca32','learned32'):
                raise ValueError('Exact K16 local decoder with raw32D features required')
            if decoder.conditioned and router is None:
                raise ValueError('Conditioned decoder requires actual point-selected chart IDs')
        if router is not None and (not isinstance(router,components.AffineRouter) or
            router.charts!=16 or router.affine.in_features!=DIMENSIONS[router_feature]):
            raise ValueError('Exact matching K16 affine router required')
        required={name for name in (coordinate_feature,router_feature,decoder_feature) if name in DIMENSIONS}
        if set(models)!=required-{'pca32'} or (pca is not None)!=('pca32' in required):
            raise ValueError('Exact required feature model/PCA roster; no hidden branches')
        self.models=dict(models);self.coordinate_feature=coordinate_feature
        self.router=router;self.router_feature=router_feature
        self.decoder=decoder;self.decoder_feature=decoder_feature
        self.required=required;self.pca=None
        if pca is not None:
            if not isinstance(pca,dict) or set(pca)!={'mean','components'}:
                raise ValueError('Frozen training PCA mean and components required')
            mean=np.asarray(pca['mean']);axes=np.asarray(pca['components'])
            if mean.dtype!=np.float64 or axes.dtype!=np.float64 or mean.shape!=(768,) or axes.shape!=(768,32):
                raise ValueError('Exact FP64 768-to32 PCA shape/dtype required')
            if not np.isfinite(mean).all() or not np.isfinite(axes).all():raise ValueError('Invalid PCA state')
            self.pca={'mean':mean.copy(),'components':axes.copy()}
            for value in self.pca.values():value.flags.writeable=False
        modules=[*self.models.values(),*([router] if router is not None else []),*([decoder] if decoder is not None else [])]
        devices=set()
        for model in modules:
            parameters=list(model.parameters())
            if not parameters or model.training or any(p.dtype!=torch.float32 or p.requires_grad for p in parameters):
                raise ValueError('Authenticated frozen evaluation-mode FP32 models required')
            devices.update(str(p.device) for p in parameters)
            for value in model.state_dict().values():
                if value.dtype!=torch.float32 or not bool(torch.isfinite(value).all()):
                    raise ValueError('Exact finite FP32 model state required')
                devices.add(str(value.device))
        if len(devices)>1:raise ValueError('One native device for the complete composed point map')
        self.device=next(iter(devices),'cpu')
        if router is not None and (not bool(torch.isfinite(router.mean).all()) or
            not torch.isfinite(router.vector_rms).item() or float(router.vector_rms)<=1e-8):
            raise ValueError('Finite nondegenerate frozen training normalization required')

    @torch.no_grad()
    def project(self,values):
        values=features.input_block(values);features.validate_environment()
        raw={}
        for name in sorted(self.required):
            if name=='pca32':raw[name]=features.pca_block(values,**self.pca)
            else:raw[name]=features.model_block(self.models[name],values,DIMENSIONS[name])
        membership=None;diagnostics=None
        if self.router is not None:
            data=torch.as_tensor(raw[self.router_feature],device=self.device)
            logits=components.canonical_projection(self.router,data,batch_size=features.BATCH)
            if logits.shape!=(len(values),16) or logits.dtype!=torch.float32 or not bool(torch.isfinite(logits).all()):
                raise FloatingPointError('Invalid composed router logits')
            probabilities=logits.softmax(-1);top=torch.topk(logits,2,dim=-1).values
            membership=np.array(logits.argmax(-1).cpu().numpy(),dtype=np.int32,copy=True)
            pmax=np.array(probabilities.max(-1).values.cpu().numpy(),copy=True)
            diagnostics=dict(maximum_probability=pmax,eta=np.array(1-pmax,copy=True),
                top_two_logit_gap=np.array((top[:,0]-top[:,1]).cpu().numpy(),copy=True),
                entropy=np.array((-(probabilities*probabilities.clamp_min(torch.finfo(torch.float32).tiny).log()).sum(-1)).cpu().numpy(),copy=True))
            if any(value.shape!=(len(values),) or value.dtype!=np.float32 or not np.isfinite(value).all()
                   for value in diagnostics.values()):
                raise FloatingPointError('Nonfinite or malformed FP32 routing diagnostics')
        if self.decoder is None:
            coordinates=raw[self.coordinate_feature].copy()
        else:
            # H4 always receives the one constant ID; its coordinates cannot
            # inherit which window is selected for downstream eligibility.
            ids=membership if self.decoder.conditioned else np.zeros(len(values),np.int64)
            data=torch.as_tensor(raw[self.decoder_feature],device=self.device)
            chart=torch.as_tensor(ids,device=self.device,dtype=torch.long)
            projected=components.canonical_projection(self.decoder,data,chart,batch_size=features.BATCH)
            coordinates=np.array(projected.cpu().numpy(),copy=True)
        dimension=2 if self.coordinate_feature=='local' else DIMENSIONS[self.coordinate_feature]
        if coordinates.dtype!=np.float32 or coordinates.shape!=(len(values),dimension) or not np.isfinite(coordinates).all():
            raise FloatingPointError('Invalid pointwise coordinates')
        return dict(coordinates=coordinates,membership=membership,routing=diagnostics)
