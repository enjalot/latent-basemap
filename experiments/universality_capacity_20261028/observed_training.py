"""Non-numerical training observation, genuine checkpoints and exposure counts."""
from .common import *
from . import rank_core
import numpy as np
import time


def clean(value):
    import torch
    if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [clean(v) for v in value]
    return value


def export_model(model,path):
    # The core inference serializer checks this lifecycle flag. During a
    # checkpoint the weights are valid, although the full horizon is unfinished.
    fitted=model.is_fitted
    try:
        model.is_fitted=True;model.save(str(path))
    finally:model.is_fitted=fitted


class Observer:
    def __init__(self,model,base,config):self.model,self.base,self.config=model,base,config
    def __bool__(self):return True
    def __contains__(self,attempt):
        import torch
        m=self.model;s=m._train_stats;loader=m._rank_control_loader;u=int(s['positive_lr_optimizer_steps'])
        last=int(s.get('uc_last_counted_update',0))
        if u>last:
            assert u==last+1,('exposure_clock_gap',u,last)
            a,b=loader._last_all_src,loader._last_all_dst;npairs=len(a)-loader.num_neg
            if 'uc_exposure' not in s:
                s['uc_exposure']={name:torch.zeros(loader.n_nodes,dtype=torch.int64,device=m.device) for name in ['positive_anchor','positive_target','negative_anchor','negative_target']}
            ones=torch.ones(len(a),dtype=torch.int64,device=m.device)
            for name,ids in [('positive_anchor',a[:npairs]),('positive_target',b[:npairs]),('negative_anchor',a[npairs:]),('negative_target',b[npairs:])]:
                s['uc_exposure'][name].index_add_(0,ids,ones[:len(ids)])
            s['uc_positive_pair_events']=s.get('uc_positive_pair_events',0)+npairs
            s['uc_negative_pair_events']=s.get('uc_negative_pair_events',0)+loader.num_neg
            s['uc_last_counted_update']=u
            if u%4096==0:
                # Fixed sampling of actual negative pairs, with rank orders from
                # the current successful-update refresh interval.
                ra=loader._rank_of_node[a[npairs:npairs+128]];rb=loader._rank_of_node[b[npairs:npairs+128]]
                d=(ra-rb).abs().detach().cpu().numpy()
                s.setdefault('uc_negative_rank_samples',[]).append(dict(update=u,rank_difference_quantiles=np.quantile(d,[0,.1,.5,.9,1]).tolist(),sample_pairs=len(d)))
        checkpoint=attempt in self.base
        target=u in self.config.get('curve_updates',[]) and u not in s.get('uc_curves_done',[])
        if target:
            callback=self.config.get('curve_callback')
            if callback:callback(m,u)
            s.setdefault('uc_curves_done',[]).append(u)
            checkpoint=True
        stop_requested=getattr(m,'_uc_stop_requested',False)
        if stop_requested:
            m._max_train_steps=int(attempt);checkpoint=True;s['uc_safe_stop_requested']=True
        if checkpoint:
            folder=Path(self.config['checkpoint_dir']);files=sorted(folder.glob('ckpt-step*.pt'),key=lambda p:int(p.stem.split('step')[1]))
            for p in files[:-1]:
                record=dict(**bind(p),bytes=p.stat().st_size,reason='Supersededrollingresumecheckpoint;lastcompletecheckpointretainedbeforewritingnext.')
                s.setdefault('uc_retired_checkpoints',[]).append(record);p.unlink()
            if u in self.config.get('export_updates',[]):
                p=Path(self.config['model_dir'])/f'model-u{u}.pt'
                if not p.exists():export_model(m,p)
            write(Path(self.config['model_dir'])/'live.json',dict(status='running',successful_updates=u,attempt=int(attempt),positive_pair_events=s.get('uc_positive_pair_events'),negative_pair_events=s.get('uc_negative_pair_events'),curve_updates=s.get('uc_curves_done',[]),updated_utc=now()))
        return checkpoint


def factory(policy,identity,observation):
    Base=rank_core.factory(policy,identity)
    class Observed(Base):
        @property
        def _checkpoint_step_targets(self):return getattr(self,'_uc_observer',None)
        @_checkpoint_step_targets.setter
        def _checkpoint_step_targets(self,value):
            self._uc_observer=Observer(self,value,observation) if value is not None else None
        def _prepare_edge_list_training(self,*args,**kwargs):
            result=super()._prepare_edge_list_training(*args,**kwargs)
            assert result[1].__class__.__name__=='DeviceEdgeSampler','Observationqualifiedonlyforthedevicesampler'
            result[1]._stash_ids=True
            return result
    return Observed


def load_truth(folder):
    folder=Path(folder);value=read(folder/'truth.json')
    for filename,key in [('offsets.i64.npy','offsets'),('ids.i64.npy','ids'),('weights.f64.npy','weights'),('eligible-counts.i64.npy','eligible_counts'),('source-cutoff.f32.npy','cutoff')]:
        assert sha(folder/filename)==value['files_sha256'][filename]
        value[key]=np.load(folder/filename)
    return value


class CurveEvaluator:
    def __init__(self,panels_path,out):
        self.path=Path(panels_path);self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.panels={}
        for name,v in read(self.path)['panels'].items():
            self.panels[name]=dict(x=np.load(checked(v['vectors'])),ids=np.load(checked(v['ids'])),relations=dict(np.load(checked(v['relations']))),truth=load_truth(v['truth_directory']))
    def __call__(self,model,u):
        import torch
        from experiments.benchmark_20261019 import metrics,map_rank_tree
        started=time.monotonic();rng=torch.get_rng_state().clone();cuda=[v.clone() for v in torch.cuda.get_rng_state_all()]
        train=model.model.training;model.model.eval();summary={}
        for name,p in self.panels.items():
            z=[]
            with torch.inference_mode():
                for begin in range(0,len(p['x']),4096):
                    z.append(model.model(torch.from_numpy(p['x'][begin:begin+4096]).to(model.device)).float().cpu().numpy())
            z=np.concatenate(z);ids=p['ids'];truth=p['truth'];rels=p['relations']
            ranks=map_rank_tree.exact_map_rank_tree(z[:256],z,ids[:256],ids,truth)
            result=metrics.score_exact(z[:256],z,ids[:256],ids,truth,rank_result=ranks,scaled_fractions=(.0001,.001,.01),query_source=p['x'][:256],reference_source=p['x'],source_metric='cosine')
            d2=np.sum((z[rels['positive_queries']].astype(np.float64)-z[rels['positive_positions']].astype(np.float64))**2,axis=1)
            qs=1/(1+float(model.a)*d2**float(model.b));pl=np.bincount(rels['positive_queries'],weights=-np.log(np.clip(qs,1e-12,1))*rels['positive_weights'],minlength=256)/15
            neg2=np.sum((z[:256,None,:].astype(np.float64)-z[rels['negative_positions']].astype(np.float64))**2,axis=2)
            nq=1/(1+float(model.a)*neg2**float(model.b));nl=-np.log(np.clip(1-nq,1e-12,1)).mean(1)
            result['positive_relation_error']=pl;result['negative_relation_error']=nl;result['relation_error']=(pl+nl)/2;result['coordinates']=z
            arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)}
            path=self.out/f'u{u}-{name}.npz';np.savez_compressed(path,**arrays)
            summary[name]=dict(per_query=bind(path),mean_relation_error=float(result['relation_error'].mean()),mean_positive_error=float(pl.mean()),mean_negative_error=float(nl.mean()),mean_recall=result['recall'].mean(0).tolist(),budgets=result['budgets'].tolist(),zero_recovery=(result['recall']==0).mean(0).tolist())
        model.model.train(train);assert torch.equal(rng,torch.get_rng_state());assert all(torch.equal(a,b) for a,b in zip(cuda,torch.cuda.get_rng_state_all()))
        s=model._train_stats;exposure={}
        for name,counts in s.get('uc_exposure',{}).items():
            values=counts.detach().cpu().numpy();exposure[name]=dict(distinct_rows=int(np.count_nonzero(values)),events=int(values.sum()),count_quantiles=np.quantile(values,[0,.1,.5,.9,.99,1]).tolist())
        gradient_norm=float(torch.sqrt(sum((p.grad.detach().float()**2).sum() for p in model.model.parameters() if p.grad is not None)))
        immutable(self.out/f'u{u}.json',dict(status='complete',successful_updates=u,panels=summary,exposure=exposure,gradient_norm_after_clipping=gradient_norm,rng_preserved=True,elapsed_seconds=time.monotonic()-started,completed_utc=now()))
