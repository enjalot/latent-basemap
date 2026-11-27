"""Explicit rank-window, repulsion and successful-update refresh controls.

The training loop, optimizer and sampler implementation remain unchanged. The
existing checkpoint membership hook advances a successful-update clock. Rank
projection directions use an isolated, ordinal-seeded generator, so their
sequence is identical across support sizes and independent of edge permutations.
Production use requires a separate numerical qualification and registration.
"""
from .common import *


class Tick:
    def __init__(self,model,policy):
        self.model=model;self.policy=policy

    def __bool__(self):return True

    def __contains__(self,attempt):
        model=self.model;policy=self.policy;stats=model._train_stats
        successful=int(stats['positive_lr_optimizer_steps']);horizon=int(model.total_steps_estimate)
        if policy['clock']=='successful_updates' and 0<successful<horizon and successful%policy['refresh_period']==0:
            model._controlled_refresh(model._rank_control_loader,successful)
        stop=policy.get('qualification_stop_updates')
        if stop is not None and successful==stop:model._max_train_steps=int(attempt)
        checkpoint=(successful>0 and (successful%policy['checkpoint_period']==0 or successful==horizon or successful==stop))
        history=stats.setdefault('rank_control_checkpoints',[])
        if checkpoint and (not history or history[-1]['successful_updates']!=successful):
            history.append(dict(successful_updates=successful,attempted_step=int(attempt)))
            return True
        return False


def factory(policy,identity):
    """Import after the caller installs the content-bound UMAP vendor path."""
    from basemap.pumap.parametric_umap.core import ParametricUMAP
    import torch
    assert policy['clock'] in ['legacy','epoch','successful_updates']
    assert policy['refresh_period']>0 and policy['checkpoint_period']>0
    if policy.get('qualification_stop_updates') is not None:
        assert policy.get('qualification_fixture') is True

    class ControlledRankModel(ParametricUMAP):
        def _prepare_edge_list_training(self,*args,**kwargs):
            result=super()._prepare_edge_list_training(*args,**kwargs)
            self._rank_control_loader=result[1]
            return result

        def _controlled_refresh(self,loader,successful):
            stats=self._train_stats
            control=stats.setdefault('rank_sampling_control',dict(identity=identity,policy=policy,refreshes=[]))
            assert control['identity']==identity
            # A qualification stop is a non-numerical observation boundary;
            # the underlying sampling policy must match on a step resume.
            for key in ['clock','refresh_period','rank_seed_base','repulsion_scale']:
                assert control['policy'][key]==policy[key]
            events=control['refreshes']
            if events and events[-1]['successful_updates']==successful:return
            ordinal=len(events);seed=int(policy['rank_seed_base'])+ordinal
            original=loader.gen;original_state=original.get_state().clone()
            generator=torch.Generator(device=self.device);generator.manual_seed(seed)
            witness=torch.Generator(device=self.device);witness.set_state(generator.get_state())
            direction=torch.randn(self.n_components,generator=witness,device=self.device)
            direction=direction/direction.norm().clamp_min(1e-12)
            try:
                loader.gen=generator
                super()._refresh_rank_negatives(loader)
            finally:
                loader.gen=original
            assert torch.equal(original.get_state(),original_state),'Rank refresh advanced the sampler RNG'
            self._rankneg_scale=float(policy['repulsion_scale'])
            events.append(dict(ordinal=ordinal,successful_updates=int(successful),direction_seed=seed,
                direction=direction.cpu().tolist(),rank_window=int(self.rankneg_window),
                repulsion_scale=float(self._rankneg_scale),sampler_rng_unchanged=True))

        def _refresh_rank_negatives(self,loader):
            if policy['clock']=='legacy':return super()._refresh_rank_negatives(loader)
            successful=int(self._train_stats['positive_lr_optimizer_steps'])
            events=self._train_stats.get('rank_sampling_control',{}).get('refreshes',[])
            if policy['clock']=='epoch' or not events:
                if not events:assert successful==0,'Missing controlled rank state on resume'
                self._controlled_refresh(loader,successful)
            # A successful-update policy ignores graph-epoch refresh calls.

        def fit(self,X,*args,**kwargs):
            assert int(kwargs.get('checkpoint_every_epochs',0))==0
            assert kwargs.get('checkpoint_dir'),'A directory is required by the existing clock hook'
            self._card012_identity=identity
            resume=kwargs.get('resume_from')
            if resume:
                state=torch.load(resume,map_location='cpu',weights_only=False)
                assert state['step_checkpoint'] and state['card012_identity']==identity
                if policy['clock']!='legacy':assert state['train_stats']['rank_sampling_control']['identity']==identity
                del state
            self._checkpoint_step_targets=Tick(self,policy)
            result=super().fit(X,*args,**kwargs)
            horizon=int(self.total_steps_estimate);stop=policy.get('qualification_stop_updates')
            expected=horizon if stop is None else int(stop)
            assert self._train_stats['positive_lr_optimizer_steps']==expected
            if policy['clock']=='successful_updates':
                end=expected+1 if expected<horizon else horizon
                expected_refreshes=list(range(0,end,int(policy['refresh_period'])))
                events=self._train_stats['rank_sampling_control']['refreshes']
                assert [v['successful_updates'] for v in events]==expected_refreshes
                assert all(v['rank_window']==self.rankneg_window and v['repulsion_scale']==policy['repulsion_scale'] for v in events)
            del self._rank_control_loader
            self._checkpoint_step_targets=None
            return result
    return ControlledRankModel
