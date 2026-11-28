"""Original NCE step/sampler with a fresh identity layer and separate Adam counters."""
import torch
from base_state import State as ParentState, cpu_copy, digest
from common import C
from depth import deepen


def attach_depth(model,optimizer):
    old,extra=deepen(model)
    assert [id(p) for p in optimizer.param_groups[0]['params']]==[id(p) for p in old]
    assert len(optimizer.param_groups)==2
    optimizer.add_param_group({'params':extra,'lr':.0003,'weight_decay':.01})
    assert len(optimizer.param_groups)==3
    return old,extra


def counters(optimizer,old,extra,eta,completed):
    def count(p):
        return int(optimizer.state[p]['step']) if 'step' in optimizer.state[p] else 0
    original=[count(p) for p in old]
    added=[count(p) for p in extra]
    assert set(original)=={300000+completed}
    assert set(added)=={completed}
    assert count(eta)==completed
    return {'original_model_step':original[0],'added_layer_step':added[0],
            'normalizer_step':completed,'original_parameter_tensors':len(old),'added_parameter_tensors':len(extra)}


class State(ParentState):
    def __init__(self,saved,bound,own=False):
        if own:
            saved=cpu_copy(saved)
            assert saved['binding']==bound
            parent=torch.load(C/f'dose/constant-{bound["case"]["dimension"]}d/u0300000/checkpoint.pt',
                              map_location='cpu',weights_only=False)
            super().__init__(parent,bound,own=False)
            del parent
        else:
            super().__init__(saved,bound,own=False)
        self.original_parameters,self.added_parameters=attach_depth(self.model,self.optimizer)
        if own:
            self.model.load_state_dict(saved['model'])
            self.optimizer.load_state_dict(saved['optimizer'])
            self.scaler.load_state_dict(saved['scaler'])
            self.generator.set_state(saved['generator'])
            with torch.no_grad():self.eta.copy_(saved['eta'])
            self.completed=int(saved['completed_additional'])
            self.overflows=int(saved['additional_overflows'])
            torch.set_rng_state(saved['cpu_rng'])
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        for group,rate,decay in [(0,.0003,.01),(1,.001,0.),(2,.0003,.01)]:
            assert self.optimizer.param_groups[group]['lr']==rate
            assert self.optimizer.param_groups[group]['weight_decay']==decay
        assert len(self.optimizer.param_groups[1]['params'])==1
        assert self.optimizer.param_groups[1]['params'][0] is self.eta
        assert [id(p) for p in self.optimizer.param_groups[2]['params']]==[id(p) for p in self.added_parameters]
        self.verify_steps()

    def verify_steps(self):
        return counters(self.optimizer,self.original_parameters,self.added_parameters,self.eta,self.completed)
