"""Resume-safe state using unchanged native or learned-logit optimization steps."""
import hashlib
import json
import torch
from affinity_cuda_common import FROZEN
import native
import normalization_objective as objective
from affinity_positive_sampler import sample


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return value


def digest(value):
    """Hash types, shapes and every byte, including optimizer and RNG state."""
    h = hashlib.sha256()
    def visit(item):
        h.update(type(item).__name__.encode()+b':')
        if isinstance(item, torch.Tensor):
            array = item.detach().cpu().contiguous().numpy()
            h.update(str(array.dtype).encode()+str(array.shape).encode()+array.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                visit(key); visit(item[key])
        elif isinstance(item, (tuple, list)):
            h.update(str(len(item)).encode()+b':')
            for part in item:
                visit(part)
        else:
            h.update(json.dumps(item, allow_nan=False).encode()+b';')
    visit(value)
    return h.hexdigest()


class TrainingState:
    def __init__(self, saved, binding, own=False):
        # Optimizer CPU step tensors otherwise alias the caller checkpoint.
        saved = cpu_copy(saved)
        self.binding = binding
        self.recipe = binding['recipe']
        if self.recipe not in ['native', 'learned_logit']:
            raise ValueError('Unregistered qualification objective')
        if own and saved['binding'] != binding:
            raise ValueError('Changed restored binding')
        if not own and saved['completed_total'] != 200000:
            raise ValueError('Expected immutable200K parent')
        self.model = native.make_model(binding['dimension']).train()
        self.optimizer = native.optimizer_for(self.model)
        self.beta = (torch.nn.Parameter(torch.zeros((), device='cuda')) if self.recipe == 'learned_logit'
                     else torch.zeros((), device='cuda'))
        self.model.load_state_dict(saved['model'])
        group = {'params': [self.beta], 'lr': objective.BETA_LR, 'weight_decay': 0.}
        if own and self.recipe == 'learned_logit':
            self.optimizer.add_param_group(group)
        self.optimizer.load_state_dict(saved['optimizer'])
        if not own and self.recipe == 'learned_logit':
            self.optimizer.add_param_group(group)
        if own:
            with torch.no_grad():
                self.beta.copy_(saved['beta'])
        if (self.optimizer.param_groups[0]['lr'] != native.CONFIG['learning_rate']
            or self.optimizer.param_groups[0]['weight_decay'] != native.CONFIG['weight_decay']):
            raise ValueError('Changed inherited optimizer')
        if self.recipe == 'learned_logit' and (self.optimizer.param_groups[1]['lr'] != .001
                                             or self.optimizer.param_groups[1]['weight_decay'] != 0):
            raise ValueError('Changed beta optimizer')
        self.scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        self.scaler.load_state_dict(saved['scaler'])
        self.generator = torch.Generator(device='cuda')
        self.generator.set_state(saved['generator'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        self.completed = int(saved['completed_total'])
        self.overflows = int(saved['overflow_retries'])

    def advance(self, vectors, neighbors, cdf, count, check=lambda: None):
        stats = None
        for _ in range(count):
            check()
            heads, tails, _ = sample(neighbors, cdf, self.generator, self.binding['width'],
                self.binding['weighted'], nonself_noise=self.recipe != 'native')
            if self.recipe == 'native':
                stats = native.step(self.model, self.optimizer, self.scaler, vectors, (heads, tails))
            else:
                stats = objective.step(self.model, self.optimizer, self.scaler, vectors,
                                       (heads, tails), self.beta, self.recipe)
            self.completed += 1
            self.overflows += stats['overflow_retries']
        return stats

    def snapshot(self):
        torch.cuda.synchronize()
        return cpu_copy({'binding': self.binding, 'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(), 'scaler': self.scaler.state_dict(),
            'generator': self.generator.get_state(), 'cpu_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all(), 'completed_total': self.completed,
            'overflow_retries': self.overflows, 'beta': self.beta})
