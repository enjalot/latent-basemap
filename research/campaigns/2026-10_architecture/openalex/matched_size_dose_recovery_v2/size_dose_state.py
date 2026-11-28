"""Native optimizer continuation with detached, deep-copied serialized state."""
import hashlib
import json
import torch
from size_dose_common import FROZEN
import native


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return value


def digest(value):
    result = hashlib.sha256()
    def visit(item):
        result.update(type(item).__name__.encode()+b':')
        if isinstance(item, torch.Tensor):
            a = item.detach().cpu().contiguous().numpy()
            result.update(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())
        elif isinstance(item, dict):
            for k in sorted(item, key=repr):
                visit(k); visit(item[k])
        elif isinstance(item, (list, tuple)):
            result.update(str(len(item)).encode()+b':')
            for v in item:
                visit(v)
        else:
            result.update(json.dumps(item, allow_nan=False).encode()+b';')
    visit(value)
    return result.hexdigest()


class TrainingState:
    def __init__(self, saved, binding, own=False):
        # AdamW's CPU step tensors can alias load_state_dict's input. Cloning
        # before loading is required to keep parent and restart witnesses immutable.
        saved = cpu_copy(saved)
        self.binding = binding
        if own:
            assert saved['binding'] == binding
            self.completed = int(saved['completed_total'])
        else:
            assert saved['successful_updates'] == 90000
            self.completed = 90000
        self.model = native.make_model(binding['dimension']).train()
        self.model.load_state_dict(saved['model'])
        self.optimizer = native.optimizer_for(self.model)
        self.optimizer.load_state_dict(saved['optimizer'])
        group, = self.optimizer.param_groups
        assert group['lr'] == .0003 and group['weight_decay'] == .01
        assert sorted(set(float(s['step']) for s in self.optimizer.state.values())) == [float(self.completed)]
        self.scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        self.scaler.load_state_dict(saved['scaler'])
        self.generator = torch.Generator(device='cuda')
        self.generator.set_state(saved['generator'])
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
        self.overflows = int(saved['overflow_retries'])

    def advance(self, vectors, neighbors, count, check):
        for _ in range(count):
            check()
            stats = native.step(self.model, self.optimizer, self.scaler, vectors,
                                native.sample(neighbors, self.generator))
            self.completed += 1
            self.overflows += stats['overflow_retries']
        return stats

    def snapshot(self):
        torch.cuda.synchronize()
        return cpu_copy({'binding': self.binding, 'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(), 'scaler': self.scaler.state_dict(),
            'generator': self.generator.get_state(), 'cpu_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all(), 'completed_total': self.completed,
            'overflow_retries': self.overflows})
