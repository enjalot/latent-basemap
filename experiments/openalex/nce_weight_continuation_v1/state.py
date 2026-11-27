"""Native parent weights/optimizer with a new learned normalizer and qualified NCE loss."""
import hashlib
import json
import torch
import native
from common import N, POS, POOL
from schedule import loss_m
from objective import nce_loss
from affinity_positive_sampler import rank_from_uniform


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
    h = hashlib.sha256()
    def visit(item):
        h.update(type(item).__name__.encode() + b':')
        if isinstance(item, torch.Tensor):
            a = item.detach().cpu().contiguous().numpy()
            h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
        elif isinstance(item, dict):
            for k in sorted(item, key=repr):
                visit(k)
                visit(item[k])
        elif isinstance(item, (tuple, list)):
            h.update(str(len(item)).encode() + b':')
            for v in item:
                visit(v)
        else:
            h.update(json.dumps(item, allow_nan=False).encode() + b';')
    visit(value)
    return h.hexdigest()


class State:
    def __init__(self, saved, bound, own=False):
        saved = cpu_copy(saved)
        self.bound = bound
        self.case = bound['case']
        if own:
            assert saved['binding'] == bound
        else:
            assert saved['completed_total'] == 300000
        self.model = native.make_model(self.case['dimension']).train()
        self.model.load_state_dict(saved['model'])
        self.optimizer = native.optimizer_for(self.model)
        self.eta = torch.nn.Parameter(torch.tensor(bound['normalizer_initialization'], dtype=torch.float32, device='cuda'))
        extra = {'params': [self.eta], 'lr': .001, 'weight_decay': 0.}
        if own:
            self.optimizer.add_param_group(extra)
        self.optimizer.load_state_dict(saved['optimizer'])
        if not own:
            self.optimizer.add_param_group(extra)
        assert self.optimizer.param_groups[0]['lr'] == .0003
        assert self.optimizer.param_groups[0]['weight_decay'] == .01
        assert self.optimizer.param_groups[1]['lr'] == .001
        assert self.optimizer.param_groups[1]['weight_decay'] == 0
        self.scaler = torch.amp.GradScaler('cuda', init_scale=1024)
        self.scaler.load_state_dict(saved['scaler'])
        self.generator = torch.Generator(device='cuda')
        if own:
            self.generator.set_state(saved['generator'])
            with torch.no_grad():
                self.eta.copy_(saved['eta'])
            self.completed = int(saved['completed_additional'])
            self.overflows = int(saved['additional_overflows'])
        else:
            self.generator.manual_seed(bound['sampler_seed'])
            self.completed = 0
            self.overflows = 0
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state_all(saved['cuda_rng'])

    def sample(self, neighbors, cdf):
        heads = torch.randint(N, (POS,), generator=self.generator, device='cuda')
        u = torch.rand(POS, generator=self.generator, device='cuda', dtype=torch.float64)
        ranks = rank_from_uniform(cdf[heads], u, 300, True)
        tails = neighbors[heads, ranks].long()
        nh = torch.randint(N, (POOL,), generator=self.generator, device='cuda')
        nt = torch.randint(N, (POOL,), generator=self.generator, device='cuda')
        return heads, tails, nh, nt

    def step(self, features, roles):
        heads, tails, nh, nt = roles
        ids = torch.cat([heads, tails, nh, nt])
        for retry in range(9):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                z = self.model(features[ids])
            loss = nce_loss(z[:POS], z[POS:2 * POS], z[2 * POS:2 * POS + POOL], z[2 * POS + POOL:],
                            nh, nt, N, self.eta, self.case['kernel'], loss_m(self.case['schedule'], self.completed))
            assert bool(torch.isfinite(loss)), 'Nonfinite NCE loss'
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            parameters = list(self.model.parameters()) + [self.eta]
            assert all(p.grad is not None for p in parameters)
            if not all(bool(torch.isfinite(p.grad).all()) for p in parameters):
                old = self.scaler.get_scale()
                assert old > 1, 'Nonfinite gradient at minimum AMP scale'
                self.scaler.step(self.optimizer)
                self.scaler.update()
                assert self.scaler.get_scale() == old * .5
                self.overflows += 1
                continue
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
            eta_gradient = float(self.eta.grad)
            old = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            assert self.scaler.get_scale() >= old and bool(torch.isfinite(self.eta))
            self.completed += 1
            return {'loss': float(loss.detach()), 'gradient_norm_before_clip': float(norm),
                    'eta_gradient': eta_gradient, 'log_mean_kernel': float(self.eta.detach()),
                    'AMP_scale': self.scaler.get_scale(), 'overflow_retries_this_step': retry}
        raise RuntimeError('More than eight AMP retries on the same sampled batch')

    def advance(self, features, neighbors, cdf, count, check=lambda: None):
        stats = None
        for i in range(count):
            if i % 16 == 0:
                check()
            stats = self.step(features, self.sample(neighbors, cdf))
        return stats

    def snapshot(self):
        torch.cuda.synchronize()
        return cpu_copy({'binding': self.bound, 'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(), 'scaler': self.scaler.state_dict(),
            'generator': self.generator.get_state(), 'cpu_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all(), 'eta': self.eta,
            'completed_additional': self.completed, 'additional_overflows': self.overflows})

    def verify_steps(self):
        model_steps = [int(self.optimizer.state[p]['step']) for p in self.model.parameters()]
        assert set(model_steps) == {300000 + self.completed}
        assert int(self.optimizer.state[self.eta]['step']) == self.completed
        return {'model_step': model_steps[0], 'normalizer_step': self.completed}
