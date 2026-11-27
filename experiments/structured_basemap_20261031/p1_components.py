"""Prospective P1/R4 primitives. Importing does not load data or start a fit.

This source is not an admitted architecture experiment. The runner must bind an
exact card, source graph, precision policy and resource review before using it.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
from torch import nn


class Code(nn.Module):
    """R1 code with the prospective R4 coupled initializer."""

    def __init__(self, dimension=32, seed=1729):
        super().__init__()
        if dimension not in (2, 32):
            raise ValueError("Only the registered learned2/learned32 pair")
        self.dimension = dimension
        self.first = nn.Linear(768, 512)
        self.second = nn.Linear(512, 512)
        self.output = nn.Linear(512, dimension)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for layer in (self.first, self.second):
                bound = math.sqrt(3 / layer.in_features)
                layer.weight.uniform_(-bound, bound, generator=generator)
                layer.bias.zero_()
            # Draw all32 rows even for learned2. The exact Q bytes belong in
            # the initializer artifact, together with both common body layers.
            base = torch.empty(32, 512)
            bound = math.sqrt(3 / 512)
            base.uniform_(-bound, bound, generator=generator)
            self.output.weight.copy_(base[:dimension] / math.sqrt(dimension))
            self.output.bias.zero_()
        self.initializer_base_output = base
        self.initializer_body = {
            name: {k: v.detach().cpu().clone() for k, v in getattr(self, name).state_dict().items()}
            for name in ("first", "second")
        }

    def body(self, x):
        return torch.nn.functional.silu(
            self.second(torch.nn.functional.silu(self.first(x)))
        )

    def forward(self, x):
        return self.output(self.body(x))

    def initializer(self):
        return {
            "schema": "p1-r4-coupled-initializer-v1",
            "first": {k: v.clone() for k, v in self.initializer_body["first"].items()},
            "second": {k: v.clone() for k, v in self.initializer_body["second"].items()},
            "base_output_Q": self.initializer_base_output.clone(),
            "output_dimension": self.dimension,
            "output_scale": 1 / math.sqrt(self.dimension),
        }


class AffineRouter(nn.Module):
    def __init__(self, dimension, charts=16):
        super().__init__()
        self.affine = nn.Linear(dimension, charts)
        self.register_buffer("mean", torch.zeros(dimension))
        self.register_buffer("vector_rms", torch.ones(()))
        self.charts = charts

    def forward(self, z):
        return self.affine((z - self.mean) / self.vector_rms)

    def hard(self, z):
        # torch.argmax returns the first index on a tie.
        return self(z).argmax(-1)

    @torch.no_grad()
    def set_normalization(self, mean, vector_rms):
        if not bool(torch.isfinite(mean).all()) or not math.isfinite(float(vector_rms)):
            raise ValueError("Nonfinite training normalization")
        if float(vector_rms) <= 1e-8:
            raise ValueError("Invalid representation RMS")
        self.mean.copy_(mean)
        self.vector_rms.fill_(float(vector_rms))

    @torch.no_grad()
    def set_centers(self, centers):
        if centers.shape != self.affine.weight.shape:
            raise ValueError("Center/router shape mismatch")
        self.affine.weight.copy_(2 * centers)
        self.affine.bias.copy_(-(centers * centers).sum(-1))
        self.project_constraints()

    @torch.no_grad()
    def project_constraints(self):
        norms = torch.linalg.vector_norm(self.affine.weight, dim=1, keepdim=True)
        self.affine.weight.mul_(torch.clamp(8 / norms.clamp_min(1e-30), max=1))
        self.affine.bias.clamp_(-8, 8)


class LocalDecoder(nn.Module):
    """H4 has exactly one embedding; no chart-specific state or transforms."""

    def __init__(self, conditioned, charts=16):
        super().__init__()
        self.conditioned = bool(conditioned)
        self.charts = charts
        self.embedding = nn.Embedding(charts if conditioned else 1, 16)
        self.first = nn.Linear(48, 128)
        self.second = nn.Linear(128, 128)
        self.output = nn.Linear(128, 2)

    def forward(self, features, chart_ids):
        ids = chart_ids if self.conditioned else torch.zeros_like(chart_ids)
        x = torch.cat((features, self.embedding(ids)), -1)
        x = torch.nn.functional.silu(self.first(x))
        return self.output(torch.nn.functional.silu(self.second(x)))

    @torch.no_grad()
    def clone_constant_start(self, constant):
        if constant.conditioned:
            raise ValueError("Warm start must have one constant chart vector")
        for name in ("first", "second", "output"):
            getattr(self, name).load_state_dict(getattr(constant, name).state_dict())
        self.embedding.weight.copy_(constant.embedding.weight.expand_as(self.embedding.weight))


def sampled_code_loss(anchor, positive, negatives, negative_present):
    """Uniform-anchor loss; regularization uses anchors only, including empty."""
    anchor, positive, negatives = anchor.float(), positive.float(), negatives.float()
    positive_distance = ((anchor - positive) ** 2).sum(-1)
    negative_distance = ((anchor[:, None] - negatives) ** 2).sum(-1)
    logits = positive_distance[:, None] - negative_distance
    logits = logits.masked_fill(~negative_present, -torch.inf)
    zero = torch.zeros((len(anchor), 1), dtype=torch.float32, device=anchor.device)
    ranking = torch.logsumexp(torch.cat((zero, logits), 1), 1).mean()
    mean = anchor.mean(0)
    total_variance = ((anchor - mean) ** 2).sum(-1).mean()
    regularizer = (mean * mean).sum() + (total_variance - 1) ** 2
    return ranking + .01 * regularizer, {
        "ranking": ranking.detach(), "regularizer": regularizer.detach(),
        "anchor_total_variance": total_variance.detach(),
    }


def router_loss(anchor_logits, positive_logits, uniform_logits, importance):
    p = anchor_logits.float().softmax(-1)
    q = positive_logits.float().softmax(-1)
    uniform = uniform_logits.float().softmax(-1)
    charts = uniform.shape[-1]
    agreement = (-torch.log((p * q).sum(-1) + 1e-8) * importance.float()).mean()
    balance = charts ** 2 * ((uniform.mean(0) - 1 / charts) ** 2).sum()
    # 0log0=0. The finite clamp only protects the logarithm at underflow.
    entropy = -(uniform * uniform.clamp_min(torch.finfo(torch.float32).tiny).log()).sum(-1).mean()
    return agreement + balance + .01 * entropy, {
        "agreement": agreement.detach(), "balance": balance.detach(),
        "entropy": entropy.detach(),
    }


def local_loss(positive_left, positive_right, importance,
               negative_left, negative_right, negative_present):
    """FP32 R1 kernel. No batch-sum importance renormalization."""
    s_positive = ((positive_left.float() - positive_right.float()) ** 2).sum(-1)
    s_negative = ((negative_left.float() - negative_right.float()) ** 2).sum(-1)
    attractive = importance.float() * torch.log1p(s_positive + 1e-6)
    repulsive = torch.log1p(s_negative + 1e-6) - torch.log(s_negative + 1e-6)
    repulsive = torch.where(negative_present, repulsive, torch.zeros_like(repulsive))
    # rho/r_neg=5/5=1, five independently drawn chart/anchor pairs per item.
    if repulsive.shape != (len(attractive), 5):
        raise ValueError("R1 requires five independent negative pairs per item")
    return (attractive + repulsive.sum(-1)).mean()


def evaluate_unique(model, values, row_ids, chart_ids=None):
    """Within-update reuse, followed by exact gather of event multiplicities.

    H4 deliberately uses the same (row, chart) keys as H3 during training.
    Cross-update caching of changing encoder outputs is not supported.
    """
    shape = row_ids.shape
    if chart_ids is None:
        unique, inverse = torch.unique(row_ids.reshape(-1), sorted=True, return_inverse=True)
        output = model(values[unique])
    else:
        if chart_ids.shape != shape:
            raise ValueError("Each endpoint requires its actual event chart")
        keys = torch.stack((row_ids.reshape(-1), chart_ids.reshape(-1)), 1)
        unique, inverse = torch.unique(keys, sorted=True, dim=0, return_inverse=True)
        output = model(values[unique[:, 0]], unique[:, 1])
    return output[inverse].reshape(*shape, output.shape[-1]), len(unique)


def adam(parameters):
    return torch.optim.Adam(parameters, lr=1e-3, betas=(.9, .999), eps=1e-8,
                            weight_decay=0, foreach=False, fused=False)


class UncommittedUpdateFailure(FloatingPointError):
    """In-memory optimizer/model may be mutated; it is not a resume point."""


def checked_update(model, optimizer, loss):
    """No numerical skip is a successful event.

    After optimizer.step begins, any failure requires halting and recovery from
    an earlier complete committed model/optimizer/event checkpoint. The caller
    must never combine this mutated state with the preceding accepted counter.
    This helper does not authorize retry or implement a paired transaction.
    """
    optimizer.zero_grad(set_to_none=True)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite loss; accepted event must not advance")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
    try:
        optimizer.step()
        if not all(bool(torch.isfinite(v).all()) for v in model.parameters()):
            raise FloatingPointError("Nonfinite updated parameters")
        if not all(bool(torch.isfinite(v).all()) for state in optimizer.state.values()
                   for v in state.values() if isinstance(v, torch.Tensor)):
            raise FloatingPointError("Nonfinite optimizer state")
    except BaseException as exc:
        raise UncommittedUpdateFailure(
            "Updated state is uncommitted; halt and recover only from an earlier committed checkpoint"
        ) from exc
    return norm.detach()


@torch.no_grad()
def canonical_projection(model, values, chart_ids=None, batch_size=4096):
    """Candidate fixed-shape FP32 export path; requires numerical qualification."""
    if model.training:
        raise ValueError("Canonical export must explicitly use an evaluation-mode model")
    if values.dtype != torch.float32:
        raise ValueError("Canonical source/features must be FP32")
    outputs = []
    for begin in range(0, len(values), batch_size):
        block = values[begin:begin + batch_size]
        padded = torch.zeros((batch_size, values.shape[1]), dtype=values.dtype, device=values.device)
        padded[:len(block)] = block
        if chart_ids is None:
            y = model(padded)
        else:
            ids = torch.zeros(batch_size, dtype=torch.long, device=values.device)
            ids[:len(block)] = chart_ids[begin:begin + len(block)]
            y = model(padded, ids)
        outputs.append(y[:len(block)].clone())
    if not outputs:
        raise ValueError("Empty projection panel")
    return torch.cat(outputs)


def tensor_digest(value):
    value = value.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


@dataclass
class EventPack:
    anchor: torch.Tensor
    positive: torch.Tensor
    importance: torch.Tensor
    negative_anchor: torch.Tensor
    negative: torch.Tensor
    negative_present: torch.Tensor
    positive_chart: torch.Tensor | None = None
    negative_chart: torch.Tensor | None = None
    uniform_rows: torch.Tensor | None = None

    def digest(self):
        """Bind names, dtype, shape and actual accepted values, not just seeds."""
        digest = hashlib.sha256()
        for name, value in vars(self).items():
            digest.update(name.encode() + b"\0")
            if value is None:
                digest.update(b"None\0")
            else:
                value = value.detach().cpu().contiguous()
                digest.update(str(value.dtype).encode() + b"\0")
                digest.update(str(tuple(value.shape)).encode() + b"\0")
                digest.update(value.numpy().tobytes())
        return digest.hexdigest()
