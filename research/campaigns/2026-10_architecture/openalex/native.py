"""DenseOn adaptation of the October graph-only native 2D/3D baseline.

Reuses the repository residual MLP; binary directed k15 positives, uniform
negatives, capped repulsion and detached fog weights match the recent baseline.
No teacher, input quantization or display-coordinate clustering is involved.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP

BATCH = 16384
POSITIVES = 1638
CONFIG = {"input_dim": 768, "hidden_dim": 2048, "n_layers": 3,
          "neck_fraction": .75, "learning_rate": .0003, "weight_decay": .01,
          "a": 1.9328, "b": .7905, "negative_cap": 4., "fog_band": [.1, .4],
          "batch_size": BATCH, "positive_pairs": POSITIVES,
          "input": "source fp16 -> L2 normalize fp32 -> fp16 model input",
          "sampling": "uniform anchor and directed k15 neighbor; uniform random negative endpoints",
          "loss": "binary UMAP kernel, tanh-capped negative BCE, detached unit fog increment",
          "optimizer": "AdamW constant LR; AMP fp16; clip gradient norm 1"}


def make_model(dimension, seed=20261014, device="cuda"):
    if dimension not in (2, 3):
        raise ValueError("Only native 2D and 3D heads")
    torch.manual_seed(seed)
    model = ResidualBottleneckMLP(CONFIG["input_dim"], CONFIG["hidden_dim"], 8,
                                  num_layers=CONFIG["n_layers"], neck_fraction=CONFIG["neck_fraction"])
    head = torch.nn.Linear(CONFIG["hidden_dim"], dimension)
    with torch.no_grad():
        head.weight.copy_(model.proj_out.weight[:dimension])
        head.bias.copy_(model.proj_out.bias[:dimension])
    model.proj_out = head
    return model.to(device)


def loss_function(source, target, labels):
    r2 = (source.float() - target.float()).square().sum(dim=1)
    radial = torch.where(r2 == 0, torch.zeros_like(r2),
                         r2.clamp_min(torch.finfo(r2.dtype).tiny).pow(CONFIG["b"]))
    q = torch.pow(1 + CONFIG["a"] * radial, -1.).clamp(1e-7, 1 - 1e-7)
    loss = torch.nn.functional.binary_cross_entropy(q, labels, reduction="none")
    negatives = labels < .5
    loss = torch.where(negatives, CONFIG["negative_cap"] * torch.tanh(loss / CONFIG["negative_cap"]), loss)
    with torch.no_grad():
        endpoints = torch.cat([source, target]).float()
        radius = torch.quantile(torch.linalg.vector_norm(endpoints - endpoints.mean(dim=0), dim=1), .9)
        separation = torch.linalg.vector_norm(source.float() - target.float(), dim=1)
        band = negatives & (separation >= .1 * radius) & (separation <= .4 * radius)
        weights = 1 + band.float()
    return (weights * loss).sum() / weights.sum()


def optimizer_for(model):
    return torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"],
                             betas=(.9, .999), eps=1e-8, weight_decay=CONFIG["weight_decay"])


def sample(neighbors, generator):
    device, n = neighbors.device, len(neighbors)
    def rand(high, count):
        return torch.randint(high, (count,), generator=generator, device=device)
    anchor = rand(n, POSITIVES)
    neighbor = neighbors[anchor, rand(15, POSITIVES)].long()
    source = torch.cat([anchor, rand(n, BATCH - POSITIVES)])
    target = torch.cat([neighbor, rand(n, BATCH - POSITIVES)])
    return source, target


def step(model, optimizer, scaler, vectors, roles):
    source, target = roles
    labels = torch.cat([torch.ones(POSITIVES, device=vectors.device),
                        torch.zeros(BATCH - POSITIVES, device=vectors.device)])
    events = 0
    for _ in range(9):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            z = model(vectors[torch.cat([source, target])])
        loss = loss_function(z[:BATCH], z[BATCH:], labels)
        if not bool(torch.isfinite(loss)):
            raise ValueError("Nonfinite training loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if any(p.grad is None for p in model.parameters()):
            raise ValueError("Missing model gradient")
        if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
            old = scaler.get_scale()
            if old <= 1:
                raise ValueError("Nonfinite gradients at minimum AMP scale")
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() != old * .5:
                raise ValueError("Unexpected AMP retry state")
            events += 1
            continue
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        old = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old:
            raise ValueError("Optimizer skipped an accepted update")
        return {"loss": float(loss.detach()), "gradient_norm": float(norm),
                "amp_scale": scaler.get_scale(), "overflow_retries": events}
    raise RuntimeError("More than eight retries on one sampled batch")


def state_hash(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(key.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def equal_state(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
    return a == b


def canary(root, name="native-implementation-canary-v2"):
    from gpu import GpuLease
    from prepare import write_json, sha256
    out = root / name
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    with GpuLease("openalex-native-runtime-restart-canary", root) as lease:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(.8)
        fixture = torch.Generator(device="cpu").manual_seed(20261014)
        vectors = torch.nn.functional.normalize(torch.randn(4096, 768, generator=fixture), dim=1).half().cuda()
        neighbors = ((torch.arange(4096)[:, None] + torch.arange(1, 16)[None]) % 4096).int().cuda()
        model = make_model(3)
        opt = optimizer_for(model)
        scaler = torch.amp.GradScaler("cuda", init_scale=1024)
        gen = torch.Generator(device="cuda").manual_seed(2026101401)
        times, stats = [], []
        for _ in range(64):
            t = time.monotonic()
            stats.append(step(model, opt, scaler, vectors, sample(neighbors, gen)))
            torch.cuda.synchronize()
            times.append(time.monotonic() - t)
            lease.check()
        checkpoint = {"model": model.state_dict(), "optimizer": opt.state_dict(),
                      "scaler": scaler.state_dict(), "generator": gen.get_state()}
        torch.save(checkpoint, out / "checkpoint.pt")
        loaded = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
        twin = make_model(3)
        twin.load_state_dict(loaded["model"])
        opt2 = optimizer_for(twin)
        opt2.load_state_dict(loaded["optimizer"])
        sc2 = torch.amp.GradScaler("cuda")
        sc2.load_state_dict(loaded["scaler"])
        gen2 = torch.Generator(device="cuda")
        gen2.set_state(loaded["generator"])
        next1, next2 = sample(neighbors, gen), sample(neighbors, gen2)
        if not equal_state(next1, next2):
            raise ValueError("Checkpoint did not restore the sampled batch")
        a = step(model, opt, scaler, vectors, next1)
        b = step(twin, opt2, sc2, vectors, next2)
        if not (a == b and equal_state(model.state_dict(), twin.state_dict())
                and equal_state(opt.state_dict(), opt2.state_dict())
                and equal_state(scaler.state_dict(), sc2.state_dict())
                and equal_state(gen.get_state(), gen2.get_state())):
            raise ValueError("Checkpoint replay diverged")
        lease.check(force=True)
        mean = float(np.mean(times[8:]))
        result = {"status": "passed", "recipe": CONFIG, "code_sha256": sha256(Path(__file__)),
                  "fixture": "4096 synthetic source vectors and cyclic graph; no map quality measured",
                  "exact_saved_checkpoint_next_update_replay": True, "successful_updates": 64,
                  "additional_replay_updates": 2, "mean_update_seconds_after_warmup": mean,
                  "provisional_fit_seconds": {str(n): mean * 15000 * n / 2_000_000 for n in [500_000, 2_000_000, 4_000_000, 12_000_000]},
                  "forecast_limit": "small resident synthetic substrate; real rung residency/throughput remains to qualify",
                  "peak_device_bytes": lease.peak_bytes, "wall_seconds": time.monotonic() - started,
                  "model_state_sha256": state_hash(model)}
    write_json(out / "result.json", result)
    print(result)


if __name__ == "__main__":
    from prepare import ROOT
    canary(ROOT)
