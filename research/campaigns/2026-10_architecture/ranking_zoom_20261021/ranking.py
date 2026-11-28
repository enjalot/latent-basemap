"""Source-verified relative ranking objective; no benchmark trainer mutations."""
from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
import sys
import torch
import torch.nn.functional as F


def relative_ranking_loss(anchor, positive, negative, margin=.2, temperature=.1):
    """Dimensionless distance ordering, with a scale-relative numerical floor."""
    dp = (anchor.float() - positive.float()).square().sum(dim=-1)
    dn = (anchor.float() - negative.float()).square().sum(dim=-1)
    total = dp + dn
    floor = total.detach().mean().clamp_min(1e-24) * 1e-12
    ratio = (dp - dn) / total.clamp_min(floor)
    return (temperature * F.softplus((ratio + margin) / temperature)).mean()


def experimental_class(core_path, expected_sha, snapshot_path):
    """Add one explicit hook to a frozen copy; preserve all base training code."""
    core_path, snapshot_path = Path(core_path), Path(snapshot_path)
    original = core_path.read_bytes()
    assert hashlib.sha256(original).hexdigest() == expected_sha
    marker = '                # ── Mid-near attractive term (PaCMAP-style global structure) ──'
    source = original.decode()
    assert source.count(marker) == 1
    injection = ('                if hasattr(self, "_ranking_auxiliary"):\n'
                 '                    loss = loss + self._ranking_auxiliary(self)\n\n')
    source = source.replace(marker, injection + marker)
    if snapshot_path.exists():
        assert snapshot_path.read_text() == source
    else:
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(source)
    name = 'basemap.pumap.parametric_umap.ranking_core_20261021'
    spec = importlib.util.spec_from_file_location(name, snapshot_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.ParametricUMAP


class RankingAuxiliary:
    """Matched additional forwards/backwards, including the zero-weight control."""
    def __init__(self, triplets, *, weight, count=1024, seed=2026102102,
                 margin=.2, temperature=.1, device='cuda'):
        self.triplets = torch.as_tensor(triplets, dtype=torch.long, device=device)
        assert self.triplets.ndim == 2 and self.triplets.shape[1] == 3 and len(self.triplets)
        self.weight, self.count = float(weight), int(count)
        self.margin, self.temperature = margin, temperature
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.calls = 0
        self.total = torch.zeros((), dtype=torch.float64, device=device)
        self.coincident_triplets = torch.zeros((), dtype=torch.int64, device=device)
        self.coordinate_dtype = None

    def __call__(self, trainer):
        selection = torch.randint(len(self.triplets), (self.count,),
                                  generator=self.generator, device=self.triplets.device)
        rows = self.triplets[selection].reshape(-1)
        features = trainer._X_dev.tensor.index_select(0, rows)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=trainer.use_amp):
            coords = trainer.model(features).view(self.count, 3, -1)
        with torch.no_grad():
            coincident = (coords[:, 0] == coords[:, 1]).all(dim=-1) & (coords[:, 0] == coords[:, 2]).all(dim=-1)
            self.coincident_triplets += coincident.sum()
            self.coordinate_dtype = str(coords.dtype)
        loss = relative_ranking_loss(coords[:, 0], coords[:, 1], coords[:, 2],
                                     self.margin, self.temperature)
        self.calls += 1
        self.total += loss.detach().double()
        # Multiplication by zero retains the same extra backward graph in the
        # control. Dedicated RNG leaves the base sampler's stream untouched.
        return self.weight * loss
