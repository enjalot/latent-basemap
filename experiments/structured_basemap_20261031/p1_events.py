"""Prospective finite-arithmetic P1 event streams; no dataset side effects.

Positive CDFs and complement counts are separately constructed/qualified from
the exact registered graph and families. These routines neither search for new
relationships nor accept a different anchor when its negative set is empty.
"""
from __future__ import annotations

import hashlib
import json
import math

import torch

from .p1_components import EventPack


class CSR:
    """Original directed positives, with row-normalized FP64 neighbor CDFs.

    Each row's targets are strictly sorted. Negative exclusions use the union
    of both directions, regardless of which directed edges train positives.
    """

    def __init__(self, offsets, targets, row_cdf, row_mass, maximum_degree):
        self.offsets = offsets
        self.targets = targets
        self.row_cdf = row_cdf
        self.row_mass = row_mass
        self.n = len(offsets) - 1
        if offsets.dtype != torch.int64 or targets.dtype not in (torch.int32, torch.int64):
            raise TypeError("Integer CSR identities required")
        if row_cdf.dtype != torch.float64 or row_mass.dtype != torch.float64:
            raise TypeError("FP64 finite-arithmetic CDF/mass policy required")
        if not len(targets) or len(targets) != len(row_cdf) or len(row_mass) != self.n:
            raise ValueError("Invalid graph dimensions")
        self.maximum_degree = int(maximum_degree)
        self.search_steps = max(1, math.ceil(math.log2(self.maximum_degree + 1)))
        self.positive_rows = torch.nonzero(row_mass > 0, as_tuple=True)[0]
        self.total_mass = row_mass.sum()
        if not len(self.positive_rows) or not bool(torch.isfinite(self.total_mass)):
            raise ValueError("No finite positive source mass")

    def has_edge(self, anchors, targets):
        lo = self.offsets[anchors].clone()
        end = self.offsets[anchors + 1]
        hi = end.clone()
        for _ in range(self.search_steps):
            mid = (lo + hi) // 2
            value = self.targets[mid.clamp_max(len(self.targets) - 1)]
            active = lo < hi
            below = value < targets
            lo = torch.where(active & below, mid + 1, lo)
            hi = torch.where(active & ~below, mid, hi)
        value = self.targets[lo.clamp_max(len(self.targets) - 1)]
        return (lo < end) & (value == targets)

    def positive_neighbor(self, anchors, generator):
        lo = self.offsets[anchors].clone()
        end = self.offsets[anchors + 1]
        hi = end.clone()
        if bool((lo == end).any()):
            raise ValueError("Zero-degree anchor entered positive stream")
        uniforms = torch.rand(anchors.shape, generator=generator,
                              device=anchors.device, dtype=torch.float64)
        for _ in range(self.search_steps):
            mid = (lo + hi) // 2
            value = self.row_cdf[mid.clamp_max(len(self.targets) - 1)]
            active = lo < hi
            below = value <= uniforms
            lo = torch.where(active & below, mid + 1, lo)
            hi = torch.where(active & ~below, mid, hi)
        if bool((lo >= end).any()):
            raise ValueError("Malformed finite-arithmetic row CDF")
        return self.targets[lo].long(), lo


class UniformCycle:
    """Shuffled complete positive-anchor cycles, including batch boundaries."""

    def __init__(self, rows, generator):
        self.rows = rows
        self.generator = generator
        self.permutation = None
        self.position = 0
        self.cycles_started = 0

    def take(self, count):
        pieces = []
        remaining = count
        while remaining:
            if self.permutation is None or self.position == len(self.rows):
                self.permutation = torch.randperm(len(self.rows), generator=self.generator,
                                                  device=self.rows.device)
                self.position = 0
                self.cycles_started += 1
            available = min(remaining, len(self.rows) - self.position)
            selected = self.permutation[self.position:self.position + available]
            pieces.append(self.rows[selected])
            self.position += available
            remaining -= available
        return torch.cat(pieces)

    def state_dict(self):
        return {"permutation": self.permutation, "position": self.position,
                "cycles_started": self.cycles_started,
                "generator": self.generator.get_state()}

    def load_state_dict(self, state):
        self.permutation = None if state["permutation"] is None else state["permutation"].to(self.rows.device)
        self.position = state["position"]
        self.cycles_started = state["cycles_started"]
        self.generator.set_state(state["generator"].cpu())


def uniform_below(bounds, generator):
    """Unbiased integer mapping for per-event variable bounds<=2**31.

    Rejection is on the integer draw, never the scientific anchor/chart. The
    bounded-loop guard raises instead of returning a biased or truncated set.
    """
    if bool(((bounds <= 0) | (bounds > 2 ** 31)).any()):
        raise ValueError("Unsupported integer bounds")
    cutoffs = (2 ** 31 // bounds) * bounds
    result = torch.empty_like(bounds, dtype=torch.long)
    pending = torch.ones_like(bounds, dtype=torch.bool)
    for _ in range(10000):
        if not bool(pending.any()):
            return result
        draws = torch.randint(0, 2 ** 31, bounds.shape, generator=generator,
                              device=bounds.device, dtype=torch.long)
        accept = pending & (draws < cutoffs)
        result[accept] = draws[accept] % bounds[accept]
        pending &= ~accept
    raise RuntimeError("Integer rejection guard exhausted; no event accepted")


class Complement:
    """Uniform exact-set rejection with independently verified cardinalities."""

    def __init__(self, original_graph, family_ids, allowed_counts,
                 memberships=None, posting_offsets=None, posting_rows=None):
        self.graph = original_graph
        self.families = family_ids
        self.allowed_counts = allowed_counts
        self.memberships = memberships
        self.posting_offsets = posting_offsets
        self.posting_rows = posting_rows
        if len(family_ids) != original_graph.n or allowed_counts.shape[-1] != original_graph.n:
            raise ValueError("Complement identity/count mismatch")
        if bool((allowed_counts < 0).any()):
            raise ValueError("Negative complement cardinality")
        self.local = posting_offsets is not None or posting_rows is not None
        if self.local:
            if posting_offsets is None or posting_rows is None:
                raise ValueError("Local complement requires exact chart postings")
            if allowed_counts.ndim == 1 and memberships is None:
                raise ValueError("Compact top-one complement needs its unique membership")
            if allowed_counts.ndim == 2 and len(allowed_counts) != len(posting_offsets) - 1:
                raise ValueError("Overlap complement must bind each (chart,row) count")
        elif allowed_counts.ndim != 1 or memberships is not None:
            raise ValueError("Global complement has one count per source row")

    def forbidden(self, anchors, values):
        return ((anchors == values) | (self.families[anchors] == self.families[values]) |
                self.graph.has_edge(anchors, values) | self.graph.has_edge(values, anchors))

    def sample(self, anchors, generator, charts=None):
        if self.local:
            if charts is None or charts.shape != anchors.shape:
                raise ValueError("Local negative events require explicit chart IDs")
            if self.allowed_counts.ndim == 1:
                if bool((self.memberships[anchors] != charts).any()):
                    raise ValueError("Compact complement used outside its top-one membership")
                counts = self.allowed_counts[anchors]
            else:
                counts = self.allowed_counts[charts, anchors]
        else:
            if charts is not None:
                raise ValueError("Global complement has no chart")
            counts = self.allowed_counts[anchors]
        present = counts > 0
        pending = present.clone()
        # Empty-set entries return their anchor and a false mask. The sentinel
        # is never interpreted as a sampled negative or fed to its loss term.
        result = anchors.clone()
        attempts = torch.zeros_like(anchors, dtype=torch.long)
        for _ in range(10000):
            if not bool(pending.any()):
                return result, present, attempts
            if not self.local:
                values = uniform_below(torch.full_like(anchors, self.graph.n), generator)
            else:
                starts = self.posting_offsets[charts]
                sizes = self.posting_offsets[charts + 1] - starts
                local = uniform_below(sizes, generator)
                values = self.posting_rows[starts + local].long()
            valid = pending & ~self.forbidden(anchors, values)
            attempts += pending.long()
            result[valid] = values[valid]
            pending &= ~valid
        raise RuntimeError("Complement rejection guard exhausted; no event accepted")


class Stream:
    """Code/router stream with prospective R4 stage-local RNG identities.

    Construct a fresh Stream for each stage/arm. A pending event is serialized
    alongside generator state; commit only after the complete update succeeds.
    Hash every actual pack and retain a rolling chain and boundary checkpoints.
    """

    def __init__(self, graph, complement, kind, *, identity, batch_size=1024):
        if kind not in ("code", "router"):
            raise ValueError("Unknown stage event law")
        self.graph, self.complement, self.kind = graph, complement, kind
        required = {"positive_graph", "original_exclusion_graph", "ordered_source_rows",
                    "families", "memberships", "event_implementation", "rng_implementation"}
        if not required.issubset(identity):
            raise ValueError("Stream requires full producer/population/implementation identity")
        self.identity = json.loads(json.dumps(identity, sort_keys=True, allow_nan=False))
        self.batch_size = batch_size
        device = graph.targets.device
        self.generators = {
            name: torch.Generator(device=device).manual_seed(seed)
            for name, seed in {"anchors": 2718, "positive": 31415,
                               "negative": 1618, "uniform": 4242}.items()
        }
        self.cycle = UniformCycle(graph.positive_rows, self.generators["anchors"])
        self.pending = None
        self.pending_statistics = None
        self.successful_updates = 0
        self.hash_chain = "0" * 64
        self.negative_attempts = 0
        self.empty_negative_events = 0
        self.anchor_counts = torch.zeros(graph.n, device=device, dtype=torch.int64)
        self.source_positive_counts = torch.zeros(complement.graph.n, device=device, dtype=torch.int64)
        self.uniform_row_counts = torch.zeros(complement.graph.n, device=device, dtype=torch.int64)
        self.edge_counts = torch.zeros(len(graph.targets), device=device, dtype=torch.int32)
        self.negative_anchor_counts = torch.zeros(graph.n, device=device, dtype=torch.int64)
        self.negative_endpoint_counts = torch.zeros(graph.n, device=device, dtype=torch.int64)
        self.empty_negative_anchor_counts = torch.zeros(graph.n, device=device, dtype=torch.int64)
        self.negative_population = "source_rows"

    def next(self):
        if self.pending is not None:
            return self.pending
        anchor = self.cycle.take(self.batch_size)
        positive, edge_indices = self.graph.positive_neighbor(anchor, self.generators["positive"])
        if self.kind == "code":
            negative_anchor = anchor[:, None].expand(-1, 16)
            negative, present, attempts = self.complement.sample(negative_anchor, self.generators["negative"])
            importance = torch.ones(len(anchor), dtype=torch.float64, device=anchor.device)
            uniform = None
        else:
            negative_anchor = torch.empty((len(anchor), 0), device=anchor.device, dtype=torch.long)
            negative = negative_anchor.clone()
            present = torch.empty_like(negative, dtype=torch.bool)
            attempts = torch.zeros_like(negative)
            importance = len(self.graph.positive_rows) * self.graph.row_mass[anchor] / self.graph.total_mass
            uniform = uniform_below(torch.full_like(anchor, self.graph.n), self.generators["uniform"])
        self.pending = EventPack(anchor, positive, importance, negative_anchor,
                                 negative, present, uniform_rows=uniform)
        self.pending_statistics = {"edge_indices": edge_indices, "negative_attempts": attempts.sum(),
                                   "empty_negative_events": (~present).sum()}
        return self.pending

    def negative_exposure_indices(self, pack):
        return pack.negative_anchor.reshape(-1), pack.negative.reshape(-1)

    def record_additional_exposure(self, pack):
        return

    def commit(self):
        if self.pending is None:
            raise RuntimeError("No event to commit")
        digest = self.pending.digest()
        self.hash_chain = hashlib.sha256(bytes.fromhex(self.hash_chain) + bytes.fromhex(digest)).hexdigest()
        cycle_rows = self.pending_statistics.get("cycle_rows", self.pending.anchor)
        self.anchor_counts.index_add_(0, cycle_rows, torch.ones_like(cycle_rows))
        self.source_positive_counts.index_add_(0, self.pending.anchor, torch.ones_like(self.pending.anchor))
        self.source_positive_counts.index_add_(0, self.pending.positive, torch.ones_like(self.pending.positive))
        if self.pending.uniform_rows is not None:
            self.uniform_row_counts.index_add_(0, self.pending.uniform_rows, torch.ones_like(self.pending.uniform_rows))
        edges = self.pending_statistics["edge_indices"]
        self.edge_counts.index_add_(0, edges, torch.ones_like(edges, dtype=torch.int32))
        negative_anchor, negative_endpoint = self.negative_exposure_indices(self.pending)
        present = self.pending.negative_present.reshape(-1)
        self.negative_anchor_counts.index_add_(0, negative_anchor, torch.ones_like(negative_anchor))
        self.negative_endpoint_counts.index_add_(0, negative_endpoint[present], torch.ones_like(negative_endpoint[present]))
        empty_anchor = negative_anchor[~present]
        self.empty_negative_anchor_counts.index_add_(0, empty_anchor, torch.ones_like(empty_anchor))
        self.record_additional_exposure(self.pending)
        self.negative_attempts += int(self.pending_statistics["negative_attempts"])
        self.empty_negative_events += int(self.pending_statistics["empty_negative_events"])
        self.successful_updates += 1
        self.pending = self.pending_statistics = None
        return digest

    def state_dict(self):
        return {
            "schema": "p1-event-stream-v1", "identity": self.identity,
            "kind": self.kind, "batch_size": self.batch_size,
            "generators": {k: v.get_state() for k, v in self.generators.items()},
            "cycle": self.cycle.state_dict(), "pending": self.pending,
            "pending_statistics": self.pending_statistics,
            "successful_updates": self.successful_updates, "hash_chain": self.hash_chain,
            "negative_attempts": self.negative_attempts, "empty_negative_events": self.empty_negative_events,
            "anchor_counts": self.anchor_counts, "edge_counts": self.edge_counts,
            "source_positive_counts": self.source_positive_counts,
            "uniform_row_counts": self.uniform_row_counts,
            "negative_population": self.negative_population,
            "negative_anchor_counts": self.negative_anchor_counts,
            "negative_endpoint_counts": self.negative_endpoint_counts,
            "empty_negative_anchor_counts": self.empty_negative_anchor_counts,
        }

    def load_state_dict(self, state):
        if state["schema"] != "p1-event-stream-v1" or state["kind"] != self.kind or state["batch_size"] != self.batch_size:
            raise ValueError("Incompatible stream checkpoint")
        if state["identity"] != self.identity:
            raise ValueError("Changed graph/family/membership/row/RNG identity")
        if state["negative_population"] != self.negative_population:
            raise ValueError("Changed negative-exposure population")
        for key, value in state["generators"].items():
            self.generators[key].set_state(value.cpu())
        self.cycle.load_state_dict(state["cycle"])
        def restored(value):
            if isinstance(value, torch.Tensor):
                return value.to(self.graph.targets.device)
            if isinstance(value, EventPack):
                return EventPack(**{key: restored(item) for key, item in vars(value).items()})
            if isinstance(value, dict):
                return {key: restored(item) for key, item in value.items()}
            return value
        for key in ("pending", "pending_statistics", "successful_updates", "hash_chain",
                    "negative_attempts", "empty_negative_events", "anchor_counts", "edge_counts", "source_positive_counts", "uniform_row_counts"):
            setattr(self, key, restored(state[key]))
        for key in ("negative_anchor_counts", "negative_endpoint_counts", "empty_negative_anchor_counts"):
            setattr(self, key, restored(state[key]))


class LocalStream(Stream):
    """Positive (chart,row) incidences and independent chart/anchor negatives.

    local_graph CSR rows are explicit incidences, targets are original source
    rows, and weights are overlap-debiased alpha. Top-one production may alias
    incidence rows with source rows. The same adapter supports the mandatory
    overlapping fixture; this does not authorize top-two production.
    complement.graph always remains the complete original source-positive graph.
    """

    def __init__(self, local_graph, complement, incidence_rows, incidence_charts,
                 chart_mass, *, identity, batch_size=1024):
        super().__init__(local_graph, complement, "code", identity=identity, batch_size=batch_size)
        self.kind = "local"
        if incidence_rows.dtype not in (torch.int32, torch.int64) or incidence_charts.dtype not in (torch.int32, torch.int64):
            raise ValueError("Integer incidence identities required")
        self.incidence_rows = incidence_rows.long()
        self.incidence_charts = incidence_charts.long()
        if len(incidence_rows) != local_graph.n or len(incidence_charts) != local_graph.n:
            raise ValueError("Local graph rows must have explicit incidence identities")
        if not complement.local:
            raise ValueError("Local stream requires local exact complement")
        if chart_mass.dtype != torch.float64 or not bool(torch.isfinite(chart_mass).all()):
            raise ValueError("FP64 finite chart mass required")
        if not bool(chart_mass.sum() > 0) or bool((chart_mass < 0).any()):
            raise ValueError("Local objective has no positive mass")
        self.chart_cdf = chart_mass.cumsum(0) / chart_mass.sum()
        self.chart_cdf[-1] = 1.
        self.negative_population = "chart_row_incidences"
        self.incidence_keys = incidence_charts.long() * complement.graph.n + incidence_rows
        if bool((self.incidence_keys[1:] <= self.incidence_keys[:-1]).any()):
            raise ValueError("Incidence keys must be unique and chart/row sorted")
        device = incidence_rows.device
        self.positive_endpoint_incidence_counts = torch.zeros(local_graph.n, device=device, dtype=torch.int64)
        self.chart_negative_counts = torch.zeros(len(chart_mass), device=device, dtype=torch.int64)
        self.chart_empty_negative_counts = torch.zeros_like(self.chart_negative_counts)
        self.chart_negative_attempts = torch.zeros_like(self.chart_negative_counts)
        self.chart_positive_counts = torch.zeros_like(self.chart_negative_counts)
        empty_probabilities = []
        for chart in range(len(chart_mass)):
            lo, hi = complement.posting_offsets[chart:chart+2]
            rows = complement.posting_rows[lo:hi].long()
            counts = complement.allowed_counts[rows] if complement.allowed_counts.ndim == 1 else complement.allowed_counts[chart, rows]
            empty_probabilities.append((counts == 0).double().mean() if len(rows) else torch.zeros((), dtype=torch.float64, device=device))
        self.expected_empty_negative_probability = float((torch.stack(empty_probabilities) * chart_mass / chart_mass.sum()).sum())

    def next(self):
        if self.pending is not None:
            return self.pending
        incidence = self.cycle.take(self.batch_size)
        anchor = self.incidence_rows[incidence]
        positive, edge_indices = self.graph.positive_neighbor(incidence, self.generators["positive"])
        positive_chart = self.incidence_charts[incidence]
        importance = len(self.graph.positive_rows) * self.graph.row_mass[incidence] / self.graph.total_mass
        shape = (self.batch_size, 5)
        uniforms = torch.rand(shape, generator=self.generators["negative"],
                              device=anchor.device, dtype=torch.float64)
        chart = torch.searchsorted(self.chart_cdf, uniforms, right=True)
        starts = self.complement.posting_offsets[chart]
        sizes = self.complement.posting_offsets[chart + 1] - starts
        selected = uniform_below(sizes, self.generators["negative"])
        negative_anchor = self.complement.posting_rows[starts + selected].long()
        negative, present, attempts = self.complement.sample(negative_anchor, self.generators["negative"], chart)
        self.pending = EventPack(anchor, positive, importance, negative_anchor, negative,
                                 present, positive_chart=positive_chart, negative_chart=chart)
        self.pending_statistics = {"edge_indices": edge_indices, "cycle_rows": incidence, "negative_attempts": attempts.sum(),
                                   "empty_negative_events": (~present).sum(), "attempts_by_event": attempts}
        return self.pending

    def incidences(self, rows, charts):
        keys = charts.long() * self.complement.graph.n + rows
        positions = torch.searchsorted(self.incidence_keys, keys)
        if bool((positions >= len(self.incidence_keys)).any()) or not torch.equal(self.incidence_keys[positions], keys):
            raise ValueError("Exposure references a nonexistent chart/row incidence")
        return positions

    def negative_exposure_indices(self, pack):
        return (self.incidences(pack.negative_anchor.reshape(-1), pack.negative_chart.reshape(-1)),
                self.incidences(pack.negative.reshape(-1), pack.negative_chart.reshape(-1)))

    def record_additional_exposure(self, pack):
        endpoints = self.incidences(torch.cat((pack.anchor, pack.positive)), torch.cat((pack.positive_chart, pack.positive_chart)))
        self.positive_endpoint_incidence_counts.index_add_(0, endpoints, torch.ones_like(endpoints))
        self.chart_positive_counts.index_add_(0, pack.positive_chart.long(), torch.ones_like(pack.positive_chart, dtype=torch.int64))
        charts = pack.negative_chart.reshape(-1);empty = ~pack.negative_present.reshape(-1)
        self.chart_negative_counts.index_add_(0, charts, torch.ones_like(charts))
        self.chart_empty_negative_counts.index_add_(0, charts[empty], torch.ones_like(charts[empty]))
        self.chart_negative_attempts.index_add_(0, charts, self.pending_statistics["attempts_by_event"].reshape(-1))

    def state_dict(self):
        result = super().state_dict()
        result["local_exposure"] = {key: getattr(self, key) for key in (
            "positive_endpoint_incidence_counts", "chart_positive_counts", "chart_negative_counts",
            "chart_empty_negative_counts", "chart_negative_attempts", "expected_empty_negative_probability")}
        return result

    def load_state_dict(self, state):
        super().load_state_dict(state)
        values = state["local_exposure"]
        if values["expected_empty_negative_probability"] != self.expected_empty_negative_probability:
            raise ValueError("Changed local empty-negative mass")
        for key, value in values.items():
            if isinstance(value, torch.Tensor):value = value.to(self.graph.targets.device)
            setattr(self, key, value)
