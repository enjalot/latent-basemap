"""Build auditable nested benchmark roles without copying embedding corpora.

Role arrays contain int64 indices into the source embedding store. Identity
keys and exact-vector digests are checked independently of audit labels; the
builder never opens embedding values, sealed query vectors, or results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .schema import ROLE_COUNTS, SCHEMA, validate_manifest
    from .rowwise_allocator import (RoleAllocationCapacityError,
                                    RowwiseComponentAllocator)
except ImportError:  # pragma: no cover
    from schema import ROLE_COUNTS, SCHEMA, validate_manifest
    from rowwise_allocator import (RoleAllocationCapacityError,
                                   RowwiseComponentAllocator)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _quota_for_count(total: int, label: int, labels: np.ndarray) -> int:
    index = int(np.searchsorted(labels, label))
    return total // len(labels) + int(index < total % len(labels))


def identity_components(row_ids: np.ndarray, family_keys: dict[str, np.ndarray],
                        vector_digests: np.ndarray) -> np.ndarray:
    """Connected components of equal stable IDs, family keys, and vectors.

    Zero-valued byte digests denote missing keys and are never joined. Every
    other duplicate is unioned, including transitive matches across key types.
    """
    ids = np.asarray(row_ids)
    digests = np.asarray(vector_digests)
    if ids.ndim != 1 or digests.ndim != 1 or ids.shape != digests.shape:
        raise ValueError("stable IDs and vector digests must be aligned vectors")
    n = len(ids)
    parent = np.arange(n, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def join_equal(keys: np.ndarray, label: str) -> None:
        keys = np.asarray(keys)
        if keys.ndim != 1 or len(keys) != n:
            raise ValueError(f"identity key {label} must align with stable IDs")
        # NumPy's fixed-width void dtype supports equality/sort but not the
        # ``>`` ufunc.  Keep the cheap already-sorted fast path for numeric and
        # string keys, and let byte-digest keys use the stable sort below.
        if n < 2 or (keys.dtype.kind != "V" and np.all(keys[1:] > keys[:-1])):
            return
        order = np.argsort(keys, kind="stable")
        ordered = keys[order]
        duplicates = ordered[1:] == ordered[:-1]
        if keys.dtype.kind in "SV":
            missing = np.void(bytes(keys.dtype.itemsize)) if keys.dtype.kind == "V" else b""
            duplicates &= ordered[1:] != missing
        positions = np.flatnonzero(duplicates) + 1
        if not len(positions):
            return
        starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        first_positions = starts[np.searchsorted(starts, positions, side="right") - 1]
        for a, b in zip(order[first_positions], order[positions]):
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

    join_equal(ids, "stable-row-id")
    for name in sorted(family_keys):
        join_equal(family_keys[name], name)
    join_equal(digests, "exact-vector-digest")
    # Flatten the union forest without Python work per corpus row.
    while True:
        compressed = parent[parent]
        if np.array_equal(parent, compressed):
            break
        parent[:] = compressed
    return parent


class _ComponentAllocator:
    """Assign components to primary groups using seeded per-stratum draws.

    With source labels, each boundary has exact floor/ceil quotas per source.
    A component is owned by the first primary group that accepts one of its
    rows; its other rows are reserved to that group, though they need not be
    selected. This conditions the source-stratified draw on component
    exclusions and allows exact row counts.
    """

    def __init__(self, rows: np.ndarray, component_ids: np.ndarray, seed: int,
                 source_labels: np.ndarray | None = None,
                 role_counts: dict[str, int] | None = None):
        rng = np.random.default_rng(seed)
        rows = np.asarray(rows, dtype=np.int64)
        self.component_ids = component_ids
        self.source_labels = None if source_labels is None else np.asarray(source_labels)
        self.role_counts = role_counts or {}
        self.cursors: dict[int, int] = {}
        self.source_orders: dict[int, np.ndarray] = {}
        self.owner = None
        self.selected_counts: dict[str, dict[int, int]] = {}
        self.group_codes = {"train": 0, "dev_queries": 1, "test_queries": 2,
                            "ref_heldout": 3, "projection": 4}
        self.role_groups = {
            "train_512k": "train", "train_2m": "train", "train_4m": "train",
            "dev_queries": "dev_queries", "test_queries": "test_queries",
            "ref_heldout": "ref_heldout", "proj_1m": "projection",
            "proj_4m": "projection", "proj_8m": "projection",
        }
        self.labels = np.empty(0, dtype=np.int64)
        self.role_source_counts: dict[str, dict[int, int]] = {}
        self.rowwise = None
        if self.source_labels is None:
            self.rowwise = RowwiseComponentAllocator(
                rows, component_ids, seed=seed, groups=self.role_groups)
            self.owner = self.rowwise.owner
            self.group_codes = self.rowwise.group_codes
            self._randomized_rows = None
            return
        else:
            if self.source_labels.ndim != 1 or len(self.source_labels) <= int(rows.max()):
                raise ValueError("source labels must align with source row indices")
            strata = np.unique(self.source_labels[rows])
            if len(strata) != 3:
                raise ValueError("equal-mixture selection requires exactly three source strata")
            self.labels = strata
            for label in strata:
                source_rows = rows[self.source_labels[rows] == label]
                self.source_orders[int(label)] = source_rows[rng.permutation(len(source_rows))]
                self.cursors[int(label)] = 0
            self.owner = np.full(len(component_ids), 255, dtype=np.uint8)
            self._randomized_rows = None
            return
        labels, first, inverse = np.unique(
            component_ids[self._randomized_rows], return_inverse=True, return_index=True
        )
        self.labels = labels
        self.group_order = np.argsort(inverse, kind="stable")
        self.sizes = np.bincount(inverse, minlength=len(labels)).astype(np.int64)
        self.offsets = np.r_[0, np.cumsum(self.sizes, dtype=np.int64)]
        self.priority = np.argsort(first, kind="stable")
        self.used = np.zeros(len(labels), dtype=np.bool_)

    def take(self, count: int, role: str) -> np.ndarray:
        if self.rowwise is not None:
            return self.rowwise.take(count, role)
        if self.source_labels is not None:
            return self._take_stratified(count, role)
        available = self.priority[~self.used[self.priority]]
        if count < 1:
            raise ValueError(f"role {role} must have a positive exact size")
        sizes = self.sizes[available]
        cumulative = np.cumsum(sizes, dtype=np.int64)
        prefix_count = int(np.searchsorted(cumulative, count, side="right"))
        chosen = available[:prefix_count].tolist()
        remaining = count - (int(cumulative[prefix_count - 1]) if prefix_count else 0)
        cursor = prefix_count
        while remaining:
            tail = available[cursor:]
            fitting_offsets = np.flatnonzero(self.sizes[tail] <= remaining)
            if not len(fitting_offsets):
                raise ValueError(
                    f"cannot fill exact {role} size {count}; residual={remaining} rows. "
                    "No whole family/vector components fit; enlarge the eligible pool."
                )
            offset = int(fitting_offsets[0])
            component = int(tail[offset])
            chosen.append(component)
            remaining -= int(self.sizes[component])
            cursor += offset + 1
        chosen_array = np.asarray(chosen, dtype=np.int64)
        self.used[chosen_array] = True
        chunks = [self.group_order[self.offsets[c]:self.offsets[c + 1]] for c in chosen]
        positions = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
        # group_order positions index the randomized row order; retain a compact
        # copy of that ordering through the flat position array below.
        return self.randomized_rows[positions]

    def _target_count(self, role: str) -> int:
        return int(self.role_counts[role])

    def _quota(self, total: int, label: int) -> int:
        """Deterministic floor/ceil thirds; lower numeric label gets remainder."""
        return _quota_for_count(total, label, self.labels)

    def _take_stratified(self, count: int, role: str) -> np.ndarray:
        if role not in self.role_groups or count < 1:
            raise ValueError(f"unregistered or nonpositive stratified role increment: {role}")
        group = self.role_groups[role]
        target = self._target_count(role)
        previous = self.selected_counts.setdefault(group, {int(k): 0 for k in self.labels})
        needs = {int(label): self._quota(target, int(label)) - previous[int(label)]
                 for label in self.labels}
        if any(value < 0 for value in needs.values()) or sum(needs.values()) != count:
            raise ValueError(f"invalid nested quota increment for {role}: {needs}, count={count}")
        code = self.group_codes[group]
        accepted: dict[int, list[int]] = {int(label): [] for label in self.labels}
        for label in self.labels:
            key = int(label)
            need = needs[key]
            order = self.source_orders[key]
            cursor = self.cursors[key]
            while need and cursor < len(order):
                row = int(order[cursor])
                cursor += 1
                component = int(self.component_ids[row])
                owner = int(self.owner[component])
                if owner == 255:
                    self.owner[component] = code
                elif owner != code:
                    continue
                accepted[key].append(row)
                need -= 1
            self.cursors[key] = cursor
            if need:
                self.selected_counts[group] = previous
                raise ValueError(
                    f"cannot fill exact {role} equal-source quota for source {key}: "
                    f"short by {need}; eligible rows are exhausted after component exclusions"
                )
        for key in accepted:
            previous[key] += len(accepted[key])
        counts_by_source = {int(label): self._quota(target, int(label))
                            for label in self.labels}
        self.role_source_counts[role] = counts_by_source
        source_rows = [np.asarray(accepted[int(label)], dtype=np.int64) for label in self.labels]
        shared = min(map(len, source_rows))
        interleaved = np.stack([source[:shared] for source in source_rows], axis=1).reshape(-1)
        if shared == len(source_rows[0]) == len(source_rows[1]) == len(source_rows[2]):
            return interleaved
        tail = np.concatenate([source[shared:] for source in source_rows])
        return np.concatenate((interleaved, tail))

    @property
    def randomized_rows(self) -> np.ndarray:
        return self._randomized_rows


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            np.save(f, np.asarray(array), allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _nested(allocator: _ComponentAllocator, increments: list[tuple[str, int]]) -> dict[str, np.ndarray]:
    roles: dict[str, np.ndarray] = {}
    prefix = np.empty(0, dtype=np.int64)
    for name, count in increments:
        prefix = np.concatenate((prefix, allocator.take(count, name)))
        roles[name] = prefix.copy()
        if allocator.rowwise is not None:
            allocator.rowwise.completed_roles[name] = prefix.copy()
    return roles


def _verify_bindings(identity_audit: dict[str, Any]) -> None:
    if identity_audit.get("status") not in ("verified", "verified_smoke"):
        raise ValueError("independent verified identity audit is required")
    sidecars = identity_audit.get("sidecars")
    if not isinstance(sidecars, list) or not sidecars:
        raise ValueError("identity audit must bind actual sidecar files")
    for entry in sidecars:
        path = Path(entry["path"])
        if not path.is_file() or sha256_file(path) != entry.get("sha256"):
            raise ValueError(f"identity sidecar binding failed: {path}")


def build_role_indices(*, dataset_id: str, output_dir: str | Path,
                       candidate_rows: np.ndarray, row_ids: np.ndarray,
                       family_keys: dict[str, np.ndarray], vector_digests: np.ndarray,
                       protected_rows: np.ndarray,
                       source: dict[str, Any], identity_audit: dict[str, Any],
                       protected_family_keys: dict[str, np.ndarray] | None = None,
                       protected_vector_digests: np.ndarray | None = None,
                       source_labels: np.ndarray | None = None,
                       source_label_names: dict[int, str] | None = None,
                       source_label_identity: dict[str, str] | None = None,
                       seed: int = 20261019,
                       role_counts: dict[str, int] | None = None) -> dict[str, Any]:
    """Write nine exact nested role-index arrays after ID/family/vector checks."""
    _verify_bindings(identity_audit)
    counts = dict(ROLE_COUNTS if role_counts is None else role_counts)
    if set(counts) != set(ROLE_COUNTS):
        raise ValueError("exactly the nine registered benchmark roles are required")
    if not dataset_id:
        raise ValueError("dataset_id is required")
    rows = np.asarray(candidate_rows, dtype=np.int64)
    ids = np.asarray(row_ids)
    digests = np.asarray(vector_digests)
    protected_idx = np.asarray(protected_rows, dtype=np.int64)
    strata = None if source_labels is None else np.asarray(source_labels)
    fams = {str(k): np.asarray(v) for k, v in family_keys.items()}
    external_families = {str(k): np.asarray(v) for k, v in (protected_family_keys or {}).items()}
    if protected_vector_digests is None:
        external_vector_sets: list[np.ndarray] = []
    elif isinstance(protected_vector_digests, (list, tuple)):
        external_vector_sets = [np.asarray(value) for value in protected_vector_digests]
    else:
        external_vector_sets = [np.asarray(protected_vector_digests)]
    if rows.ndim != 1 or ids.ndim != 1 or digests.ndim != 1 or ids.shape != digests.shape:
        raise ValueError("candidate rows, stable IDs, and vector digests must be vectors")
    if rows.size == 0 or np.any(rows < 0) or np.any(rows >= len(ids)):
        raise ValueError("candidate source row indices are empty or out of bounds")
    source_index_path = source.get("source_index_path")
    source_index_sha256 = source.get("source_index_sha256")
    if source_index_path:
        if not source_index_sha256 or sha256_file(source_index_path) != source_index_sha256:
            raise ValueError("candidate source index path/hash binding failed")
        bound_rows = np.load(source_index_path, mmap_mode="r", allow_pickle=False)
        if bound_rows.shape != rows.shape or not np.array_equal(bound_rows, rows):
            raise ValueError("candidate source index does not equal the executed candidate rows")
    if strata is not None and (strata.ndim != 1 or len(strata) != len(ids)):
        raise ValueError("source labels must be a one-dimensional source-aligned array")
    if strata is not None:
        if not source_label_identity or not source_label_identity.get("path") or not source_label_identity.get("sha256"):
            raise ValueError("source-balanced sampling requires a bound source-label path and SHA256")
        if sha256_file(source_label_identity["path"]) != source_label_identity["sha256"]:
            raise ValueError("source-label sidecar binding failed")
        if not any(entry.get("path") == source_label_identity["path"] and
                   entry.get("sha256") == source_label_identity["sha256"]
                   for entry in identity_audit["sidecars"]):
            raise ValueError("source-label sidecar is not included in the identity audit bindings")
    if len(rows) > 1 and not np.all(rows[1:] > rows[:-1]):
        if len(np.unique(rows)) != len(rows):
            raise ValueError("candidate source row indices must be unique")
    if not fams:
        raise ValueError("at least one source family-key column is required")
    for name, values in fams.items():
        if values.ndim != 1 or len(values) != len(ids):
            raise ValueError(f"family key {name} must be aligned one-dimensional data")
    if protected_idx.ndim != 1 or np.any(protected_idx < 0) or np.any(protected_idx >= len(ids)):
        raise ValueError("protected source row indices are out of bounds")
    for external_vectors in external_vector_sets:
        if external_vectors.ndim != 1 or (external_vectors.size and external_vectors.dtype != digests.dtype):
            raise ValueError("external protected vector digests must align in dtype with source digests")
    for name, values in external_families.items():
        if name not in fams or values.ndim != 1 or values.dtype != fams[name].dtype:
            raise ValueError(f"external protected family keys must match source family dtype/name: {name}")
    component_ids = identity_components(ids, fams, digests)
    direct_mask = np.isin(ids[rows], ids[protected_idx])
    direct_mask |= np.isin(digests[rows], digests[protected_idx])
    for name in fams:
        keys = fams[name][protected_idx]
        # Missing V16 keys never exclude rows.
        if keys.dtype.kind == "V":
            keys = keys[keys != np.void(bytes(keys.dtype.itemsize))]
        direct_mask |= np.isin(fams[name][rows], keys)
    # Components span the full identity universe, including rows outside the
    # candidate draw. Start from every protected row's component so a path can
    # pass through a non-candidate bridge (protected A -- family -- B -- vector
    # -- candidate C). Direct matching only the candidate subset would miss C.
    protected_components = np.unique(component_ids[protected_idx])
    # Retain this union explicitly as a consistency guard for any candidate
    # matches whose protected identity is represented by another row.
    protected_components = np.union1d(protected_components,
                                      np.unique(component_ids[rows[direct_mask]]))
    external_matches: dict[str, int] = {}
    external_components = np.empty(0, dtype=np.int64)
    for name, values in external_families.items():
        if values.dtype.kind == "V":
            values = values[values != np.void(bytes(values.dtype.itemsize))]
        matched_source = np.isin(fams[name], values)
        matched_candidates = np.isin(fams[name][rows], values)
        external_matches[f"family:{name}"] = int(np.count_nonzero(matched_candidates))
        external_matches[f"family:{name}:source_rows"] = int(np.count_nonzero(matched_source))
        external_components = np.union1d(external_components,
                                         np.unique(component_ids[matched_source]))
    for vector_index, external_vectors in enumerate(external_vector_sets):
        if not external_vectors.size:
            continue
        if external_vectors.dtype.kind == "V":
            external_vectors = external_vectors[
                external_vectors != np.void(bytes(external_vectors.dtype.itemsize))]
        matched_source = np.isin(digests, external_vectors)
        matched_candidates = np.isin(digests[rows], external_vectors)
        match_name = ("exact_vector_digest" if len(external_vector_sets) == 1 else
                      f"exact_vector_digest:{vector_index}")
        external_matches[match_name] = int(np.count_nonzero(matched_candidates))
        external_matches[f"{match_name}:source_rows"] = int(np.count_nonzero(matched_source))
        external_components = np.union1d(external_components,
                                         np.unique(component_ids[matched_source]))
    protected_components = np.union1d(protected_components, external_components)
    protected_mask = np.isin(component_ids[rows], protected_components)
    eligible_rows = rows[~protected_mask]
    if not len(eligible_rows):
        raise ValueError("protected family/vector closure leaves no eligible candidate rows")
    allocator = _ComponentAllocator(eligible_rows, component_ids, seed, strata, counts)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    roles: dict[str, np.ndarray] = {}
    try:
        roles.update(_nested(allocator, [
            ("train_512k", counts["train_512k"]),
            ("train_2m", counts["train_2m"] - counts["train_512k"]),
            ("train_4m", counts["train_4m"] - counts["train_2m"]),
        ]))
        for name in ("dev_queries", "test_queries", "ref_heldout"):
            roles[name] = allocator.take(counts[name], name)
        roles.update(_nested(allocator, [
            ("proj_1m", counts["proj_1m"]),
            ("proj_4m", counts["proj_4m"] - counts["proj_1m"]),
            ("proj_8m", counts["proj_8m"] - counts["proj_4m"]),
        ]))
    except RoleAllocationCapacityError as exc:
        completed = {}
        for name, values in exc.completed_roles.items():
            role_path = out / "allocation-failure" / f"{name}.source_rows.i64.npy"
            id_path = out / "allocation-failure" / f"{name}.stable_ids.npy"
            _atomic_npy(role_path, values)
            _atomic_npy(id_path, ids[values])
            completed[name] = {
                "rows_path": str(role_path), "rows_sha256": sha256_file(role_path),
                "stable_ids_path": str(id_path), "stable_ids_sha256": sha256_file(id_path),
                "exact_count": int(len(values)),
            }
        failure = {
            "schema": "latent-basemap-role-allocation-failure-v1",
            "status": "infeasible_exact_role_capacity",
            "dataset_id": dataset_id,
            "seed": seed,
            "ordering_id": "uniform-row-priority-component-ownership-v1",
            "candidate_row_count": int(len(rows)),
            "eligible_candidate_row_count": int(len(eligible_rows)),
            "candidate_permutation_count": int(exc.candidate_count),
            "final_permutation_cursor": int(exc.cursor),
            "attempted_role": exc.role,
            "attempted_exact_count": int(exc.requested),
            "accepted_uncommitted_rows_omitted": int(exc.accepted_count),
            "completed_exact_role_counts": {name: value["exact_count"]
                                             for name, value in completed.items()},
            "completed_exact_roles": completed,
            "component_owner_counts": exc.owner_counts,
            "source_manifest": source,
            "algorithm_sha256": {
                "data_rowwise_py": sha256_file(Path(__file__)),
                "rowwise_allocator_py": sha256_file(Path(__file__).with_name("rowwise_allocator.py")),
            },
            "all_requested_role_counts_exact": False,
            "no_complete_role_manifest_written": True,
            "test_embeddings_opened": False,
            "test_results_opened": False,
        }
        failure_path = out / "allocation-failure-receipt.json"
        failure_path.write_text(json.dumps(failure, indent=2, sort_keys=True) + "\n")
        raise
    for smaller, larger in (("train_512k", "train_2m"), ("train_2m", "train_4m"),
                            ("proj_1m", "proj_4m"), ("proj_4m", "proj_8m")):
        if not np.array_equal(roles[smaller], roles[larger][:len(roles[smaller])]):
            raise AssertionError(f"nested prefix invariant failed: {smaller} <= {larger}")
    used_components: set[int] = set()
    for name in ("train_4m", "dev_queries", "test_queries", "ref_heldout", "proj_8m"):
        components = set(component_ids[roles[name]].tolist())
        if used_components.intersection(components):
            raise AssertionError(f"family/vector components overlap at role {name}")
        used_components.update(components)
    for name, count in counts.items():
        if len(roles[name]) != count:
            raise AssertionError(f"role {name} has {len(roles[name])} rows, expected {count}")

    role_source_counts = {}
    if strata is not None:
        labels, label_counts = np.unique(strata[eligible_rows], return_counts=True)
        label_map = {int(key): str((source_label_names or {}).get(int(key), int(key)))
                     for key in labels}
        role_source_counts = {
            name: {label_map[int(key)]: int(np.count_nonzero(strata[values] == key))
                   for key in labels}
            for name, values in roles.items()
        }

    role_paths, role_hashes, role_id_paths, role_id_hashes = {}, {}, {}, {}
    role_component_paths, role_component_hashes = {}, {}
    for name, values in roles.items():
        path = out / f"{name}.source_rows.i64.npy"
        _atomic_npy(path, values)
        role_paths[name] = path.name
        role_hashes[name] = sha256_file(path)
        id_path = out / f"{name}.stable_ids.npy"
        _atomic_npy(id_path, ids[values])
        role_id_paths[name] = id_path.name
        role_id_hashes[name] = sha256_file(id_path)
        if name in ("dev_queries", "test_queries"):
            component_path = out / f"{name}.identity_components.source_rows.u64.npy"
            _atomic_npy(component_path, component_ids[values].astype(np.uint64, copy=False))
            role_component_paths[name] = component_path.name
            role_component_hashes[name] = sha256_file(component_path)
    source_identity = source.get("source_store_identity")
    vector_identity = None
    if source_identity is None and source.get("vector_manifest_path"):
        vector_identity = {key: source[key] for key in (
            "vector_manifest_path", "vector_manifest_sha256",
            "vector_receipt_path", "vector_receipt_sha256")}
    identity_payload_obj = {
        "dataset_id": dataset_id,
        "source_store_identity": source_identity if source_identity is not None else vector_identity,
        "role_array_sha256": role_hashes, "role_id_sha256": role_id_hashes,
        "role_sizes": counts, "seed": seed,
    }
    if source_index_path:
        identity_payload_obj["source_index_identity"] = {
            "path": str(Path(source_index_path).resolve()),
            "sha256": source_index_sha256,
        }
    if strata is None:
        identity_payload_obj["ordering_id"] = "uniform-row-priority-component-ownership-v1"
        identity_payload_obj["allocation_code_sha256"] = sha256_file(Path(__file__))
        identity_payload_obj["rowwise_allocator_code_sha256"] = sha256_file(
            Path(__file__).with_name("rowwise_allocator.py"))
    if strata is not None:
        identity_payload_obj["source_label_identity"] = source_label_identity
        identity_payload_obj["source_label_names"] = {
            str(key): str(value) for key, value in (source_label_names or {}).items()
        }
        identity_payload_obj["allocation_code_sha256"] = sha256_file(Path(__file__))
    # The OpenAlex v1 manifest ID is already consumed by downstream fits and
    # audits. Preserve that exact payload; new manifests additionally bind the
    # transitive component selectors used by query reporting.
    if dataset_id != "openalex-denseon":
        identity_payload_obj["role_identity_component_sha256"] = role_component_hashes
    identity_payload = json.dumps(identity_payload_obj, sort_keys=True, separators=(",", ":")).encode()
    manifest_id = hashlib.sha256(identity_payload).hexdigest()
    manifest = {
        "schema": SCHEMA, "dataset_id": dataset_id,
        "manifest_id": manifest_id,
        "identity_status": identity_audit["status"],
        "source": source, "role_sizes": counts,
        "role_arrays": role_paths, "role_array_sha256": role_hashes,
        "role_id_arrays": role_id_paths, "role_id_sha256": role_id_hashes,
        "role_identity_component_arrays": role_component_paths,
        "role_identity_component_sha256": role_component_hashes,
        "role_array_dtype": "int64 source embedding-store row indices",
        "role_id_array_dtype": str(ids.dtype),
        "source_store_identity": source.get("source_store_identity"),
        "role_policy": {
            "seed": seed,
            "ordering_id": ("uniform-row-priority-component-ownership-v1" if strata is None else
                            "source-stratified-row-priority-component-ownership-v1"),
            "ordering": ("one seeded NumPy PCG64 permutation of eligible rows; roles consume exact rows in priority order; the first accepted row assigns its identity component to that primary role; later roles skip rows owned by other roles; unselected component rows remain reserved to their owner" if strata is None else
                         "seeded per-source NumPy PCG64 permutations; exact floor/ceil source quotas at every role boundary; each component is owned by the first primary role accepting one row, and other rows are reserved to that owner; infeasible quotas fail closed"),
            "family_and_vector_rule": "transitive closure of equal stable row IDs, family keys, and exact-vector digests",
            "test_embeddings_opened": False, "test_results_opened": False,
            "source_label_identity": source_label_identity,
            "allocation_code_sha256": sha256_file(Path(__file__)),
            "rowwise_allocator_code_sha256": (
                sha256_file(Path(__file__).with_name("rowwise_allocator.py"))
                if strata is None else None),
        },
        "identity_audit": identity_audit,
        "selection_receipt": {
            "candidate_row_count": int(len(rows)),
            "protected_component_count": int(len(protected_components)),
            "protected_rows_excluded_by_component_closure": int(np.count_nonzero(protected_mask)),
            "external_protected_identity_matches": external_matches,
            "external_protected_component_count": int(len(external_components)),
            "eligible_candidate_row_count": int(len(eligible_rows)),
            "unique_component_count": int(np.unique(component_ids[eligible_rows]).size),
            "source_balanced_sampling": (None if strata is None else {
                "policy": "seeded uniform-without-replacement row permutations within each source; exact floor/ceil quota per source at every registered boundary; component ownership is cross-source and disjoint across primary roles; unselected rows of a component stay reserved to its owner. Sampling is conditional on protected and cross-role component exclusions, not iid.",
                "eligible_rows_by_source": {label_map[int(key)]: int(value)
                                            for key, value in zip(labels, label_counts)},
                "role_rows_by_source": role_source_counts,
                "source_labels": {str(key): str(value) for key, value in (source_label_names or {}).items()},
                "boundary_quotas": {
                    role: {label_map[int(key)]: _quota_for_count(count, int(key), labels)
                           for key in labels}
                    for role, count in counts.items()
                },
                "component_owner_codes": allocator.group_codes,
                "component_owner_counts": (None if allocator.owner is None else {
                    name: int(np.count_nonzero(allocator.owner == code))
                    for name, code in allocator.group_codes.items()
                }),
                "algorithm_code_sha256": sha256_file(Path(__file__)),
                "source_label_identity": source_label_identity,
                "sampling_claim": "conditional stratified uniform-without-replacement under registered protection and component ownership",
            }),
            "rowwise_sampling": (None if strata is not None else {
                "policy": "seeded uniform row priority, conditional on registered protection and component ownership; primary roles receive exact rows, never whole-component overshoots; unselected rows stay reserved to their owner's role",
                "ordering_id": "uniform-row-priority-component-ownership-v1",
                "candidate_order_sha256": hashlib.sha256(
                    np.asarray(allocator.rowwise.order, dtype="<i8").tobytes()).hexdigest(),
                "permutation_cursor_final": int(allocator.rowwise.cursor),
                "component_owner_codes": allocator.rowwise.group_codes,
                "component_owner_counts": {
                    name: int(np.count_nonzero(allocator.rowwise.owner == code))
                    for name, code in allocator.rowwise.group_codes.items()
                },
                "sampling_claim": "uniform seeded row priority conditional on protection and prior component ownership; not iid",
                "algorithm_code_sha256": sha256_file(Path(__file__).with_name("rowwise_allocator.py")),
            }),
            "all_role_counts_exact": True, "all_roles_component_disjoint": True,
            "nested_prefixes_verified": True,
        },
    }
    if vector_identity is not None:
        manifest["source_vector_identity"] = vector_identity
    validate_manifest(manifest, require_verified=True)
    tmp = out / ".manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, out / "manifest.json")
    return manifest


def global_source_row_indices(row_ids: np.ndarray) -> np.ndarray:
    """Convert global positional IDs to source indices without bit reinterpretation."""
    values = np.asarray(row_ids)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError("global source row IDs must be a one-dimensional integer array")
    if values.size and int(values.max()) > np.iinfo(np.int64).max:
        raise ValueError("global source row IDs exceed the supported int64 selector range")
    return values.astype(np.int64, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text())
    arrays = {name: np.load(path, mmap_mode="r", allow_pickle=False)
              for name, path in spec["identity_array_paths"].items()}
    if spec.get("global_source_rows"):
        # The ordered global row number is the stable ID for stores without a
        # separate source identifier. Signed selector indices share the
        # uint64 identity sidecar's memory-mapped bytes.
        row_ids = np.load(spec["source"]["row_id_path"], mmap_mode="r", allow_pickle=False)
        candidate_rows = global_source_row_indices(row_ids)
    else:
        candidate_rows = np.load(spec["candidate_rows_path"], mmap_mode="r", allow_pickle=False)
        row_ids = arrays["row_ids"]
    protected_rows = [np.load(spec["protected_rows_path"], mmap_mode="r", allow_pickle=False)]
    for path in spec.get("additional_protected_rows_paths", []):
        if str(path).endswith(".bin"):
            protected_rows.append(np.fromfile(path, dtype="<u8").astype(np.int64, copy=False))
        else:
            protected_rows.append(np.load(path, mmap_mode="r", allow_pickle=False))
    protected_rows = (protected_rows[0] if len(protected_rows) == 1 else
                      np.concatenate(protected_rows))
    manifest = build_role_indices(
        dataset_id=spec["dataset_id"], output_dir=args.output,
        candidate_rows=candidate_rows,
        row_ids=row_ids, family_keys={k: arrays[v] for k, v in spec["family_key_arrays"].items()},
        vector_digests=arrays["vector_digests"],
        protected_rows=protected_rows,
        source=spec["source"], identity_audit=spec["identity_audit"],
        protected_family_keys={k: np.load(p, mmap_mode="r", allow_pickle=False)
                               for k, p in spec.get("protected_family_key_arrays", {}).items()},
        protected_vector_digests=(
            [np.load(path, mmap_mode="r", allow_pickle=False)
             for path in spec["protected_vector_digests_paths"]]
            if spec.get("protected_vector_digests_paths") else
            (None if not spec.get("protected_vector_digests_path") else
             np.load(spec["protected_vector_digests_path"], mmap_mode="r", allow_pickle=False))),
        source_labels=(None if not spec.get("source_labels_path") else
                       np.load(spec["source_labels_path"], mmap_mode="r", allow_pickle=False)),
        source_label_names={int(k): v for k, v in spec.get("source_label_names", {}).items()},
        source_label_identity=spec.get("source_label_identity"),
        seed=spec.get("seed", 20261019), role_counts=spec.get("role_counts"),
    )
    print(json.dumps({"dataset_id": manifest["dataset_id"], "role_arrays": manifest["role_arrays"]}, indent=2))


if __name__ == "__main__":
    main()
