"""Manager's independent role audit using identity-edge label propagation.

This never reads embedding payloads or sealed outcomes. Unlike the allocator's
union-find, it propagates role bits across duplicate-key edges over the entire
source universe, including non-candidate bridge rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def identity_paths(identity):
    """Normalize the two registered identity schemas without guessing sources."""
    def path_of(value):
        return value if isinstance(value, str) else value["path"]
    family = identity["family_ids"]
    families = ({"family": family} if isinstance(family, str) else
                {name: path_of(value) for name, value in family.items()})
    return families, path_of(identity["exact_vector_digests"]), path_of(identity["protected_exclusions"])


def protected_arrays(identity, bound_files, source_rows, verify):
    """Load every explicitly declared protected selector, never inferred files.

    Historical exclusions may be consolidated or listed as additional arrays.
    Both forms seed protection over the full identity universe, including rows
    outside the candidate pool. Every additional declaration must agree with
    its sidecar hash before its values can be used.
    """
    declared = identity["protected_exclusions"]
    entries = ([{"path": declared}] if isinstance(declared, str) else
               [declared, *declared.get("additional_paths", [])])
    arrays = []
    for entry in entries:
        path = str(Path(entry["path"]).resolve())
        if path not in bound_files:
            raise ValueError(f"protected selector lacks a bound file digest: {path}")
        if "sha256" in entry:
            verify(path, entry["sha256"])
        rows = np.load(path, mmap_mode="r", allow_pickle=False)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu"
                or (len(rows) and (rows.min() < 0 or rows.max() >= source_rows))):
            raise ValueError(f"protected selector is not a valid full-source row array: {path}")
        arrays.append(rows)
    return arrays


def evidence_bindings(value):
    """Read hash pairs in a bound evidence document, without traversing links."""
    if isinstance(value, dict):
        if "path" in value and "sha256" in value:
            yield value["path"], value["sha256"]
        for key, item in value.items():
            if key.endswith("_path") and key[:-5] + "_sha256" in value:
                yield item, value[key[:-5] + "_sha256"]
            if isinstance(item, (dict, list)):
                yield from evidence_bindings(item)
    elif isinstance(value, list):
        for item in value:
            yield from evidence_bindings(item)


def component_labels(n, edges):
    labels = np.arange(n, dtype=np.uint32 if n < 2**32 else np.uint64)
    active = _active_selector(n, edges)
    for iteration in range(1, 1001):
        before = labels[active].copy()
        for left, right in edges:
            np.minimum.at(labels, left, labels[right])
            np.minimum.at(labels, right, labels[left])
        if np.array_equal(before, labels[active]):
            return labels, iteration
    raise RuntimeError("identity component propagation did not converge")


def key_edges(keys):
    # Full-source global row IDs can contain hundreds of millions of already
    # unique monotone integers. Prove that property in bounded chunks before
    # allocating an unnecessary full argsort and sorted-value copy.
    if keys.dtype.kind in 'iu' and all(
            np.all(keys[start + 1:min(start + 1_000_001, len(keys))] >
                   keys[start:min(start + 1_000_000, len(keys) - 1)])
            for start in range(0, max(0, len(keys) - 1), 1_000_000)):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    equal = sorted_keys[1:] == sorted_keys[:-1]
    if keys.dtype.kind in "SV":
        missing = np.void(bytes(keys.dtype.itemsize)) if keys.dtype.kind == "V" else b""
        equal &= sorted_keys[1:] != missing
    positions = np.flatnonzero(equal) + 1
    starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
    roots = starts[np.searchsorted(starts, positions, side="right") - 1]
    return order[roots], order[positions]


def _active_selector(n, edges):
    # Dense duplicate corpora need less memory for a complete label snapshot
    # than for concatenating and uniquing both endpoints of every edge.
    if sum(len(left) + len(right) for left, right in edges) >= n // 2:
        return slice(None)
    arrays = [array for pair in edges for array in pair if len(array)]
    return np.unique(np.concatenate(arrays)) if arrays else np.empty(0, dtype=np.int64)


def propagate(labels, edges):
    active = _active_selector(len(labels), edges)
    iterations = 0
    while True:
        before = labels[active].copy()
        for left, right in edges:
            np.bitwise_or.at(labels, left, labels[right])
            np.bitwise_or.at(labels, right, labels[left])
        iterations += 1
        if np.array_equal(before, labels[active]):
            return iterations
        if iterations > 1000:
            raise RuntimeError("identity label propagation did not converge")


def seed_external_keys(labels, source_keys, protected_keys, chunk_rows=1_000_000):
    """Seed protection over the full source, with bounded membership workspace.

    The independent auditor deliberately uses sorted-key lookup, rather than
    the allocator's np.isin/component membership path. Missing byte keys are
    not identities, including when supplied by an external quarantine.
    """
    if (source_keys.ndim != 1 or len(source_keys) != len(labels)
            or protected_keys.ndim != 1 or protected_keys.dtype != source_keys.dtype):
        raise ValueError("external protection keys must match the full source dtype")
    if chunk_rows < 1:
        raise ValueError("membership chunk must be positive")
    protected = np.unique(protected_keys)
    if protected.dtype.kind in "SV":
        missing = np.void(bytes(protected.dtype.itemsize)) if protected.dtype.kind == "V" else b""
        protected = protected[protected != missing]
    count = 0
    if not len(protected):
        return count
    for start in range(0, len(source_keys), chunk_rows):
        values = source_keys[start:start + chunk_rows]
        positions = np.searchsorted(protected, values)
        present = positions < len(protected)
        present[present] &= protected[positions[present]] == values[present]
        labels[start:start + len(values)][present] |= 32
        count += int(present.sum())
    return count


def replay_row_priority(candidate_rows, protected_labels, components, roles, seed,
                        chunk_rows=1_000_000):
    """Independently replay row sampling with vectorized component exclusion.

    The producer accepts rows one at a time and assigns owner codes. This
    auditor instead filters the remaining permutation against the union of
    components consumed by earlier primary roles. It never imports the
    producer's allocator. Role arrays are selectors only, including test.
    """
    rows = np.asarray(candidate_rows)
    eligible = rows[(protected_labels[rows] & 32) == 0]
    order = eligible[np.random.default_rng(seed).permutation(len(eligible))]
    blocked = np.zeros(len(components), dtype=bool)
    cursor = 0
    checked = {}
    projection_role = next(role for role in ('proj_8m', 'proj_4m', 'proj_1m') if role in roles)
    for role in ('train_4m', 'dev_queries', 'test_queries', 'ref_heldout', projection_role):
        actual = np.asarray(roles[role])
        expected = np.empty(len(actual), dtype=order.dtype)
        written = 0
        while written < len(expected) and cursor < len(order):
            batch = order[cursor:cursor + chunk_rows]
            positions = np.flatnonzero(~blocked[components[batch]])
            keep = min(len(positions), len(expected) - written)
            expected[written:written + keep] = batch[positions[:keep]]
            written += keep
            if keep and written == len(expected):
                cursor += int(positions[keep - 1]) + 1
            else:
                cursor += len(batch)
        match = written == len(actual) and np.array_equal(expected, actual)
        checked[role] = {'expected_count': len(actual), 'accepted_count': written,
                         'ordered_rows_match': bool(match), 'permutation_cursor': cursor}
        if written:
            blocked[components[expected[:written]]] = True
    return {'policy': 'uniform-row-priority-component-ownership-v1',
            'status': 'passed' if all(item['ordered_rows_match'] for item in checked.values()) else 'failed',
            'seed': int(seed), 'eligible_rows': len(eligible), 'roles': checked}


def replay_source_priority(candidate_rows, protected_labels, components, roles,
                           source_labels, seed, chunk_rows=1_000_000):
    """Replay equal-source sampling using groupwise vectorized exclusions."""
    rows = np.asarray(candidate_rows)
    eligible = rows[(protected_labels[rows] & 32) == 0]
    levels = np.unique(source_labels[eligible])
    if len(levels) != 3:
        raise ValueError('equal-source replay requires three eligible strata')
    rng = np.random.default_rng(seed)
    orders, cursors = {}, {}
    for level in levels:
        source_rows = eligible[source_labels[eligible] == level]
        orders[int(level)] = source_rows[rng.permutation(len(source_rows))]
        cursors[int(level)] = 0
    blocked = np.zeros(len(components), dtype=bool)
    checked = {}
    groups = [('train_512k', 'train_2m', 'train_4m'), ('dev_queries',),
              ('test_queries',), ('ref_heldout',), ('proj_1m', 'proj_4m', 'proj_8m')]
    for group in groups:
        size = len(roles[group[-1]])
        selected = {}
        for index, level in enumerate(levels):
            key = int(level)
            quota = size // 3 + int(index < size % 3)
            accepted = np.empty(quota, dtype=rows.dtype)
            written = 0
            cursor, order = cursors[key], orders[key]
            while written < quota and cursor < len(order):
                batch = order[cursor:cursor + chunk_rows]
                positions = np.flatnonzero(~blocked[components[batch]])
                keep = min(len(positions), quota - written)
                accepted[written:written + keep] = batch[positions[:keep]]
                written += keep
                cursor += int(positions[keep - 1]) + 1 if keep and written == quota else len(batch)
            if written != quota:
                raise ValueError(f'equal-source replay exhausted {group[-1]} source {key}')
            selected[key] = accepted
            cursors[key] = cursor
        previous = [0, 0, 0]
        prefix = np.empty(0, dtype=rows.dtype)
        for role in group:
            size = len(roles[role])
            totals = [size // 3 + int(index < size % 3) for index in range(3)]
            increments = [selected[int(level)][previous[index]:totals[index]]
                          for index, level in enumerate(levels)]
            shared = min(map(len, increments))
            interleaved = np.stack([value[:shared] for value in increments], axis=1).reshape(-1)
            tail = np.concatenate([value[shared:] for value in increments])
            prefix = np.concatenate((prefix, interleaved, tail))
            checked[role] = {'expected_count': size,
                             'ordered_rows_match': bool(np.array_equal(prefix, roles[role]))}
            previous = totals
        for values in selected.values():
            blocked[components[values]] = True
    return {'status': 'passed' if all(value['ordered_rows_match'] for value in checked.values()) else 'failed',
            'policy': 'source-balanced-row-priority-component-ownership',
            'seed': int(seed), 'roles': checked,
            'final_per_source_cursors': {str(key): value for key, value in cursors.items()}}


def audit(manifest_path, output_path):
    started = time.perf_counter()
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text())
    identity = manifest["identity_audit"]
    failures = []
    bound_files = {}
    def verify(file_path, expected):
        key = str(Path(file_path).resolve())
        digest = bound_files.get(key) or file_sha(key)
        bound_files[key] = digest
        if digest != expected:
            failures.append(f"identity evidence hash mismatch: {key}")
    for entry in identity["sidecars"]:
        verify(entry["path"], entry["sha256"])
    if identity.get("evidence_path"):
        verify(identity["evidence_path"], identity["evidence_sha256"])
        for file_path, digest in evidence_bindings(json.loads(Path(identity["evidence_path"]).read_text())):
            verify(file_path, digest)
    family_paths, vector_path, protected_path = identity_paths(identity)
    for file_path in [*family_paths.values(), vector_path, protected_path]:
        if str(Path(file_path).resolve()) not in bound_files:
            raise ValueError(f"identity input lacks a bound file digest: {file_path}")
    ids = np.load(manifest["source"]["row_id_path"], mmap_mode="r")
    if manifest["source"].get("source_index_path"):
        candidates = np.load(manifest["source"]["source_index_path"], mmap_mode="r")
        candidate_mask = np.zeros(len(ids), dtype=bool)
        candidate_mask[candidates] = True
    else:
        if manifest["selection_receipt"]["candidate_row_count"] != len(ids):
            raise ValueError("non-full candidate universe lacks a source index")
        candidate_mask = np.ones(len(ids), dtype=bool)
        candidates = np.arange(len(ids), dtype=np.uint32 if len(ids) < 2**32 else np.uint64)
    protected = protected_arrays(identity, bound_files, len(ids), verify)
    roles = {}
    for role, filename in manifest["role_arrays"].items():
        role_path = path.parent / filename
        values = np.load(role_path, mmap_mode="r")
        role_ids_path = path.parent / manifest["role_id_arrays"][role]
        role_ids = np.load(role_ids_path, mmap_mode="r")
        if file_sha(role_path) != manifest["role_array_sha256"][role]:
            failures.append(f"selector hash mismatch: {role}")
        if file_sha(role_ids_path) != manifest["role_id_sha256"][role]:
            failures.append(f"stable ID hash mismatch: {role}")
        if len(values) != manifest["role_sizes"][role] or len(np.unique(values)) != len(values):
            failures.append(f"count or uniqueness mismatch: {role}")
        if len(np.unique(role_ids)) != len(role_ids):
            failures.append(f"stable IDs are not unique within role: {role}")
        if not np.array_equal(ids[values], role_ids):
            failures.append(f"source to stable ID join mismatch: {role}")
        if not candidate_mask[values].all():
            failures.append(f"non-candidate row selected: {role}")
        roles[role] = values
    for small, large in [("train_512k", "train_2m"), ("train_2m", "train_4m"),
                         ("proj_1m", "proj_4m"), ("proj_4m", "proj_8m")]:
        if large not in roles:
            continue
        if not np.array_equal(roles[small], roles[large][:len(roles[small])]):
            failures.append(f"non-nested roles: {small}, {large}")
    strata_audit = None
    sampling = manifest["selection_receipt"].get("source_balanced_sampling")
    if sampling:
        entry = sampling["source_label_identity"]
        verify(entry["path"], entry["sha256"])
        strata = np.load(entry["path"], mmap_mode="r", allow_pickle=False)
        if strata.shape != ids.shape:
            raise ValueError("source strata do not cover the full source universe")
        names = {int(key): value for key, value in sampling["source_labels"].items()}
        levels = sorted(names)
        if len(levels) != 3:
            raise ValueError("registered MiniLM equal mixture must have three sources")
        measured = {}
        for role, rows in roles.items():
            found_levels, counts = np.unique(strata[rows], return_counts=True)
            if not set(map(int, found_levels)).issubset(names):
                failures.append(f"unregistered source stratum: {role}")
                continue
            measured[role] = {names[key]: int(np.count_nonzero(strata[rows] == key)) for key in levels}
            expected = {names[key]: len(rows) // 3 + int(index < len(rows) % 3)
                        for index, key in enumerate(levels)}
            if (measured[role] != expected
                    or measured[role] != sampling["role_rows_by_source"][role]
                    or expected != sampling["boundary_quotas"][role]):
                failures.append(f"equal-source quota mismatch: {role}")
        fitted = strata[roles["train_512k"][:4096]]
        prefix_counts = {names[key]: int(np.count_nonzero(fitted == key)) for key in levels}
        if max(prefix_counts.values()) - min(prefix_counts.values()) > 1:
            failures.append("first fitted-query prefix is not source-balanced")
        strata_audit = {"role_rows_by_source": measured, "fitted_query_prefix_counts": prefix_counts}
    from .schema import ROLE_COUNTS
    missing = set(ROLE_COUNTS) - set(roles)
    if missing:
        # Only the measured Wikipedia projection shortfall is qualified as a
        # partial production assignment. Smaller panels retain exact counts.
        if (missing != {'proj_8m'} or manifest.get('missing_roles') != ['proj_8m']
                or manifest.get('unavailable_training_sizes') != [4000000]
                or manifest.get('schema') != 'latent-basemap-benchmark-partial-roles-v1'):
            raise ValueError('unqualified missing production roles')
        if any(len(rows) != ROLE_COUNTS[role] for role, rows in roles.items()):
            raise ValueError('partial role manifest changes a registered exact count')
    projection_role = 'proj_8m' if 'proj_8m' in roles else 'proj_4m'
    primary = ["train_4m", "dev_queries", "test_queries", "ref_heldout", projection_role]
    labels = np.zeros(len(ids), dtype=np.uint8)
    for index, role in enumerate(primary):
        labels[roles[role]] |= 1 << index
    for protected_rows in protected:
        labels[protected_rows] |= 32
    keys = {"stable_id": ids}
    keys.update({name: np.load(value, mmap_mode="r") for name, value in family_paths.items()})
    keys["exact_vector"] = np.load(vector_path, mmap_mode="r")
    if any(len(value) != len(ids) for value in keys.values()):
        raise ValueError("identity sidecars do not cover the full source universe")
    external_matches = {}
    external = identity.get("external_protected_keys", {})
    external_entries = []
    for name, entry in external.get("families", {}).items():
        if name not in family_paths:
            raise ValueError(f"external protected family has no source key column: {name}")
        external_entries.append((f"family:{name}", keys[name], entry))
    for index, entry in enumerate(external.get("vectors", [])):
        external_entries.append((f"exact_vector:{index}", keys["exact_vector"], entry))
    for name, source_keys, entry in external_entries:
        file_path = str(Path(entry["path"]).resolve())
        if file_path not in bound_files:
            raise ValueError(f"external protected keys lack a sidecar binding: {file_path}")
        verify(file_path, entry["sha256"])
        protected_keys = np.load(file_path, mmap_mode="r", allow_pickle=False)
        external_matches[name] = seed_external_keys(labels, source_keys, protected_keys)
    edges = [key_edges(value) for value in keys.values()]
    iterations = propagate(labels, edges)
    role_bits = labels & 31
    overlapping = (role_bits & (role_bits - np.uint8(1))) != 0
    protected_overlap = ((labels & 32) != 0) & (role_bits != 0)
    if overlapping.any():
        failures.append(f"cross-role identity closure: {int(overlapping.sum())} source rows")
    if protected_overlap.any():
        failures.append(f"protected identity closure: {int(protected_overlap.sum())} source rows")
    query_groups = {}
    sampling_replay = None
    source_sampling_replay = None
    rowwise = manifest.get('role_policy', {}).get('ordering_id') == 'uniform-row-priority-component-ownership-v1'
    if manifest.get("role_identity_component_arrays") or rowwise or strata_audit:
        components, group_iterations = component_labels(len(ids), edges)
        for role, filename in manifest.get("role_identity_component_arrays", {}).items():
            group_path = path.parent / filename
            verify(group_path, manifest["role_identity_component_sha256"][role])
            groups = np.load(group_path, mmap_mode="r")
            if not np.array_equal(groups, components[roles[role]]):
                failures.append(f"query component identity mismatch: {role}")
            _, counts = np.unique(groups, return_counts=True)
            query_groups[role] = {"path": str(group_path), "sha256": file_sha(group_path),
                                  "components": len(counts), "repeated_components": int((counts > 1).sum()),
                                  "largest_query_component": int(counts.max()),
                                  "resampling_unit": "family" if np.any(counts > 1) else "query",
                                  "propagation_iterations": group_iterations}
        if rowwise:
            sampling_replay = replay_row_priority(candidates, labels, components, roles,
                                                  manifest['role_policy']['seed'])
            if sampling_replay['status'] != 'passed':
                failures.append('seeded row-priority allocation replay mismatch')
        if strata_audit:
            source_sampling_replay = replay_source_priority(candidates, labels, components,
                                                            roles, strata, manifest['role_policy']['seed'])
            if source_sampling_replay['status'] != 'passed':
                failures.append('source-balanced row-priority allocation replay mismatch')
        fitted_rows = roles['train_512k'][:4096]
        fitted_groups = components[fitted_rows].astype(np.uint64)
        fitted_path = Path(output_path).with_suffix('.fitted-query-components.u64.npy')
        if fitted_path.exists():
            raise FileExistsError(f'refusing to replace fitted-query audit sidecar: {fitted_path}')
        np.save(fitted_path, fitted_groups, allow_pickle=False)
        _, fitted_counts = np.unique(fitted_groups, return_counts=True)
        query_groups['fitted_queries'] = {
            'path': str(fitted_path.resolve()), 'sha256': file_sha(fitted_path),
            'source_role': 'train_512k', 'prefix_count': len(fitted_rows),
            'parent_selector_sha256': manifest['role_array_sha256']['train_512k'],
            'parent_ids_sha256': manifest['role_id_sha256']['train_512k'],
            'components': len(fitted_counts), 'repeated_components': int((fitted_counts > 1).sum()),
            'largest_query_component': int(fitted_counts.max()),
            'resampling_unit': 'family' if np.any(fitted_counts > 1) else 'query',
            'propagation_iterations': group_iterations,
        }
    result = {
        "schema": "benchmark-manager-independent-role-audit-v1",
        "manifest_path": str(path), "manifest_sha256": file_sha(path),
        "manifest_id": manifest["manifest_id"],
        "status": "passed" if not failures else "failed", "failures": failures,
        "role_counts": {key: len(value) for key, value in roles.items()},
        "primary_rows": sum(len(roles[name]) for name in primary),
        "missing_roles": sorted(missing),
        "unavailable_training_sizes": manifest.get('unavailable_training_sizes', []),
        "identity_edges": {name: len(pair[0]) for name, pair in zip(keys, edges)},
        "identity_propagation_iterations": iterations,
        "protected_eligible_rows": int(((labels & 32 != 0) & candidate_mask).sum()),
        "external_protected_direct_source_matches": external_matches,
        "source_rows_with_cross_role_closure": int(overlapping.sum()),
        "source_rows_with_protected_role_closure": int(protected_overlap.sum()),
        "checked_sidecars": [{"path": key, "sha256": value} for key, value in bound_files.items()],
        "query_identity_groups": query_groups,
        "source_strata_audit": strata_audit,
        "row_priority_replay": sampling_replay,
        "source_priority_replay": source_sampling_replay,
        "sealed_test_access": "IDs and selectors only; no embedding values, labels or scores",
        "seconds": time.perf_counter() - started,
    }
    Path(output_path).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: result[key] for key in ["status", "failures", "primary_rows", "identity_edges", "seconds"]}))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    audit(args.manifest, args.output)
