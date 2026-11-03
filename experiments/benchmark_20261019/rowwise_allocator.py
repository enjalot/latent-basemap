"""Exact-count role selection by seeded row priority and component ownership.

The allocator visits candidate rows in one seeded uniform permutation. The
first role that accepts a row owns its complete identity component; later
roles skip all remaining rows in that component. Only accepted rows are
returned, so an uneven component never forces a role-size overshoot.
"""
from __future__ import annotations

import numpy as np


class RoleAllocationCapacityError(ValueError):
    """Exact role could not be completed without splitting a component."""

    def __init__(self, *, role: str, requested: int, accepted_rows: np.ndarray,
                 cursor: int, candidate_count: int, owner_counts: dict[str, int],
                 completed_roles: dict[str, np.ndarray]):
        self.role = role
        self.requested = int(requested)
        self.accepted_rows = np.asarray(accepted_rows, dtype=np.int64).copy()
        self.accepted_count = int(len(self.accepted_rows))
        self.cursor = int(cursor)
        self.candidate_count = int(candidate_count)
        self.owner_counts = dict(owner_counts)
        self.completed_roles = {name: rows.copy() for name, rows in completed_roles.items()}
        super().__init__(
            f'cannot fill exact {role} size {requested}; accepted {self.accepted_count}, '
            f'candidate permutation exhausted at {cursor}/{candidate_count} rows')


class RowwiseComponentAllocator:
    """Allocate a single row permutation without splitting components.

    ``groups`` maps role names to primary-role ownership classes. Nested role
    sizes (for example train_512k/train_2m/train_4m) must use the same group.
    Passing ``row_order`` is intended for deterministic unit tests; production
    callers should use ``seed``.
    """

    def __init__(self, candidate_rows: np.ndarray, component_ids: np.ndarray,
                 *, seed: int = 20261019,
                 groups: dict[str, str] | None = None,
                 row_order: np.ndarray | None = None):
        rows = np.asarray(candidate_rows, dtype=np.int64)
        components = np.asarray(component_ids, dtype=np.int64)
        if rows.ndim != 1 or not len(rows) or np.any(rows < 0) or np.any(rows >= len(components)):
            raise ValueError('candidate rows must be a nonempty in-bounds vector')
        if len(np.unique(rows)) != len(rows):
            raise ValueError('candidate rows must be unique')
        if components.ndim != 1 or np.any(components < 0) or np.any(components >= len(components)):
            raise ValueError('component IDs must be source-aligned valid row indices')
        self.candidate_rows = rows
        if row_order is None:
            rng = np.random.default_rng(seed)
            self.order = rows[rng.permutation(len(rows))]
        else:
            order = np.asarray(row_order, dtype=np.int64)
            if order.ndim != 1 or len(order) != len(rows) or not np.array_equal(np.sort(order), np.sort(rows)):
                raise ValueError('test row_order must be a permutation of candidate_rows')
            self.order = order
        self.component_ids = components
        self.groups = groups or {
            'train_512k': 'train', 'train_2m': 'train', 'train_4m': 'train',
            'dev_queries': 'dev_queries', 'test_queries': 'test_queries',
            'ref_heldout': 'ref_heldout', 'proj_1m': 'projection',
            'proj_4m': 'projection', 'proj_8m': 'projection',
        }
        self.group_codes = {group: code for code, group in enumerate(dict.fromkeys(self.groups.values()))}
        self.owner = np.full(len(components), -1, dtype=np.int32)
        self.cursor = 0
        self.selected: dict[str, np.ndarray] = {}
        self.completed_roles: dict[str, np.ndarray] = {}
        self.group_counts: dict[str, int] = {group: 0 for group in self.group_codes}

    def take(self, count: int, role: str) -> np.ndarray:
        if role not in self.groups or count < 1:
            raise ValueError(f'unregistered role or nonpositive exact count: {role}={count}')
        group = self.groups[role]
        code = self.group_codes[group]
        accepted = np.empty(count, dtype=np.int64)
        written = 0
        while written < count and self.cursor < len(self.order):
            row = int(self.order[self.cursor])
            self.cursor += 1
            component = int(self.component_ids[row])
            owner = int(self.owner[component])
            if owner == -1:
                self.owner[component] = code
                owner = code
            if owner == code:
                accepted[written] = row
                written += 1
        if written != count:
            owner_counts = {
                name: int(np.count_nonzero(self.owner == code))
                for name, code in self.group_codes.items()
            }
            raise RoleAllocationCapacityError(
                role=role, requested=count, accepted_rows=accepted[:written],
                cursor=self.cursor, candidate_count=len(self.order),
                owner_counts=owner_counts, completed_roles=self.completed_roles)
        self.selected[role] = accepted
        self.completed_roles[role] = accepted.copy()
        self.group_counts[group] += count
        return accepted

    def take_nested(self, increments: list[tuple[str, int]]) -> dict[str, np.ndarray]:
        """Build exact cumulative prefixes for registered nested role series."""
        result: dict[str, np.ndarray] = {}
        prefixes: dict[str, np.ndarray] = {}
        for role, count in increments:
            group = self.groups.get(role)
            if group is None:
                raise ValueError(f'unregistered role: {role}')
            increment = self.take(count, role)
            prefix = np.concatenate((prefixes.get(group, np.empty(0, dtype=np.int64)), increment))
            prefixes[group] = prefix
            result[role] = prefix.copy()
            self.completed_roles[role] = prefix.copy()
        return result
