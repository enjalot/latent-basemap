"""Small, checked transformations for registered score scheduler specs."""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Sequence

from pathlib import Path

import numpy as np

try:
    from .metrics import _registered_reference_roles
except ImportError:  # pragma: no cover - direct script imports
    from metrics import _registered_reference_roles


_SELECTOR_FLAGS = {"--query-source-role", "--query-source-prefix-rows", "--reference-source-role"}


def set_source_selectors(argv: Sequence[str], *, panel: str, query_role: str,
                         query_prefix_rows: int | None = None) -> list[str]:
    """Return argv with exactly the registered ordered source selectors.

    Existing selector occurrences are removed as flag/value pairs before the
    canonical selector block is inserted immediately before ``--source-metric``.
    This avoids accidental duplicate role flags when deriving fresh specs.
    """
    args = list(argv)
    if not args or "--source-metric" not in args:
        raise ValueError("score argv must contain --source-metric")
    if query_role == "fitted_train_prefix4096":
        if query_prefix_rows != 4096:
            raise ValueError("fitted query selector requires the registered 4096-row prefix")
        source_role = "train_512k"
    else:
        if query_prefix_rows is not None:
            raise ValueError("query prefixes are only registered for fitted_train_prefix4096")
        source_role = query_role

    references = _registered_reference_roles(panel)
    cleaned: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token in _SELECTOR_FLAGS:
            if index + 1 >= len(args):
                raise ValueError(f"selector flag lacks a value: {token}")
            index += 2
            continue
        cleaned.append(token)
        index += 1
    metric_index = cleaned.index("--source-metric")
    selector_block = ["--query-source-role", source_role]
    if query_prefix_rows is not None:
        selector_block += ["--query-source-prefix-rows", str(query_prefix_rows)]
    for role in references:
        selector_block += ["--reference-source-role", role]
    result = cleaned[:metric_index] + selector_block + cleaned[metric_index:]
    validate_source_selectors(result, panel=panel, query_role=query_role,
                              query_prefix_rows=query_prefix_rows)
    return result


def validate_source_selectors(argv: Sequence[str], *, panel: str, query_role: str,
                              query_prefix_rows: int | None = None) -> None:
    """Reject malformed or panel-mismatched source-role argv before scheduling."""
    args = list(argv)
    values: dict[str, list[str]] = {flag: [] for flag in _SELECTOR_FLAGS}
    i = 0
    while i < len(args):
        if args[i] in _SELECTOR_FLAGS:
            flag = args[i]
            if i + 1 >= len(args) or args[i + 1].startswith("--"):
                raise ValueError(f"selector flag lacks a value: {flag}")
            values[flag].append(args[i + 1])
            i += 2
        else:
            i += 1
    expected_query = "train_512k" if query_role == "fitted_train_prefix4096" else query_role
    if values["--query-source-role"] != [expected_query]:
        raise ValueError("expected exactly one query source role")
    expected_prefix = ["4096"] if query_role == "fitted_train_prefix4096" else []
    if values["--query-source-prefix-rows"] != expected_prefix:
        raise ValueError("query source prefix differs from registered query selection")
    if values["--reference-source-role"] != _registered_reference_roles(panel):
        raise ValueError("reference source roles/order differ from the registered panel")


def score_spec(base_spec: dict, *, panel: str, query_role: str,
               query_prefix_rows: int | None, job_id: str,
               output_path: str) -> dict:
    """Create a score spec with the exact selectors registered for one panel."""
    spec = copy.deepcopy(base_spec)
    argv = spec.get("argv")
    if not isinstance(argv, list):
        raise ValueError("base score spec must contain an argv list")
    spec["argv"] = set_source_selectors(
        argv, panel=panel, query_role=query_role,
        query_prefix_rows=query_prefix_rows)
    spec["id"] = job_id
    spec["expected_outputs"] = [output_path]
    return spec


def fitted_score_spec(base_spec: dict, *, panel: str, job_id: str,
                      output_path: str) -> dict:
    """Create a fitted-prefix score spec from a panel-compatible spec template."""
    return score_spec(base_spec, panel=panel, query_role="fitted_train_prefix4096",
                      query_prefix_rows=4096, job_id=job_id, output_path=output_path)


def prepare_reference_panel(role_manifest_path: str | Path,
                            coordinate_paths: dict[str, str | Path], *,
                            panel: str, output_dir: str | Path) -> dict:
    """Build a float32 reference-map panel in its registered role order.

    Role IDs come only from the role manifest, and union panels are concatenated
    in the registered role order returned by ``metrics``. Artifacts are written
    once; existing outputs cause an error.
    """
    try:
        from .metrics import _registered_reference_roles
    except ImportError:  # pragma: no cover
        from metrics import _registered_reference_roles
    manifest_path = Path(role_manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    roles = _registered_reference_roles(panel)
    if list(coordinate_paths) != roles:
        raise ValueError(f"coordinate role order must exactly equal registered roles {roles}")

    def resolve(section, role):
        value = manifest.get(section, {}).get(role)
        if value is None:
            raise ValueError(f"role manifest lacks {section}[{role}]")
        path = Path(value)
        return (path if path.is_absolute() else manifest_path.parent / path).resolve()

    chunks, ids_chunks, inputs = [], [], []
    for role in roles:
        coord_path = Path(coordinate_paths[role]).resolve()
        selector_path, ids_path = resolve("role_arrays", role), resolve("role_id_arrays", role)
        coords = np.load(coord_path, mmap_mode="r", allow_pickle=False)
        selectors = np.load(selector_path, mmap_mode="r", allow_pickle=False)
        ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        expected = int(manifest["role_sizes"][role])
        if (coords.ndim != 2 or not np.issubdtype(coords.dtype, np.floating)
                or len(coords) != expected or len(selectors) != expected or len(ids) != expected
                or not np.isfinite(coords).all()):
            raise ValueError(f"map coordinates/role selectors/IDs do not align for {role}")
        if np.dtype(coords.dtype) != np.dtype(np.float32):
            raise ValueError("saved map coordinates must retain registered float32 storage")
        chunks.append(np.asarray(coords))
        ids_chunks.append(np.asarray(ids))
        inputs.append({"role": role, "coordinates": {"path": str(coord_path), "sha256": _sha(coord_path)},
                       "selector": {"path": str(selector_path), "sha256": _sha(selector_path)},
                       "ids": {"path": str(ids_path), "sha256": _sha(ids_path)}})
    if len({chunk.shape[1] for chunk in chunks}) != 1:
        raise ValueError("reference coordinate dimensions differ across union roles")
    coordinates = np.concatenate(chunks, axis=0)
    ids = np.concatenate(ids_chunks, axis=0)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("registered reference panel contains duplicate stable IDs")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    coordinates_path, ids_path = output_dir / "reference.coordinates.f32.npy", output_dir / "reference.ids.npy"
    receipt_path = output_dir / "reference-panel-inputs.receipt.json"
    if coordinates_path.exists() or ids_path.exists() or receipt_path.exists():
        raise FileExistsError("reference panel outputs are write-once")
    np.save(coordinates_path, coordinates, allow_pickle=False)
    np.save(ids_path, ids, allow_pickle=False)
    manifest_digest = _sha(manifest_path)
    receipt = {"schema": "benchmark-reference-panel-inputs-v1", "status": "complete",
               "panel": panel, "roles": roles, "row_count": len(ids),
               "map_dimensions": int(coordinates.shape[1]),
               "role_manifest": {"path": str(manifest_path), "sha256": manifest_digest,
                                 "manifest_id": manifest.get("manifest_id")},
               "inputs": inputs,
               "outputs": {"coordinates": {"path": str(coordinates_path), "sha256": _sha(coordinates_path)},
                           "ids": {"path": str(ids_path), "sha256": _sha(ids_path)}},
               "order": "registered reference role order; original within-role order"}
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
