"""Manifest- and receipt-bound geometry/collapse diagnostics adapter v3.

Unlike the first admitted OpenAlex pilot runner, this adapter takes the exact
role-to-coordinate receipt mapping as data. It supports native fit receipts and
frozen UMAP projection receipts while retaining the registered arithmetic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .report import bind_registered_diagnostics, coordinate_collapse_diagnostics, exact_geometry_diagnostics
from .source_store import open_verified_store


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _resolve(value, parent):
    p = Path(value)
    return (p if p.is_absolute() else parent / p).resolve()


def _bound(path, expected):
    p = Path(path).resolve()
    actual = sha256(p)
    if not expected:
        raise ValueError(f"missing required expected SHA: {p}")
    if actual != expected:
        raise ValueError(f"artifact SHA mismatch: {p}")
    return {"path": str(p), "sha256": actual}


def _checked_files(review):
    value = review.get("checked_files", [])
    if isinstance(value, dict):
        return [{"path": path, "sha256": digest} for path, digest in value.items()]
    return value


def _identity_for_role(fit, fit_role):
    """Return fit-bound stable-ID metadata for native or UMAP fit receipts."""
    native = fit.get("inference_roles", {}).get(fit_role)
    if native:
        return {"ids_path": native.get("ids_path"),
                "ids_sha256": native.get("ids_sha256"),
                "ordered_ids_sha256": native.get("ordered_ids_sha256")}
    return fit.get("role_identity", {}).get(fit_role, {})


def _fit_coordinate_record(fit, fit_role):
    native = fit.get("inference_roles", {}).get(fit_role, {}).get("coordinates")
    if native:
        return native
    return fit.get("coordinates", {}).get(fit_role)


def _fit_metadata(fit):
    binding = fit.get("binding", {})
    recipe = binding.get("recipe", {})
    rows = fit.get("rows")
    if rows is None:
        rows = fit.get("training_size")
    if rows is None:
        rows = fit.get("training_rows")
    if rows is None:
        rows = fit.get("train_rows")
    if rows is None:
        rows = recipe.get("dataset_rows", -1)
    dimension = fit.get("dimension", binding.get("dimension"))
    if dimension is None:
        # Frozen UMAP 0.6dev receipts keep the configured output dimension in
        # `parameters`; do not treat an absent top-level field as dimension 0.
        dimension = fit.get("parameters", {}).get("dimension", -1)
    metadata = {
        "training_rows": int(rows),
        "dimension": int(dimension),
        "role_manifest_id": fit.get("role_manifest_id", binding.get("role_manifest_id")),
        "role_manifest_sha256": fit.get("role_manifest_sha256", binding.get("role_manifest_sha256")),
        "method": fit.get("method") or binding.get("method") or str(binding.get("dataset", "")).rsplit("-", 1)[-1],
    }
    # The OpenAlex native producer has a distinct, explicitly versioned
    # receipt schema. Its method identity lives in the terminal dataset token;
    # accept that encoding only for this exact schema and only when dimension
    # agrees with the registered N2/N3 method. All other schemas retain the
    # v2 precedence above without inspecting their top-level dataset label.
    if fit.get("schema") == "openalex-native-fit-v1":
        dataset = fit.get("dataset")
        if not isinstance(dataset, str):
            raise ValueError("OpenAlex native fit receipt requires a dataset label")
        suffix = dataset.rsplit("-", 1)[-1]
        expected_dimension = {"N2": 2, "N3": 3}.get(suffix)
        if expected_dimension is None:
            raise ValueError("unrecognized OpenAlex native fit dataset suffix")
        if metadata["dimension"] != expected_dimension:
            raise ValueError("OpenAlex native fit method suffix and dimension disagree")
        explicit_methods = [x for x in (fit.get("method"), binding.get("method")) if x]
        if any(method != suffix for method in explicit_methods):
            raise ValueError("explicit OpenAlex native method conflicts with dataset suffix")
        metadata["method"] = suffix
    return metadata


def _review_confirms_no_test_values(review):
    """Read the sealed-role bit from the specific accepted review schema."""
    schema = review.get("schema")
    if schema == "benchmark-manager-umap-fit-review-v1":
        return review.get("sealed_test_values_read") is False
    # Neural and native review receipts use the role-specific query flag.
    if schema in {"benchmark-parametric-fit-manager-review-v1",
                  "benchmark-native-fit-manager-review-v1"}:
        return review.get("test_queries_opened") is False
    # Older synthetic/native fixtures predate schema tags but have one exact
    # field; retain that explicit compatibility path only.
    if schema is None:
        if "test_queries_opened" in review:
            return review.get("test_queries_opened") is False
        if "sealed_test_values_read" in review:
            return review.get("sealed_test_values_read") is False
    return False


def _role_fit_key(role):
    if role.startswith("train_"):
        return "train"
    if role == "dev_queries":
        return "dev_queries"
    if role == "ref_heldout":
        return "ref_heldout"
    if role.startswith("proj_"):
        return "projection"
    raise ValueError(f"unregistered role in diagnostics binding: {role}")


def _size_label(rows):
    if rows == 524288:
        return "512k"
    if rows == 2_000_000:
        return "2m"
    if rows == 4_000_000:
        return "4m"
    raise ValueError(f"unregistered training size for diagnostics: {rows}")


def _canonical_scored_panel(label):
    """Normalize only known historical spellings; role checks happen below."""
    return {
        "ref_train_512k": "ref-train-512k",
        "ref_train_2m": "ref-train-2m",
        "ref_train_4m": "ref-train-4m",
        "ref-heldout": "ref_heldout_1000000",
        "3x-train-512k": "train_union_proj_3x",
        "train_union_proj_3x_2m": "train_union_proj_3x",
        "train_union_proj_3x_4m": "train_union_proj_3x",
    }.get(label, label)


def _validate_fitted_query_prefix(qitem, train_role, roles, manifest, manifest_path):
    """Prove fitted query IDs are the registered train_512k prefix of train_N."""
    prefix_rows = 4096
    source_role = "train_512k"
    if (source_role not in manifest.get("role_arrays", {})
            or source_role not in manifest.get("role_id_arrays", {})
            or int(manifest.get("role_sizes", {}).get(source_role, -1)) != 524288):
        raise ValueError("fitted query source requires the registered train_512k role")
    selector_path = _resolve(manifest["role_arrays"][source_role], manifest_path.parent)
    ids_path = _resolve(manifest["role_id_arrays"][source_role], manifest_path.parent)
    selector_binding = _bound(selector_path, manifest.get("role_array_sha256", {}).get(source_role))
    ids_binding = _bound(ids_path, manifest.get("role_id_sha256", {}).get(source_role))
    if (qitem.get("role") != source_role
            or qitem.get("rows_path") != selector_binding["path"]
            or qitem.get("rows_sha256") != selector_binding["sha256"]
            or qitem.get("ids_path") != ids_binding["path"]
            or qitem.get("ids_sha256") != ids_binding["sha256"]
            or qitem.get("rows") != prefix_rows
            or qitem.get("prefix_rows") != prefix_rows):
        raise ValueError("fitted query summary does not bind the registered train_512k prefix")
    selectors = np.load(selector_path, mmap_mode="r", allow_pickle=False)
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    current = roles[train_role]
    if (selectors.ndim != 1 or ids.ndim != 1 or len(selectors) != 524288 or len(ids) != 524288
            or not np.array_equal(selectors[:prefix_rows], current["selector"][:prefix_rows])
            or not np.array_equal(ids[:prefix_rows], current["ids"][:prefix_rows])):
        raise ValueError("train_512k fitted query IDs/selector are not the exact train_N prefix")


def _preflight_registered_coordinates(spec, manifest_path, manifest, fit, projection,
                                     coordinate_review):
    """Bind the fixed 3 reference populations to audited IDs and model receipts."""
    n, dim = int(spec["training_rows"]), int(spec["map_dimensions"])
    metadata = _fit_metadata(fit)
    if (metadata["training_rows"] != n or metadata["dimension"] != dim
            or metadata["method"] != spec["method"]
            or metadata["role_manifest_id"] != manifest.get("manifest_id")
            or metadata["role_manifest_sha256"] != sha256(manifest_path)):
        raise ValueError("fit method, training size, or dimension differs from diagnostics cell")
    train_role = f"train_{_size_label(n)}"
    if train_role not in manifest.get("role_arrays", {}):
        raise ValueError(f"missing exact registered training role {train_role}")
    if "ref_heldout" not in manifest.get("role_arrays", {}):
        raise ValueError("missing registered heldout role")
    projected = [r for r, count in manifest.get("role_sizes", {}).items()
                 if r.startswith("proj_") and int(count) == 2 * n]
    if len(projected) != 1:
        raise ValueError("expected exactly one registered projected role of size 2N")
    projection_role = projected[0]
    expected_roles = {"dev_queries", train_role, "ref_heldout", projection_role}
    expected_panels = [
        {"name": f"ref-train-{_size_label(n)}", "roles": [train_role]},
        {"name": "ref_heldout_1000000", "roles": ["ref_heldout"]},
        {"name": "train_union_proj_3x", "roles": [train_role, projection_role]},
    ]
    supplied_panels = spec.get("collapse_panels", [])
    if supplied_panels != expected_panels:
        raise ValueError("collapse populations do not match the three registered reference sets")
    if set(spec.get("coordinates", {})) != expected_roles:
        raise ValueError("coordinate bindings must contain exactly the registered roles")

    is_umap = spec["method"] in {"U2-d", "U2-n60", "U3-d"}
    if is_umap:
        if not projection or projection.get("projection_only") is not True:
            raise ValueError("UMAP diagnostics require its accepted frozen-projection receipt")
        if (Path(projection.get("fit_receipt_path", "")).resolve() != Path(spec["fit_receipt"]["path"]).resolve()
                or projection.get("fit_receipt_sha256") != spec["fit_receipt"]["sha256"]
                or projection.get("role_manifest_id") != manifest.get("manifest_id")
                or projection.get("role_manifest_sha256") != sha256(manifest_path)
                or projection.get("graph_receipt_path") != fit.get("graph_receipt_path")
                or projection.get("graph_receipt_sha256") != fit.get("graph_receipt_sha256")
                or int(projection.get("training_size", -1)) != n
                or int(projection.get("dimension", -1)) != dim
                or projection.get("method") != spec["method"]):
            raise ValueError("projection receipt is not linked to this accepted fit and manifest")
        qualification = projection.get("insertion_batch_permutation_qualification", {})
        if qualification.get("passed") is not True:
            raise ValueError("frozen projection permutation qualification did not pass")
        train_record = fit.get("coordinates", {}).get("train")
        saved_train = projection.get("saved_train_coordinates", {})
        if (not train_record or saved_train.get("path") != train_record.get("path")
                or saved_train.get("sha256") != train_record.get("sha256")
                or saved_train.get("unchanged_after_insertion") is not True):
            raise ValueError("projection did not preserve the accepted fit train coordinates")
    else:
        if projection is not None:
            raise ValueError("native model diagnostics must use coordinates from the fit receipt")

    # Reconstruct the exact canonical panel matrix. The coordinate review itself
    # binds all six score summaries and records bitwise equality to this model.
    panel_records = coordinate_review.get("panels", [])
    expected_keys = {(q, p) for q in ("dev_queries", "fitted_train_prefix4096")
                     for p in (f"ref-train-{_size_label(n)}", "ref_heldout_1000000", "train_union_proj_3x")}
    by_key = {}
    for panel in panel_records:
        summary_record = panel.get("summary", {})
        summary_path = Path(summary_record.get("path", "")).resolve()
        summary_sha = summary_record.get("sha256")
        if not summary_sha or sha256(summary_path) != summary_sha:
            raise ValueError("coordinate review contains a stale score summary")
        summary = json.loads(summary_path.read_text())
        identity = summary.get("identity", {})
        user = identity.get("config", {}).get("user", {})
        key = (user.get("query_role"), _canonical_scored_panel(user.get("reference_panel")))
        if key not in expected_keys or key in by_key:
            raise ValueError(f"unexpected or duplicate reviewed panel {key}")
        if (user.get("dataset_id") != spec["dataset_id"] or user.get("method") != spec["method"]
                or int(user.get("training_rows", -1)) != n
                or user.get("role_manifest_id") != manifest["manifest_id"]
                or user.get("role_manifest_sha256") != sha256(manifest_path)
                or panel.get("role_manifest", {}).get("sha256") != sha256(manifest_path)
                or panel.get("fit", {}).get("sha256") != spec["fit_receipt"]["sha256"]
                or panel.get("fit_review", {}).get("sha256") != spec["fit_review"]["sha256"]
                or panel.get("exact_registered_query_order") is not True
                or panel.get("exact_registered_reference_order") is not True
                or panel.get("query_and_reference_coordinates_bitwise_equal_reviewed_model") is not True):
            raise ValueError("coordinate review does not bind the exact current cell/model/order")
        if is_umap:
            if (panel.get("projection", {}).get("sha256") != spec["projection_receipt"]["sha256"]
                    or panel.get("projection", {}).get("path") != str(Path(spec["projection_receipt"]["path"]).resolve())):
                raise ValueError("coordinate review does not bind this exact projection receipt")
        by_key[key] = summary
    if set(by_key) != expected_keys:
        raise ValueError("coordinate review must bind dev and fitted queries across all three panels")

    roles = {}
    for role in sorted(expected_roles):
        if role not in manifest.get("role_arrays", {}) or role not in manifest.get("role_id_arrays", {}):
            raise ValueError(f"role is unavailable in the audited manifest: {role}")
        selector_path = _resolve(manifest["role_arrays"][role], manifest_path.parent)
        ids_path = _resolve(manifest["role_id_arrays"][role], manifest_path.parent)
        selector_sha = manifest.get("role_array_sha256", {}).get(role)
        ids_sha = manifest.get("role_id_sha256", {}).get(role)
        selector_binding = _bound(selector_path, selector_sha)
        ids_binding = _bound(ids_path, ids_sha)
        selectors = np.load(selector_path, mmap_mode="r", allow_pickle=False)
        ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
        rows = int(manifest["role_sizes"][role])
        if (selectors.ndim != 1 or ids.ndim != 1 or len(selectors) != rows or len(ids) != rows
                or len(np.unique(ids)) != rows):
            raise ValueError(f"ordered selector/ID alignment failed for {role}")

        fit_role = _role_fit_key(role)
        identity = _identity_for_role(fit, fit_role)
        expected_id_path = identity.get("ids_path")
        expected_id_sha = identity.get("ids_sha256") or identity.get("ordered_ids_sha256")
        if (not expected_id_path or Path(expected_id_path).resolve() != ids_path
                or not expected_id_sha):
            raise ValueError(f"fit receipt does not bind the audited ordered IDs for {role}")
        if identity.get("ids_sha256") and identity["ids_sha256"] != ids_binding["sha256"]:
            raise ValueError(f"fit receipt ID artifact SHA differs for {role}")
        if is_umap:
            # In the frozen UMAP receipt schema, ordered_ids_sha256 names the
            # exact .npy artifact digest (the value in manifest role_id_sha256).
            if identity.get("ordered_ids_sha256") != ids_binding["sha256"]:
                raise ValueError(f"UMAP fit receipt ordered ID artifact SHA differs for {role}")
        else:
            ordered = hashlib.sha256(np.asarray(ids).tobytes()).hexdigest()
            if identity.get("ordered_ids_sha256") and identity["ordered_ids_sha256"] != ordered:
                raise ValueError(f"fit receipt ordered ID digest differs for {role}")

        coordinate_spec = spec["coordinates"][role]
        expected_receipt = "fit" if (not is_umap or role == train_role) else "projection"
        expected_receipt_role = fit_role
        if (coordinate_spec.get("receipt") != expected_receipt
                or coordinate_spec.get("receipt_role") != expected_receipt_role):
            raise ValueError(f"coordinate role receipt mapping is not canonical for {role}")
        cb = _bound(coordinate_spec["path"], coordinate_spec["sha256"])
        record = _receipt_coordinate(fit, projection or {}, coordinate_spec)
        record_shape = tuple(record.get("shape", (rows, dim)))
        if (record_shape != (rows, dim) or record.get("dtype") != "float32"):
            raise ValueError(f"receipt coordinates have wrong saved shape/dtype for {role}")
        coords = np.load(cb["path"], mmap_mode="r", allow_pickle=False)
        if coords.shape != (rows, dim) or coords.dtype != np.float32 or not np.isfinite(coords).all():
            raise ValueError(f"coordinates must be finite FP32 ({rows}, {dim}) for {role}")
        canonical_record = (_fit_coordinate_record(fit, fit_role) if expected_receipt == "fit"
                            else projection.get("projection_roles", {}).get(fit_role))
        if not canonical_record or canonical_record.get("sha256") != cb["sha256"]:
            raise ValueError(f"coordinate differs from accepted model receipt for {role}")
        roles[role] = {"selector_path": selector_path, "selector": selectors,
                       "selector_binding": selector_binding, "ids_path": ids_path,
                       "ids": ids, "ids_binding": ids_binding, "coordinates": coords,
                       "coordinate_binding": cb, "fit_role": fit_role}

    # Recheck the summary's canonical source selectors/IDs and map arrays,
    # rather than trusting that the coordinate review chose the correct file.
    for (query_kind, panel_name), summary in by_key.items():
        ident = summary["identity"]
        source_id = ident.get("source_role_identity", {})
        qitem = source_id.get("query", {})
        if query_kind == "fitted_train_prefix4096":
            qrole, qprefix = train_role, 4096
            _validate_fitted_query_prefix(qitem, train_role, roles, manifest, manifest_path)
        else:
            qrole, qprefix = "dev_queries", None
            if (qitem.get("role") != qrole or qitem.get("rows_path") != roles[qrole]["selector_binding"]["path"]
                    or qitem.get("rows_sha256") != roles[qrole]["selector_binding"]["sha256"]
                    or qitem.get("ids_path") != roles[qrole]["ids_binding"]["path"]
                    or qitem.get("ids_sha256") != roles[qrole]["ids_binding"]["sha256"]
                    or int(qitem.get("rows", -1)) != len(roles[qrole]["ids"])):
                raise ValueError("score query selector/ordered IDs differ from audited source role")
        expected_refs = ([(train_role, roles[train_role]), (projection_role, roles[projection_role])]
                         if panel_name == "train_union_proj_3x" else
                         [(train_role, roles[train_role])] if panel_name.startswith("ref-train-") else
                         [("ref_heldout", roles["ref_heldout"])])
        refs = source_id.get("reference_roles", [])
        if [x.get("role") for x in refs] != [x[0] for x in expected_refs]:
            raise ValueError("score reference role order differs from registered population")
        for ref_record, (role, value) in zip(refs, expected_refs):
            if (ref_record.get("rows_path") != value["selector_binding"]["path"]
                    or ref_record.get("rows_sha256") != value["selector_binding"]["sha256"]
                    or ref_record.get("ids_path") != value["ids_binding"]["path"]
                    or ref_record.get("ids_sha256") != value["ids_binding"]["sha256"]
                    or int(ref_record.get("rows", -1)) != len(value["ids"])):
                raise ValueError(f"score reference role binding differs for {role}")
        coordinate_hashes = ident.get("config", {}).get("user", {}).get("coordinate_sha256", {})
        input_hashes = ident.get("input_sha256", {})
        query_role = qrole
        query_coords = (roles[query_role]["coordinates"][:4096] if qprefix else roles[query_role]["coordinates"])
        reference_coords = np.concatenate([np.asarray(x[1]["coordinates"]) for x in expected_refs], axis=0)
        for which, expected in (("query", query_coords), ("reference", reference_coords)):
            wanted_sha = coordinate_hashes.get(which)
            matches = [Path(path).resolve() for path, value in input_hashes.items() if value == wanted_sha]
            if not wanted_sha or len(matches) != 1:
                raise ValueError(f"score summary must bind one exact {which} coordinate file")
            path = matches[0]
            if sha256(path) != wanted_sha:
                raise ValueError(f"score summary {which} coordinate SHA is stale")
            scored = np.load(path, mmap_mode="r", allow_pickle=False)
            if scored.dtype != np.float32 or scored.shape != expected.shape or not np.array_equal(scored, expected):
                raise ValueError(f"score {which} coordinates differ from registered role/model arrays")
    return roles, train_role, projection_role


def resolve_digest_sidecar(manifest, audit, manifest_path):
    """Resolve the exact digest file from either supported manifest encoding."""
    value = manifest.get("identity_audit", {}).get("exact_vector_digests")
    if isinstance(value, str):
        raw_path, declared_sha = value, None
    elif isinstance(value, dict):
        raw_path = value.get("path") or value.get("array_path")
        declared_sha = value.get("sha256")
    else:
        raise ValueError("manifest has no exact-vector digest sidecar")
    if not raw_path:
        raise ValueError("exact-vector digest sidecar has no path")
    path = _resolve(raw_path, manifest_path.parent)
    audit_nodes, seen = [], set()
    def visit(node):
        if not isinstance(node, dict) or id(node) in seen:
            return
        seen.add(id(node)); audit_nodes.append(node)
        for key in ("parent_audit", "source_audit", "parent_role_audit"):
            value = node.get(key)
            if isinstance(value, dict):
                child = value
                if child.get("path") and child.get("sha256"):
                    p = _resolve(child["path"], manifest_path.parent)
                    if sha256(p) != child["sha256"]:
                        raise ValueError("parent role audit binding is stale")
                    child = json.loads(p.read_text())
                    if child.get("status") != "passed" or child.get("failures"):
                        raise ValueError("parent role audit is not passed")
                visit(child)
        for value in node.get("parent_audits", []):
            if isinstance(value, dict):
                visit(value)
    visit(audit)
    matches = [x for node in audit_nodes for x in node.get("checked_sidecars", [])
               if _resolve(x.get("path", ""), manifest_path.parent) == path]
    if len(matches) != 1 or not matches[0].get("sha256"):
        raise ValueError("exact-vector digest sidecar must have one audited SHA binding")
    observed = sha256(path)
    if observed != matches[0]["sha256"] or (declared_sha and observed != declared_sha):
        raise ValueError("exact-vector digest sidecar SHA mismatch")
    return path, observed


def _receipt_coordinate(fit, projection, binding):
    kind, role = binding["receipt"], binding["receipt_role"]
    if kind == "fit":
        record = fit.get("inference_roles", {}).get(role, {}).get("coordinates")
        if record is None:
            record = fit.get("coordinates", {}).get(role)
    elif kind == "projection":
        record = projection.get("projection_roles", {}).get(role)
    else:
        raise ValueError(f"unsupported coordinate receipt kind: {kind}")
    if not isinstance(record, dict) or "path" not in record or "sha256" not in record:
        raise ValueError(f"receipt has no coordinate record for {kind}:{role}")
    if Path(record["path"]).resolve() != Path(binding["path"]).resolve() or record["sha256"] != binding["sha256"]:
        raise ValueError(f"coordinate binding disagrees with {kind}:{role} receipt")
    return record


def run(spec_path):
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    output = Path(spec["output"]).resolve()
    if output.exists():
        raise FileExistsError(output)
    bound_inputs = {}
    for key in ("implementation", "role_manifest", "role_audit", "diagnostics_registration",
                "fit_receipt", "fit_review", "coordinate_review"):
        item = spec[key]
        bound_inputs[key] = _bound(item["path"], item["sha256"])
    if bound_inputs["implementation"]["path"] != str(Path(__file__).resolve()):
        raise ValueError("spec does not bind this executing diagnostics implementation")
    if spec.get("projection_receipt"):
        item = spec["projection_receipt"]
        bound_inputs["projection_receipt"] = _bound(item["path"], item["sha256"])
        projection = json.loads(Path(bound_inputs["projection_receipt"]["path"]).read_text())
    else:
        projection = None
    manifest_path = Path(bound_inputs["role_manifest"]["path"])
    audit = json.loads(Path(bound_inputs["role_audit"]["path"]).read_text())
    manifest = json.loads(manifest_path.read_text())
    fit = json.loads(Path(bound_inputs["fit_receipt"]["path"]).read_text())
    review = json.loads(Path(bound_inputs["fit_review"]["path"]).read_text())
    coordinate_review = json.loads(Path(bound_inputs["coordinate_review"]["path"]).read_text())
    registration_path = Path(bound_inputs["diagnostics_registration"]["path"])
    registration = json.loads(registration_path.read_text())
    if (manifest.get("manifest_id") != spec["role_manifest_id"]
            or manifest.get("dataset_id") != spec["dataset_id"]
            or audit.get("status") != "passed" or audit.get("failures")
            or audit.get("manifest_id") != manifest["manifest_id"]
            or audit.get("manifest_sha256") != bound_inputs["role_manifest"]["sha256"]):
        raise ValueError("role audit/manifest binding is not passed")
    fit_metadata = _fit_metadata(fit)
    fit_rows = fit_metadata["training_rows"]
    fit_dim = fit_metadata["dimension"]
    if (registration.get("schema") != "benchmark-diagnostics-registration-v1"
            or fit.get("status") != "complete" or review.get("status") != "passed"
            or review.get("failures") or not _review_confirms_no_test_values(review)
            or coordinate_review.get("status") != "passed" or coordinate_review.get("failures")
            or coordinate_review.get("source_vectors_read") is not False
            or fit_metadata["role_manifest_id"] != manifest["manifest_id"]
            or fit_rows != int(spec["training_rows"])
            or fit_dim != int(spec["map_dimensions"])):
        raise ValueError("fit, registration, or sealed-role contract mismatch")
    if (review.get("fit_receipt", {}).get("path") != bound_inputs["fit_receipt"]["path"]
            or review.get("fit_receipt", {}).get("sha256") != bound_inputs["fit_receipt"]["sha256"]
            or review.get("role_audit", {}).get("path") != bound_inputs["role_audit"]["path"]
            or review.get("role_audit", {}).get("sha256") != bound_inputs["role_audit"]["sha256"]):
        raise ValueError("fit review does not bind the current fit and role audit")
    if not any(_resolve(x.get("path", ""), Path(bound_inputs["fit_review"]["path"]).parent)
               == Path(bound_inputs["role_manifest"]["path"])
               and x.get("sha256") == bound_inputs["role_manifest"]["sha256"]
               for x in _checked_files(review)):
        raise ValueError("fit review does not bind this role manifest")
    declared_metric = str(manifest["source"].get("metric", "")).lower()
    declared_metric = "cosine" if declared_metric.startswith("cosine") else declared_metric
    if spec["source_metric"] != declared_metric:
        raise ValueError("diagnostic source metric differs from the manifest")
    dimensions, train_rows = int(spec["map_dimensions"]), int(spec["training_rows"])
    dev = spec["geometry"]
    if dev.get("query_role") != "dev_queries" or dev.get("reference_role") != "dev_queries":
        raise ValueError("registered geometry must use dev_queries for both query and reference")
    if coordinate_review.get("schema") != "benchmark-manager-public-score-coordinate-review-v1":
        raise ValueError("unexpected coordinate review schema")
    if coordinate_review.get("spec", {}).get("path") and coordinate_review.get("spec", {}).get("sha256"):
        review_spec = coordinate_review["spec"]
        review_spec_path = Path(review_spec["path"]).resolve()
        if sha256(review_spec_path) != review_spec["sha256"]:
            raise ValueError("coordinate review's own input specification is stale")
    roles, train_role, projection_role = _preflight_registered_coordinates(
        spec, manifest_path, manifest, fit, projection, coordinate_review)
    if len(roles["dev_queries"]["ids"]) != int(registration["bounded_geometry"].get("query_count", 4096)):
        raise ValueError("dev geometry count differs from registration")
    digest_path, digest_sha = resolve_digest_sidecar(manifest, audit, manifest_path)
    digests = np.load(digest_path, mmap_mode="r", allow_pickle=False)
    if digests.dtype.kind != "V" or digests.dtype.itemsize != 16:
        raise ValueError("exact-vector digest array must contain 16-byte values")
    for role, value in roles.items():
        if len(value["selector"]) and int(value["selector"].max()) >= len(digests):
            raise ValueError(f"selectors exceed digest sidecar for {role}")
    source_out = Path(spec["source_artifact_path"]).resolve()
    if source_out.exists():
        raise FileExistsError(source_out)
    store = open_verified_store(manifest["source"])
    try:
        expected_store_identity = manifest.get("source_store_identity") or manifest["source"].get("source_store_identity")
        if expected_store_identity is not None and store.identity != expected_store_identity:
            raise ValueError("verified source store identity mismatch")
        source_queries = store.read_rows(np.asarray(roles["dev_queries"]["selector"], dtype=np.int64), dtype=store.dtype)
        source_dtype, source_identity = store.dtype, store.identity
    finally:
        store.release()
    if source_queries.dtype != source_dtype or len(source_queries) != len(roles["dev_queries"]["ids"]):
        raise ValueError("source query read changed row count or stored dtype")
    source_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(source_out, source_queries, allow_pickle=False)
    d = roles["dev_queries"]
    geometry = exact_geometry_diagnostics(
        source_queries, source_queries, d["coordinates"], d["coordinates"],
        d["ids"], d["ids"], spec["source_metric"],
        k_values=tuple(registration["bounded_geometry"]["k_values"]))
    geometry = bind_registered_diagnostics(geometry, registration_path,
        diagnostic="bounded_geometry", panel=registration["bounded_geometry"]["panel"],
        artifact_sha256={"query_source": sha256(source_out), "reference_source": sha256(source_out),
                         "query_map": d["coordinate_binding"]["sha256"],
                         "reference_map": d["coordinate_binding"]["sha256"],
                         "query_ids": d["ids_binding"]["sha256"],
                         "reference_ids": d["ids_binding"]["sha256"]})
    collapse = []
    for panel in spec["collapse_panels"]:
        chunks = [roles[r] for r in panel["roles"]]
        xy = np.concatenate([np.asarray(x["coordinates"]) for x in chunks])
        ids = np.concatenate([np.asarray(x["ids"]) for x in chunks])
        selectors = np.concatenate([np.asarray(x["selector"], dtype=np.int64) for x in chunks])
        selected_digests = np.asarray(digests[selectors])
        value = coordinate_collapse_diagnostics(xy, selected_digests, ids)
        value = bind_registered_diagnostics(value, registration_path, diagnostic="collapse",
            panel=panel["name"], artifact_sha256={"vector_digests": digest_sha,
                **{f"coordinates_{i}": x["coordinate_binding"]["sha256"] for i,x in enumerate(chunks)},
                **{f"selectors_{i}": x["selector_binding"]["sha256"] for i,x in enumerate(chunks)},
                **{f"stable_ids_{i}": x["ids_binding"]["sha256"] for i,x in enumerate(chunks)}})
        value["registration_binding"]["role_inputs"] = [
            {"role": role, "coordinates": chunk["coordinate_binding"],
             "selector": chunk["selector_binding"], "ids": chunk["ids_binding"]}
            for role, chunk in zip(panel["roles"], chunks)]
        collapse.append({"panel": panel["name"], "roles": panel["roles"], "result": value})
    d = roles["dev_queries"]
    result = {"schema":"benchmark-registered-geometry-collapse-v2","status":"complete",
        "dataset_id":spec["dataset_id"],"method":spec["method"],"training_rows":train_rows,
        "claim_scope":spec["claim_scope"],"query_role":"dev_queries","query_count":len(d["ids"]),
        "source_metric":spec["source_metric"],"geometry":geometry,"collapse":collapse,
        "inputs":bound_inputs,"role_bindings":{"manifest_id":manifest["manifest_id"],
            "query_selector":d["selector_binding"],"query_ids":d["ids_binding"],
            "dev_coordinates":d["coordinate_binding"],
            "role_audit":bound_inputs["role_audit"],"vector_digests":{"path":str(digest_path),"sha256":digest_sha},
            "roles":{r:{"selector":v["selector_binding"],"ids":v["ids_binding"],"coordinates":v["coordinate_binding"]}
                     for r,v in roles.items()},"source_vectors":{"path":str(source_out),"sha256":sha256(source_out)}},
        "source_dtype":str(source_dtype),"source_store_identity":source_identity,
        "source_vectors_read":True,"test_role_accessed":False,"spec":{"path":str(spec_path),"sha256":sha256(spec_path)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f: json.dump(result,f,indent=2,sort_keys=True); f.write("\n")
    result["output_sha256"] = sha256(output)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--spec",required=True)
    args=parser.parse_args(); print(json.dumps(run(args.spec),indent=2,sort_keys=True))


if __name__ == "__main__": main()
