"""Manager publication of test insertion-neighbor searches from qualified searches.

Only manifests, receipts, ordered identities and opaque training-file hashes
are reviewed here. Query source values are opened later by the gated consumer.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write
from .projection_search import audit_manifest, derive_source_search_gate_artifacts
from .test_gate import require_test_gate


def verify_verified_cache_execution(root: Path, request: dict, checked: dict) -> dict:
    """Validate a public search produced by the admitted read-cache wrapper.

    The wrapper is accepted only as the execution adapter for public roles.
    The eventual sealed search is still published as a direct invocation of
    the frozen projection_search producer against the real test selectors.
    """
    execution = request["verified_cache_execution"]

    def verify(item):
        path = Path(item["path"]).resolve()
        actual = sha(path)
        checked[str(path)] = actual
        if actual != item["sha256"]:
            raise ValueError(f"verified-cache execution binding changed: {path}")
        return path

    wrapper_spec_path = verify(execution["wrapper_spec"])
    wrapper_spec = read(wrapper_spec_path)
    producer_spec_path = verify(execution["producer_spec"])
    producer_spec = read(producer_spec_path)
    original_search_spec_path = verify(execution["original_search_spec"])
    wrapper_receipt_path = verify(execution["wrapper_receipt"])
    wrapper_receipt = read(wrapper_receipt_path)
    scheduler_path = verify(execution["scheduler_receipt"])
    scheduler = read(scheduler_path)
    scheduler_spec_path = verify(execution["scheduler_spec"])
    scheduler_spec = read(scheduler_spec_path)
    admitted_scheduler_spec_path = None
    admitted_scheduler_spec = None
    if execution.get("admitted_job_spec"):
        admitted_scheduler_spec_path = verify(execution["admitted_job_spec"])
        admitted_scheduler_spec = read(admitted_scheduler_spec_path)
    requested_scheduler_spec_path = verify(request["base_search_job_spec"])
    cache_admission_path = verify(execution["cache_admission"])
    cache_admission = read(cache_admission_path)
    cache_review_path = verify(execution["cache_review"])
    cache_review = read(cache_review_path)
    stage_receipt_path = verify(execution["stage_receipt"])
    stage_receipt = read(stage_receipt_path)

    if cache_admission.get("status") != "admitted" or cache_admission.get("failures"):
        raise ValueError("verified-cache execution lacks passed manager admission")
    if cache_review.get("status") != "passed" or cache_review.get("failures"):
        raise ValueError("verified-cache source cache lacks passed manager review")
    if cache_admission.get("test_role_values_read") is not False or cache_review.get("test_role_values_read") is not False:
        raise ValueError("cache qualification must not read sealed test role values")
    if stage_receipt.get("status") not in ("complete", "passed", "verified"):
        raise ValueError("verified-cache stage receipt is not complete")
    if cache_admission.get("schema") == "manager-full-dino2m-cache-consumer-admission-v1":
        # Full DINO's independently accepted consumer admission uses a
        # dataset-specific report schema and calls the exact wrapper binding
        # `wrapper`; keep all other cache/execution checks below unchanged.
        if (cache_admission.get("status") != "admitted"
                or cache_admission.get("failures")
                or cache_admission.get("actual_consumer_verifier_passed") is not True
                or cache_admission.get("test_role_values_read") is not False
                or cache_admission.get("source_search_launched") is not False
                or cache_admission.get("wrapper") != execution["wrapper_spec"]
                or not execution.get("admitted_job_spec")
                or cache_admission.get("job") != execution["admitted_job_spec"]):
            raise ValueError("Full DINO admission does not bind the exact wrapper/job packet")
        if admitted_scheduler_spec != scheduler_spec:
            raise ValueError("admitted Full DINO job content differs from the retained scheduler spec")
    elif cache_admission.get("packet") != execution["wrapper_spec"]:
        raise ValueError("manager admission does not bind this exact wrapper packet")
    if cache_admission.get("stage_receipt") and cache_admission.get("stage_receipt") != execution["stage_receipt"]:
        raise ValueError("manager admission does not bind this exact cache stage")
    if cache_review.get("stage_receipt") != execution["stage_receipt"]:
        raise ValueError("manager cache review does not bind this exact cache stage")
    if wrapper_receipt.get("status") != "complete" or wrapper_receipt.get("producer_status") != "complete":
        raise ValueError("verified-cache wrapper or frozen producer did not complete")
    wrapper_version = wrapper_spec.get("schema")
    if wrapper_version not in (
            "benchmark-verified-read-cache-wrapper-v1",
            "benchmark-verified-read-cache-wrapper-v2"):
        raise ValueError("v5 accepts only the reviewed v1/v2 wrapper protocols")
    if wrapper_receipt.get("wrapper_spec") != execution["wrapper_spec"]:
        raise ValueError("wrapper receipt does not bind the exact wrapper spec")
    receipt_impl = (wrapper_receipt.get("cache_wrapper") if wrapper_version.endswith("-v1")
                    else wrapper_receipt.get("wrapper_implementation"))
    expected_receipt_schema = ("benchmark-verified-read-cache-execution-v1"
                               if wrapper_version.endswith("-v1")
                               else "benchmark-verified-read-cache-execution-v2")
    expected_impl = wrapper_spec.get("implementation")
    if (wrapper_receipt.get("schema") != expected_receipt_schema
            or receipt_impl != expected_impl):
        raise ValueError("wrapper receipt implementation differs from wrapper spec")
    if ({key: wrapper_spec.get("producer_spec", {}).get(key) for key in ("path", "sha256")}
            != execution["producer_spec"]):
        raise ValueError("wrapper packet does not bind the exact frozen producer spec")
    derived_binding = wrapper_spec["producer_spec"]
    base_spec_path = original_search_spec_path
    if (Path(derived_binding.get("derived_from_path", "")).resolve() != base_spec_path
            or derived_binding.get("derived_from_sha256") != execution["original_search_spec"]["sha256"]):
        raise ValueError("cache producer spec does not derive from the accepted public spec")
    expected_producer_spec = dict(read(base_spec_path))
    expected_producer_spec["output_dir"] = producer_spec.get("output_dir")
    if producer_spec != expected_producer_spec or producer_spec.get("output_dir") == read(base_spec_path).get("output_dir"):
        raise ValueError("cache producer spec has changes beyond a fresh output directory")
    wrapper_stage = wrapper_spec.get("stage_receipt")
    if not wrapper_stage:
        cache_block = wrapper_spec.get("cache", {})
        wrapper_stage = {"path": cache_block.get("stage_receipt_path"),
                         "sha256": cache_block.get("stage_receipt_sha256")}
    if wrapper_receipt.get("stage_receipt") != execution["stage_receipt"]:
        raise ValueError("wrapper receipt does not bind the admitted source cache")
    if (Path(wrapper_stage["path"]).resolve() != Path(execution["stage_receipt"]["path"]).resolve()
            or wrapper_stage["sha256"] != execution["stage_receipt"]["sha256"]):
        raise ValueError("wrapper spec does not bind the admitted source cache")
    validation = wrapper_receipt.get("cache_validation", {})
    wrapper_cache = wrapper_receipt.get("cache_review", {})
    manager_review_path = validation.get("manager_review_path") or wrapper_cache.get("manager_review_path")
    manager_review_sha = validation.get("manager_review_sha256") or wrapper_cache.get("manager_review_sha256")
    if (Path(manager_review_path or "").resolve() != Path(execution["cache_review"]["path"]).resolve()
            or manager_review_sha != execution["cache_review"]["sha256"]):
        raise ValueError("wrapper receipt does not bind the manager-reviewed cache")
    role_audit_path = validation.get("independent_role_audit_path") or wrapper_spec.get("role_audit", {}).get("path")
    role_audit_sha = validation.get("independent_role_audit_sha256") or wrapper_spec.get("role_audit", {}).get("sha256")
    if (Path(role_audit_path or "").resolve() != Path(request["role_audit"]["path"]).resolve()
            or role_audit_sha != request["role_audit"]["sha256"]):
        raise ValueError("cache verification is not bound to this role audit")
    stage_impl_path = validation.get("stage_implementation_path") or wrapper_spec.get("cache", {}).get("stage_implementation_path")
    stage_impl_sha = validation.get("stage_implementation_sha256") or wrapper_spec.get("cache", {}).get("stage_implementation_sha256")
    if (Path(stage_impl_path or "").resolve() != Path(execution["stage_implementation"]["path"]).resolve()
            or stage_impl_sha != execution["stage_implementation"]["sha256"]):
        raise ValueError("cache verification is not bound to the staged-cache producer")
    if Path(wrapper_receipt.get("producer", {}).get("search_receipt_path", "")).resolve() != Path(request["base_search_receipt"]["path"]).resolve():
        raise ValueError("wrapper receipt does not name the reviewed public search output")
    if wrapper_receipt.get("producer", {}).get("search_receipt_sha256") != request["base_search_receipt"]["sha256"]:
        raise ValueError("wrapper receipt public search hash differs")
    if Path(wrapper_receipt.get("producer", {}).get("spec_path", "")).resolve() != producer_spec_path:
        raise ValueError("wrapper receipt does not execute the bound derived producer spec")
    if wrapper_receipt.get("producer", {}).get("spec_sha256") != execution["producer_spec"]["sha256"]:
        raise ValueError("wrapper receipt derived producer spec hash differs")
    if wrapper_receipt.get("producer", {}).get("module") != "experiments.benchmark_20261019.projection_search":
        raise ValueError("verified-cache wrapper did not call the frozen search producer")
    if wrapper_spec.get("producer", {}).get("module") != wrapper_receipt.get("producer", {}).get("module"):
        raise ValueError("wrapper spec and execution receipt name different producer modules")
    if wrapper_version.endswith("-v1"):
        consumer_spec = wrapper_spec.get("cache_consumer", {})
        consumer_receipt = wrapper_receipt.get("cache_consumer", {})
        if (Path(consumer_spec.get("path", "")).resolve() != Path(consumer_receipt.get("implementation_path", "")).resolve()
                or consumer_spec.get("sha256") != consumer_receipt.get("implementation_sha256")
                or Path(wrapper_spec.get("cache_consumer_spec", {}).get("path", "")).resolve()
                   != Path(consumer_receipt.get("path", "")).resolve()
                or wrapper_spec.get("cache_consumer_spec", {}).get("sha256") != consumer_receipt.get("sha256")):
            raise ValueError("wrapper packet and receipt do not bind the exact cache consumer/spec pair")
    else:
        for key in ("cache_verifier", "source_store_implementation"):
            if wrapper_receipt.get(key) != wrapper_spec.get(key):
                raise ValueError(f"Mini v2 wrapper receipt does not bind {key}")
    calls = wrapper_receipt.get("source_calls", {})
    executed_spec = read(request["base_search_spec"]["path"])
    query_rows = sum(int(executed_spec["roles"][name]["rows"]) for name in executed_spec["query_roles"])
    expected_reads = sum((int(executed_spec["roles"][name]["rows"]) + 127) // 128
                         for name in executed_spec["query_roles"]) + 3 * 128
    if (calls.get("open_calls") != 2 or calls.get("read_calls") != expected_reads
            or calls.get("requested_rows") != query_rows + 3 * 128):
        raise ValueError("verified-cache wrapper lacks source access counters")
    if request.get("base_search_job") != execution.get("scheduler_receipt"):
        raise ValueError("base search job differs from exact wrapper scheduler receipt")
    if request.get("base_search_spec") != execution.get("producer_spec"):
        raise ValueError("base search spec differs from the exact admitted producer spec")

    job_receipt = scheduler
    if job_receipt.get("status") != "complete" or job_receipt.get("returncode") != 0:
        raise ValueError("verified-cache scheduler execution did not complete successfully")
    if job_receipt.get("id") != scheduler_spec.get("id"):
        raise ValueError("verified-cache scheduler receipt/spec job IDs differ")
    if job_receipt.get("spec_sha256") != hashlib.sha256(json.dumps(scheduler_spec, sort_keys=True).encode()).hexdigest():
        raise ValueError("verified-cache scheduler spec hash does not match execution receipt")
    expected_outputs = sorted(map(str, scheduler_spec.get("expected_outputs", [])))
    if sorted(map(str, job_receipt.get("expected_outputs", []))) != expected_outputs:
        raise ValueError("verified-cache scheduler receipt outputs differ from its retained spec")
    if (str(Path(request["base_search_receipt"]["path"]).resolve()) not in expected_outputs
            or str(wrapper_receipt_path) not in expected_outputs):
        raise ValueError("verified-cache scheduler outputs omit the public or wrapper receipt")
    argv = scheduler_spec.get("argv", [])
    canonical_spec = (Path(root) / "jobs" / job_receipt["id"] / "spec.json").resolve()
    if (scheduler_spec_path != canonical_spec
            or requested_scheduler_spec_path != canonical_spec
            or str(canonical_spec) != request.get("base_search_job_spec", {}).get("path")
            or request.get("base_search_job_spec") != execution.get("scheduler_spec")):
        raise ValueError("scheduler spec is not the exact canonical retained job spec")
    expected_module = ("experiments.benchmark_20261019.verified_read_cache" if wrapper_version.endswith("-v1")
                       else "experiments.benchmark_20261019.verified_read_cache_v2")
    if (len(argv) != 4 or argv[0] != "/data/latent-basemap/cuml-env/bin/python"
            or argv[1] != "-m" or argv[2] != expected_module):
        raise ValueError("scheduler did not execute the qualified verified-read-cache wrapper")
    if Path(argv[3]).resolve() != wrapper_spec_path:
        raise ValueError("scheduler wrapper argv differs from the bound wrapper spec")
    for snapshot_key in ("source_snapshot_before", "source_snapshot_after"):
        snapshot_binding = job_receipt.get(snapshot_key)
        if not snapshot_binding:
            raise ValueError(f"scheduler lacks retained {snapshot_key}")
        snapshot_path = Path(snapshot_binding["path"]).resolve()
        snapshot = read(snapshot_path)
        files = snapshot.get("files", {})
        identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        checked[str(snapshot_path)] = identity
        if identity != snapshot_binding.get("identity_sha256") or snapshot.get("identity_sha256") != identity:
            raise ValueError(f"retained {snapshot_key} identity changed")
        required_code = [wrapper_spec.get("implementation"), wrapper_spec.get("producer"),
                         wrapper_spec.get("source_store_implementation"), wrapper_spec.get("cache_consumer"),
                         wrapper_spec.get("cache_facade"), wrapper_spec.get("cache_verifier"),
                         execution.get("stage_implementation")]
        for item in (entry for entry in required_code if entry):
            relative = Path(item["path"]).resolve().relative_to(Path(__file__).resolve().parents[2])
            object_path = Path(root)/"code"/"objects"/item["sha256"]
            if (files.get(str(relative)) != item["sha256"]
                    or sha(Path(item["path"]).resolve()) != item["sha256"]
                    or not object_path.is_file() or sha(object_path) != item["sha256"]):
                raise ValueError(f"retained {snapshot_key} does not bind unchanged execution code: {relative}")
    return {"wrapper_receipt": wrapper_receipt, "scheduler_receipt": job_receipt,
            "cache_admission": cache_admission, "cache_review": cache_review,
            "stage_receipt": stage_receipt}


def validate_cached_public_roles(base_spec: dict, wrapper_receipt: dict) -> None:
    roles = set(base_spec.get("query_roles", []))
    if roles != {"dev_queries", "ref_heldout", "projection"}:
        raise ValueError("cache execution must contain exactly the registered public query roles")
    if "test_queries" in base_spec.get("roles", {}) or any("test" in str(name).lower() for name in roles):
        raise ValueError("public cache producer spec must not reference sealed test queries")
    expected_cache_roles = {base_spec["roles"][role]["manifest_role"] for role in roles}
    actual_cache_roles = set(wrapper_receipt.get("cache_role_bindings", wrapper_receipt.get("role_bindings", {})))
    if actual_cache_roles != expected_cache_roles or any("test" in role.lower() for role in actual_cache_roles):
        raise ValueError("cache wrapper role bindings differ from the exact public role set")


def publish(root, request_path, output, *, preflight_only=False):
    if output.exists():
        raise FileExistsError(output)
    repo = Path(__file__).resolve().parents[2]
    request = read(request_path)
    checked = {}

    def verify(item):
        path = Path(item['path']).resolve()
        checked[str(path)] = sha(path)
        assert checked[str(path)] == item['sha256'], str(path)
        return path

    for name in ('role_manifest', 'role_audit', 'base_search_spec',
                 'base_search_receipt', 'base_search_job'):
        verify(request[name])
    manifest_path = Path(request['role_manifest']['path']).resolve()
    manifest = read(manifest_path)
    audit = read(request['role_audit']['path'])
    assert audit['status'] == 'passed' and not audit['failures']
    assert audit['manifest_sha256'] == request['role_manifest']['sha256']
    assert audit['manifest_id'] == manifest['manifest_id']
    dataset, n = request['dataset'], request['training_size']
    assert dataset == manifest['dataset_id']
    size = {524288: '512k', 2000000: '2m', 4000000: '4m'}[n]
    freeze_path = root/'registrations/evaluation-freeze-v1.json'
    assert sha(freeze_path) == '794ea32814debe4713223d4cbd1243ae501900826d30d8354aa374db124dab09'
    freeze = read(freeze_path)
    assert {'dataset': dataset, 'method': 'U2-d', 'training_size': n} in freeze['cells']
    base = read(request['base_search_spec']['path'])
    receipt = read(request['base_search_receipt']['path'])
    job = read(request['base_search_job']['path'])
    assert receipt['status'] == 'complete' and job['returncode'] == 0
    reconciliation = None
    if job['status'] != 'complete':
        # One retained execution succeeded but its scheduler expected the
        # wrong receipt basename. Only the independently reviewed, immutable
        # reconciliation is eligible; a failed executable is never eligible.
        item = request['base_search_reconciliation']
        assert item['sha256'] == '4d05658bd9f9901239f12b3f1a30b08ac7547c6e05f7bd9914621c4607225fd7'
        rp = verify(item)
        reconciliation = read(rp)
        assert reconciliation['schema'] == 'benchmark-scheduler-output-reconciliation-v1'
        assert reconciliation['status'] == 'passed'
        assert reconciliation['scheduler_receipt'] == request['base_search_job']
        assert reconciliation['accepted_artifact'] == request['base_search_receipt']
        assert reconciliation['role_audit'] == request['role_audit']
        assert job['status'] == 'failed'
        wrong = str(Path(base['output_dir']).resolve()/'source_search_receipt.json')
        assert job['expected_outputs'] == [wrong]
        assert job['reason'] == f"exit_code=0, missing_outputs={[wrong]!r}"
        assert not Path(wrong).exists()
        for key in ('all_neighbor_rows_shape_unique_in_range_finite_sorted',
                    'all_three_retained_exact_sample_recall_gates_pass',
                    'ordered_ids_and_physical_read_orders_match_audited_roles',
                    'scheduler_failure_retained', 'no_alias_or_rerun_created'):
            assert reconciliation[key] is True
        assert reconciliation['test_vectors_read'] is False
        assert reconciliation['unchanged_execution_code_sha256'] == receipt['code_sha256']
        for artifact in reconciliation['verified_output_artifacts']:
            assert Path(artifact['path']).stat().st_size == artifact['bytes']
            verify(artifact)
        verify(reconciliation['reference_gather_payload_verified'])
    cached_execution = None
    if 'verified_cache_execution' in request:
        cached_execution = verify_verified_cache_execution(root, request, checked)
        assert Path(cached_execution['wrapper_receipt']['producer']['search_receipt_path']).resolve() == Path(request['base_search_receipt']['path']).resolve()
        job_spec = cached_execution['scheduler_receipt']
        job_spec = read(Path(request['verified_cache_execution']['scheduler_spec']['path']).resolve())
    else:
        job_spec = read(root/'jobs'/job['id']/'spec.json')
        assert job['spec_sha256'] == hashlib.sha256(json.dumps(job_spec, sort_keys=True).encode()).hexdigest()
    if request.get('base_search_job_spec'):
        assert read(verify(request['base_search_job_spec'])) == job_spec
    target_spec = str(Path(request['base_search_spec']['path']).resolve())
    if cached_execution is None:
        assert job_spec['argv'] in ([
            '/data/latent-basemap/cuml-env/bin/python', '-m',
            'experiments.benchmark_20261019.projection_search', target_spec], [
            '/data/latent-basemap/cuml-env/bin/python',
            str(repo/'experiments/benchmark_20261019/projection_search.py'), target_spec])
    else:
        wrapper_spec = read(request['verified_cache_execution']['wrapper_spec']['path'])
        assert job_spec == read(request['verified_cache_execution']['scheduler_spec']['path'])
        assert Path(wrapper_spec['producer_spec']['path']).resolve() == Path(request['base_search_spec']['path']).resolve()
        assert wrapper_spec['producer_spec']['sha256'] == request['base_search_spec']['sha256']
        if wrapper_spec.get('schema', '').endswith('-v1'):
            assert wrapper_spec['cache_consumer']['sha256'] == cached_execution['wrapper_receipt']['cache_consumer']['implementation_sha256']
        else:
            for key in ('cache_verifier', 'source_store_implementation'):
                assert wrapper_spec[key] == cached_execution['wrapper_receipt'][key]
        validate_cached_public_roles(base, cached_execution['wrapper_receipt'])
    if reconciliation is None:
        assert str(Path(request['base_search_receipt']['path']).resolve()) in job['expected_outputs']
    assert Path(base['output_dir']).resolve()/'search_receipt.json' == Path(request['base_search_receipt']['path']).resolve()
    assert receipt['dataset'] == base['dataset']
    for key, expected in (('role_manifest_id', manifest['manifest_id']),
                          ('role_manifest_sha256', request['role_manifest']['sha256'])):
        assert receipt[key] == base[key] == expected
    assert Path(base['role_manifest_path']).resolve() == manifest_path
    assert base['roles']['train']['rows'] == receipt['reference_rows'] == n
    assert base['roles']['train']['manifest_role'] == 'train_'+size
    assert set(base['query_roles']) == set(receipt['role_names']) == {'dev_queries', 'ref_heldout', 'projection'}
    assert 'test_queries' not in base['roles'] and receipt.get('test_gate') is None
    recipe = {'audit_queries': 128, 'audit_seed': 20261019,
              'build_algo': 'nn_descent', 'candidate_count': 128,
              'gate_mean_recall': .95, 'gate_p10_recall': .9,
              'graph_degree': 64, 'intermediate_graph_degree': 128,
              'itopk_size': 256, 'nn_descent_niter': 20,
              'query_batch_rows': 128, 'search_width': 8}
    for key, value in recipe.items():
        assert base[key] == value, key
    for role, value in receipt['query_results'].items():
        qualification = value['exact_sample_audit']
        assert qualification == receipt['exact_sample_audit'][role]
        assert qualification['queries'] == 128 and qualification['gate']['passed'] is True
        assert qualification['mean_recall_at_15'] >= .95 and qualification['p10_recall_at_15'] >= .9
        assert qualification['fractional_boundary_ties'] is True
        assert value['query_rows'] == base['roles'][role]['rows']
    # Only dependencies actually used by the public-role search must be
    # unchanged throughout that execution and match the current implementation.
    core = [repo/'experiments/benchmark_20261019'/(name+'.py') for name in
            ('projection_search', 'native_fit', 'source_store', 'schema')]
    core.append(repo/'basemap/run_controller.py')
    before = read(job['source_snapshot_before']['path'])['files']
    after = read(job['source_snapshot_after']['path'])['files']
    reviewed_changes = {
        'experiments/benchmark_20261019/projection_search.py': (
            'b25151f696ec7dc3c9bcf198dba6a32a725b452f7d3c9e0efbb04e6748b734c0',
            'b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa',
            'Root reviewed retained source diff: adds actual-input gate binding only; public-role search numerics unchanged.'),
        'experiments/benchmark_20261019/schema.py': (
            'efb641b7ac7bda702d547aef42407e1b8d5e178495fb606f0dbbdd3f038c273c',
            'a89326fe58dee2bd66d8012c8f5e844107fe0ff6d61bedd9812755587266893c',
            'Root reviewed retained source diff: adds the exact audited Wiki partial-role contract; no numeric search change.'),
    }
    applied_changes = {}
    for path in core:
        name = str(path.relative_to(repo))
        assert before[name] == after[name], name
        if before[name] != sha(path):
            old, new, reason = reviewed_changes[name]
            assert (before[name], sha(path)) == (old, new), name
            assert sha(root/'code/objects'/old) == old
            applied_changes[name] = {'before': old, 'current': new, 'review': reason}
    assert receipt['code_sha256'] == before[str(core[0].relative_to(repo))]
    spec = deepcopy(base)
    context = {'scope': 'shared_train_support_for_registered_'+size+'_methods', 'training_size': n}
    spec.update(dataset=dataset, query_roles=['test_queries'],
                output_dir=str(root/'test-source-search-v2'/(dataset+'-'+size)),
                test_gate_context=context)
    assert not Path(spec['output_dir']).exists()
    artifacts = derive_source_search_gate_artifacts(spec)
    contract = audit_manifest(spec)
    assert contract['role_manifest_id'] == manifest['manifest_id']
    assert receipt['reference_identity']['ids_sha256'] == manifest['role_id_sha256']['train_'+size]
    assert receipt['reference_identity']['store_rows_sha256'] == manifest['role_array_sha256']['train_'+size]
    code = [binding(path) for path in core]
    code += [binding(repo/'experiments/benchmark_20261019'/(name+'.py'))
             for name in ('gated_test_inference', 'test_gate')]
    def role_binding(section):
        path = Path(manifest[section]['test_queries'])
        return binding(path if path.is_absolute() else manifest_path.parent/path)
    grant = {'id': request['operation_id'], 'purpose': 'source_search',
             'dataset': dataset, 'context': context,
             'role_manifest': request['role_manifest'], 'role_audit': request['role_audit'],
             'query_selector': role_binding('role_arrays'), 'query_ids': role_binding('role_id_arrays'),
             'artifacts': {key: binding(path) for key, path in artifacts.items()}, 'code': code,
             'qualified_public_execution': request.get('verified_cache_execution')}
    if preflight_only:
        return {'status': 'preflight_passed', 'request': binding(request_path),
                'checked_files': checked, 'reference_count': n,
                'test_query_vectors_read': False, 'output_created': False,
                'qualified_public_execution': request.get('verified_cache_execution')}
    output.mkdir(parents=True)
    review = {'status': 'passed', 'failures': [], 'request': binding(request_path),
              'checked_files': checked, 'reference_count': n, 'search_recipe': recipe,
              'public_role_search_qualifications': receipt['exact_sample_audit'],
              'execution': request['base_search_job'],
              'qualified_public_execution': request.get('verified_cache_execution'),
              'qualified_public_source_calls': (cached_execution['wrapper_receipt']['source_calls']
                                                if cached_execution else None),
              'execution_reconciliation': request.get('base_search_reconciliation') if reconciliation else None,
              'reviewed_code_transitions': applied_changes,
              'unrelated_source_changes': job['source_files_changed_during_job'],
              'test_query_vectors_read': False, 'quality_outcomes_used_for_selection': False,
              'reviewer': binding(__file__)}
    write(output/'input-review.json', review)
    gate = {'schema': 'benchmark-sealed-test-gate-v1', 'status': 'authorized', 'issued_by': '/root',
            'issued_utc': datetime.now(timezone.utc).isoformat(), 'stage': 'frozen_evaluation',
            'policy': {'prior_sealed_roles_remain_excluded': True,
                       'no_recipe_selection_from_test': True, 'report_all_registered_completed': True},
            'freeze': binding(freeze_path), 'request': binding(request_path),
            'manager_input_review': binding(output/'input-review.json'),
            'scope': 'Approximate insertion neighbors; exact source truth is a separate operation.',
            'grants': [grant], 'publisher': binding(__file__)}
    gate_path = output/'gate.json'; write(gate_path, gate)
    spec.update(test_gate_path=str(gate_path), test_gate_sha256=sha(gate_path), test_gate_grant=grant['id'])
    preflight = require_test_gate(spec, purpose='source_search', dataset=dataset,
        role_manifest_path=manifest_path, context=context, artifacts=artifacts)
    spec_path = output/'search.spec.json'; write(spec_path, spec)
    job = {'id': grant['id'], 'argv': ['/data/latent-basemap/cuml-env/bin/python', '-m',
           'experiments.benchmark_20261019.projection_search', str(spec_path)],
           'threads': 4, 'memory_gib': 12, 'disk_gib': .2, 'seconds': 300,
           'gpu': True, 'is_fit': False,
           'expected_outputs': [str(Path(spec['output_dir'])/'search_receipt.json')]}
    write(output/'search.job.json', job)
    publication = {'status': 'published', 'gate': binding(gate_path),
                   'job': binding(output/'search.job.json'),
                   'input_review': binding(output/'input-review.json'),
                   'consumer_metadata_preflight': preflight, 'test_query_vectors_read': False}
    write(output/'publication.json', publication)
    return publication


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'request', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    print(json.dumps(publish(args.root.resolve(), args.request.resolve(), args.output.resolve(),
                             preflight_only=args.preflight_only)))
