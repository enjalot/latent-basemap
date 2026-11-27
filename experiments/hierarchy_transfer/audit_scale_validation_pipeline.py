"""Audit full qualification coverage and physical cost before fresh nomination."""
import os
from pathlib import Path
import time
from common import H, guard, read, write, sha, now, alive
from audit_validation_preparation import Audit
from fresh_validation_math import key, recipe_digest, REGISTRY_SHA


def physical_bytes(paths):
    seen, count = set(), 0
    for root in paths:
        for p in root.rglob('*') if root.is_dir() else [root]:
            if not p.is_file(): continue
            try: st = p.stat()
            except FileNotFoundError: continue  # A monitor's atomic-write temporary may disappear.
            identity = (st.st_dev, st.st_ino)
            if identity not in seen: seen.add(identity); count += st.st_blocks*512
    return count


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    registration_path = H/'fresh-scale-validation-registration-v1.json'; a.bind(registration_path)
    registration = read(registration_path); descriptor = registration['plan']
    a.bind(descriptor['path'], descriptor['sha256']); plan = read(descriptor['path'])
    assert plan['status'] == 'qualification_pipeline_not_nomination_or_fresh_opening'
    a.bind(H/'validation-reserved-role-registry-v1.json', REGISTRY_SHA)
    assert len(registration['tasks']) == 17
    stages, execution = {}, []
    for record in registration['tasks']:
        guard(); path = Path(record['path']); a.bind(path, record['sha256']); task = read(path)
        assert task['name'] == record['name'] and task['release'] == registration['release']
        assert task['release_sha256'] == registration['release_manifest_sha256']
        assert task['science_intent_sha256'] == descriptor['sha256']
        root, summary = a.stage(record['name']); stages[record['name']] = summary
        if summary.get('bindings_sha256'):
            a.bind(root/'bindings.json', summary['bindings_sha256'])
            for p, digest in read(root/'bindings.json').items(): a.bind(p, digest)
        a.bind(root/'launch.json'); launch = read(root/'launch.json'); terminal = read(root/'terminal.json')
        assert launch['task_sha256'] == record['sha256'] and terminal['worker_exited'] and terminal['returncode'] == 0
        assert not alive(launch['worker']), 'A completed qualification worker is unexpectedly still live'
        assert launch['absolute_deadline_timestamp'] == task['absolute_deadline_timestamp']
        assert launch['deadline_timestamp'] <= task['absolute_deadline_timestamp']
        resources = terminal['resources']
        assert resources['peak_group_RSS_bytes'] <= task['rss_gib']*2**30
        assert resources['sampled_aggregate_peak_bytes'] <= 96*2**30
        assert resources['minimum_available_host_bytes'] >= 16*2**30
        assert min(resources['minimum_free_bytes'].values()) >= 150*2**30
        assert resources['peak_GPU_bytes'] < 30000000000
        assert resources['last_allocated_campaign_bytes'] < 80*2**30
        execution.append({'stage': record['name'], 'task_sha256': record['sha256'],
            'summary_sha256': a.bind(root/'summary.json'), 'seconds': terminal['seconds'],
            'sampled_peak_RSS_bytes': resources['peak_group_RSS_bytes'], 'sampled_peak_GPU_bytes': resources['peak_GPU_bytes'],
            'minimum_free_bytes': resources['minimum_free_bytes'], 'worker_exit_verified': True})
    base = plan['base_catalog']; a.bind(base['path'], base['sha256']); original = read(base['path'])
    unchanged = {key(r): recipe_digest(r) for r in original['recipes']}; assert len(unchanged) == 128
    for stage, count in [('fresh-validation-catalog-v5', 160), ('fresh-validation-catalog-v6', 224), ('fresh-validation-catalog-v7', 232)]:
        path = H/stage/'catalog.json'; a.bind(path, stages[stage]['catalog_sha256']); catalog = read(path)
        current = {key(r): recipe_digest(r) for r in catalog['recipes']}
        assert len(current) == len(catalog['recipes']) == count and all(current[k] == v for k, v in unchanged.items())
        unchanged = current
    final = catalog; main = plan['main_replay']; wide = plan['wide_replay']; retained = plan['retained_replay']
    names = {p['name'] for p in original['populations']}; assert len(names) == 8
    core = {'monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb'}
    expected = {key(r) for r in original['recipes']}
    expected |= {f'{n}-{d}d/{label}' for n in names for d in [2, 3] for label in
        ['large_flat413long', 'backbone_fine15', 'backbone_blend_local25', 'backbone_blend_local50', 'backbone_blend_local75', 'backbone_blend_local100']}
    expected |= {f'{n}-{d}d/million200' for n in core for d in [2, 3]}
    assert set(unchanged) == expected and len(expected) == 232
    main_audit, wide_audit, retained_audit = [stages[x['audit']] for x in [main, wide, retained]]
    assert main_audit['unique_recipe_descriptors_qualified'] == main_audit['recipe_replay_cases_including_parent_overlap'] == 232
    assert main_audit['old_queries_per_recipe'] == 16 and main_audit['source_queries_including_repeated_replays'] == 128
    assert main_audit['source_truth_cohorts_routes_coordinates_and_scores_bit_exact']
    assert wide_audit['wide_recipe_descriptors_qualified'] == 104 and wide_audit['source_queries_replayed'] == 64
    assert wide_audit['coordinate_route_score_truth_and_cohort_replays_bitexact']
    assert retained_audit['recipes'] == 30 and retained_audit['oracle_score_cells'] == 1920
    assert retained_audit['common_references'] == 217782 and retained_audit['negative_gate_checks'] == 4
    assert retained_audit['qualified_opening_gate_accepted'] and retained_audit['retained_six_engines_unchanged']
    for spec in [main, wide]:
        source = H/spec['source']; gate = read(source/'opening-gate.json'); a.bind(source/'opening-gate.json')
        assert gate['status'] == 'passed' and gate['mode'] == 'development_canary' and not gate['fresh_vectors_read_before_this_receipt']
        assert stages[spec['source']]['mode'] == 'development_canary' and not stages[spec['source']]['fresh_vectors_source_truth_opened']
        assert not stages[spec['evaluation']]['fresh_quality_opened'] and not stages[spec['report']]['fresh_quality_opened']
        ip = H/spec['intent']; a.bind(ip); intent = read(ip)
        assert intent['mode'] == 'development_canary' and 'opening_contract' not in intent
    assert read(H/main['intent'])['development_query_positions'] == plan['old_query_positions']
    wide_catalog = H/plan['wide_catalog']['stage']/'catalog.json'
    a.bind(wide_catalog, stages[plan['wide_catalog']['stage']]['catalog_sha256']); wide_recipes = read(wide_catalog)['recipes']
    assert len(wide_recipes) == len({r['recipe_key'] for r in wide_recipes}) == 104
    expected_wide = {key(r) for r in final['recipes'] if r['name'] in core and r['label'] not in ['small200', 'small800']}
    assert {r['recipe_key'] for r in wide_recipes} == expected_wide
    for r in wide_recipes: assert r['main_recipe_sha256'] == unchanged[r['recipe_key']]
    source = H/main['source']
    for name in ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']:
        p = source/name/'support1048576/rehydration.json'; a.bind(p); receipt = read(p)
        assert receipt['status'] == 'passed' and receipt['streaming']['support_vector_disk_bytes'] == 0
        assert not receipt['reserved_query_vectors_or_quality_opened']
    assert stages[wide['source']]['temporary_disk_vector_bytes'] == 0
    generated = [H/c['intent_name'] for c in plan['catalog_chain'].values()]
    generated += [H/main['intent'], H/main['audit_intent'], H/plan['wide_catalog']['intent'], H/wide['intent'], H/retained['intent']]
    paths = [H/t['name'] for t in registration['tasks']]+generated+[out, registration_path, Path(descriptor['path'])]
    for p in generated: a.bind(p)
    write(out/'execution-resources.json', execution); write(out/'bindings.json', a.bindings)
    size = physical_bytes(paths); assert size < plan['resources']['incremental_artifact_cap_GiB']*2**30
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'main_exact_recipes_qualified': 232, 'wide_exact_recipes_qualified': 104, 'retained_exact_OpenAlex_recipes_qualified': 30,
        'original128_descriptors_unchanged_through_each_extension': True, 'old_queries_per_recipe': 16,
        'all17registered_tasks_and_worker_exits_verified': True, 'sampled_resources_within_original_caps': True,
        'incremental_physical_bytes': size, 'incremental_budget_GiB': .5,
        'embedding_vector_disk_copies': 0, 'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {'execution-resources.json': sha(out/'execution-resources.json')},
        'fresh_queries_opened': False, 'candidate_nomination': False,
        'scope': 'Full implementation inventory and old-query qualification coverage. Physical0.5GiB budget checked at completion; every study has live original80GiB campaign and resource guards. Short resource peaks between monitor samples remain unmeasured. Excludes shared frozen code and registry files; generated intents and this audit are included. Not fresh scientific evidence.'})
    assert physical_bytes(paths) < plan['resources']['incremental_artifact_cap_GiB']*2**30


if __name__ == '__main__': run()
