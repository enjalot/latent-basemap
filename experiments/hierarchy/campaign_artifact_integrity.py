"""Rehash the selected audit evidence and build inputs for campaign closeout.

This verifies retained bytes and reviewed figure bindings. Scientific decisions
remain the responsibility of the independent study audits and final review.
"""
import os
from pathlib import Path
import time
from hierarchy_common import H, read, write, now, sha, checked, guard

OUT = H/os.environ.get('HIERARCHY_ARTIFACT_AUDIT_NAME', 'campaign-artifact-integrity-v1')
EXPECTED = {}
ORIGINS = {}
ROOTS = {}
REDUNDANT_CATALOGS = []


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def add(path, digest, origin):
    path = str(Path(path)); assert len(digest) == 64
    if path in EXPECTED: assert EXPECTED[path] == digest, f'Conflicting binding for {path}'
    EXPECTED[path] = digest; ORIGINS.setdefault(path, []).append(origin)


def digests(value):
    if isinstance(value, dict):
        for v in value.values(): yield from digests(v)
    elif isinstance(value, list):
        for v in value: yield from digests(v)
    elif isinstance(value, str) and len(value) == 64: yield value


def root(name):
    folder = H/name; check(); terminal = read(folder/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['worker_exited'] and terminal['returncode'] == 0
    checked(folder/'summary.json', terminal['summary_sha256']); summary = read(folder/'summary.json')
    assert summary['status'] == 'complete'
    for p in [folder/'terminal.json', folder/'summary.json']: add(p, sha(p), name)
    ROOTS[name] = {'terminal_sha256': sha(folder/'terminal.json'), 'summary_sha256': terminal['summary_sha256']}
    return folder, summary


def run():
    tick = time.monotonic(); intent = read(H/'campaign-artifact-integrity-intent-v1.json'); write(OUT/'contract.json', intent)
    for path, digest in intent['input_sha256'].items(): check(); checked(path, digest); add(path, digest, 'intent')
    for name in intent['independent_audit_roots']:
        folder, summary = root(name); anchored = set(digests(summary)); catalogs = list(folder.glob('*bindings.json'))
        assert catalogs, name
        anchored_entries = {}
        for p in catalogs:
            if sha(p) not in anchored: continue
            for path, value in read(p).items():
                if path in anchored_entries: assert anchored_entries[path] == value
                anchored_entries[path] = value
        assert anchored_entries, name
        for p in catalogs:
            digest = sha(p); catalog = read(p)
            assert isinstance(catalog, dict) and all(isinstance(v, str) for v in catalog.values())
            if digest not in anchored:
                # A completed multi-stage audit may retain an intermediate
                # catalog. Accept it only as a redundant exact subset of the
                # final catalog anchored in the successful terminal receipt.
                assert all(anchored_entries.get(path) == value for path, value in catalog.items()), str(p)
                REDUNDANT_CATALOGS.append({'path': str(p), 'entries': len(catalog), 'sha256': digest, 'all_entries_anchored_in_final_catalog': True})
            add(p, digest, name)
            for path, value in catalog.items(): add(path, value, name)
    folder, summary = root('openalex-reproducibility-inputs-v1')
    catalog = folder/'input-files.json'; checked(catalog, summary['input_files_sha256']); add(catalog, summary['input_files_sha256'], folder.name)
    inputs = read(catalog); assert len(inputs) == summary['verified_files'] == 1678
    for path, value in inputs.items():
        assert Path(path).stat().st_size == value['bytes']; add(path, value['sha256'], folder.name)
    for key, name in [('recipe_sha256', 'recipe.json'), ('window_manifest_sha256', 'windows.json')]: add(folder/name, summary[key], folder.name)
    assert summary['original_final_test_used'] is False and summary['full125M_coordinates_created'] is False
    heads = summary['original_six_baseline_heads']['models']; assert {(x['rows'], x['dimension']) for x in heads} == {(n,d) for n in [2000000,4000000,12000000] for d in [2,3]}
    for head in heads:
        add(head['model'], head['model_sha256'], 'six_original_heads'); add(head['receipt'], head['receipt_sha256'], 'six_original_heads')
    for name in intent['additional_data_roots']:
        folder, summary = root(name)
        for filename, digest in summary.get('files', {}).items(): add(folder/filename, digest, name)
    total_figures = 0
    for name, expected_count in intent['figure_bundles'].items():
        folder, summary = root(name); review_path = folder/'visual-review.json'; review = read(review_path)
        assert review['status'] in ['passed', 'complete'] and review['summary_sha256'] == sha(folder/'summary.json')
        assert not review.get('remaining_issues', [])
        add(review_path, sha(review_path), name)
        figures = [p for p in folder.glob('*.png')]; assert len(figures) == expected_count
        total_figures += len(figures)
        for filename, digest in summary['files'].items(): add(folder/filename, digest, name)
        # Figure data and binding catalogs must themselves be rooted in the
        # completed renderer receipt, not inferred from a file being present.
        anchored = set(digests(summary))
        for p in folder.glob('*bindings.json'):
            digest = sha(p); assert digest in anchored; add(p, digest, name)
            for path, value in read(p).items(): add(path, value, name)
        for p in folder.glob('*data.json'):
            digest = sha(p); assert digest in anchored; add(p, digest, name)
        for filename, digest in review.get('inspected_png_sha256', {}).items():
            assert EXPECTED[str(folder/filename)] == digest
    assert total_figures == sum(intent['figure_bundles'].values())
    failures = []; size = 0
    for i, (path, expected) in enumerate(sorted(EXPECTED.items())):
        check(); p = Path(path)
        if not p.is_file(): failures.append({'path': path, 'reason': 'missing'}); continue
        actual = sha(p); size += p.stat().st_size
        if actual != expected: failures.append({'path': path, 'reason': 'changed', 'expected': expected, 'actual': actual, 'origins': ORIGINS[path]})
        if i % 256 == 0: write(OUT/'progress.json', {'status': 'final_artifact_rehash', 'utc': now(), 'checked': i+1, 'total': len(EXPECTED), 'bytes_read': size})
    write(OUT/'roots.json', ROOTS); write(OUT/'expected-sha256.json', EXPECTED); write(OUT/'binding-origins.json', ORIGINS); write(OUT/'issues.json', failures)
    write(OUT/'redundant-intermediate-catalogs.json', REDUNDANT_CATALOGS)
    assert not failures, f'{len(failures)} retained-artifact integrity failures'
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'all_selected_bound_artifacts_current_and_exact': True, 'verified_files': len(EXPECTED), 'verified_bytes_sum_not_unique_disk': size,
          'completed_audit_roots': len(intent['independent_audit_roots']), 'reviewed_figure_count': total_figures,
          'original_six_baseline_heads_rehashed': True, 'selected1678input_inventory_rehashed': True,
          'files': {p.name: sha(p) for p in OUT.glob('*.json') if p.name not in ['summary.json','resource-progress.json','progress.json','launch.json']},
          'scientific_scores_recomputed': False, 'production_promotion': False, 'campaign_complete': False,
          'scope': 'Current byte-integrity audit of selected completed scientific audits, retained build inputs and visually reviewed report figures. Completeness of scientific claims, protected-role policy, runtime limits, original deadlines and final recommendation require the separate completion review. Full source files represented only by upstream exhaustive-scan hashes are not silently claimed rehashed here.'})


if __name__ == '__main__': run()
