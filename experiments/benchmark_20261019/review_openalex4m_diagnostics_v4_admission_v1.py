"""Admit the two 4M panel aliases after exact diff and retained execution checks."""
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from .manager_checkpoint_0808_v1 import ROOT, REPO, bind, bound, execute, read, sha


def main():
    base = 'experiments/benchmark_20261019/'
    old_code, new_code = base+'registered_diagnostics_v3.py', base+'registered_diagnostics_v4.py'
    assert sha(REPO/old_code) == 'a81059f69b2c9a83ae83ed1546a562630b95546bc20d1cedbe7e0acb84fe3889'
    assert sha(REPO/new_code) == 'adb2bc5a45d28dd20bf2b9c7d77d6992b96a24e618a1ee09541be2c40a94a499'
    old_text, new_text = (REPO/old_code).read_text(), (REPO/new_code).read_text()
    additions = ['        "ref_train_4m": "ref-train-4m",\n',
                 '        "train_union_proj_3x_4m": "train_union_proj_3x",\n']
    for addition in additions:
        assert new_text.count(addition) == 1
        new_text = new_text.replace(addition, '')
    assert new_text == old_text
    prior = read(ROOT/'reports/diagnostics-refresh-v1/manager-execution-closure-v1.json')
    producer_deps = dict(prior['executions'][1]['unchanged_dependencies'])
    producer_deps.pop(old_code)
    producer_deps[new_code] = sha(REPO/new_code)
    reviewer_deps = prior['executions'][0]['unchanged_dependencies']
    preflight = base+'preflight_registered_diagnostic_inputs_v3.py'
    test = base+'tests/test_registered_diagnostics_v4.py'
    assert sha(REPO/preflight) == '048a399b904c90c3dfea199d942aa7eb3297acbe0d0032732508645ae168677a'
    assert sha(REPO/test) == 'd176dcaf446768159e5c1a902104b44a26449f8e0d9a4b17617bf15d604e0a8e'
    old_input = ROOT/'jobs/specs/openalex-denseon-rowwise4m-N2-registered-diagnostics-v1.input.json'
    new_input = ROOT/'jobs/specs/openalex-denseon-rowwise4m-N2-registered-diagnostics-v2.input.json'
    assert sha(old_input) == '6759740df74889c5243f5ed0567030ff74c46f76a24a7b248826314b76d04c89'
    assert sha(new_input) == '22044f1991ddc792c23c773b25ec7d8b692de20ad5a201878f07cc78d3286e93'
    a, b = read(old_input), read(new_input)
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {'implementation', 'output', 'source_artifact_path'}
    assert b['implementation'] == bind(REPO/new_code)
    for key in ('output', 'source_artifact_path'):
        assert b[key] == a[key].replace('/diagnostics-v3/', '/diagnostics-v4/')
    for key in ('coordinate_review', 'fit_receipt', 'fit_review', 'role_audit', 'role_manifest', 'diagnostics_registration'):
        bound(b[key])
    preflight_path = ROOT/'reports/openalex4m-diagnostics-metadata-preflight-v2.json'
    assert sha(preflight_path) == 'a39891dffcf649afef7386e8d5cfce98b1659f6dac7e27030a949091d672af5d'
    p = read(preflight_path)
    assert p['status'] == 'passed' and not p['failures']
    assert p['source_vector_values_read'] is False and p['test_role_accessed'] is False
    assert len(p['cells']) == 1 and p['cells'][0]['input_spec'] == bind(new_input)
    assert p['cells'][0]['source_store_boundary_reached'] is True
    junit = ROOT/'reports/openalex4m-diagnostics-v4-tests-v1.xml'
    assert sha(junit) == 'e789932124c886ebd5732719653d061f229e9077448f3aea18feef31ebc7afc9'
    suites = list(ET.parse(junit).getroot().iter('testsuite'))
    assert sum(int(s.attrib['tests']) for s in suites) == 14
    assert all(int(s.attrib.get(k, 0)) == 0 for s in suites for k in ('failures', 'errors', 'skipped'))
    executions = [execute('openalex-diagnostics-v4-tests-v1', {**producer_deps, old_code: sha(REPO/old_code), test: sha(REPO/test)}),
                  execute('openalex-denseon-rowwise4m-N2-diagnostics-metadata-preflight-v2', {**producer_deps, preflight: sha(REPO/preflight)})]
    jobs = []
    for suffix, expected in [('registered-diagnostics-v2', '3616bacaf8e87fe265c876257462924224505721b25d8bf3521c6a5052dcf1ba'),
                             ('registered-diagnostics-independent-review-v2', 'fab5cbffb553281d81a99c91a5eb413922af8aacbe20e8233e8303eb759d1c6f')]:
        path = ROOT/f'jobs/specs/openalex-denseon-rowwise4m-N2-{suffix}.job.json'
        assert sha(path) == expected
        job = read(path)
        assert job['threads'] == 2 and job['memory_gib'] == 6 and not job['gpu'] and not job['is_fit']
        assert job['seconds'] <= 1800
        assert all(not __import__('pathlib').Path(v).exists() for v in job['expected_outputs'])
        jobs.append(bind(path))
    result = {'schema': 'manager-registered-diagnostics-v4-admission-v1', 'status': 'admitted', 'failures': [],
              'reviewed_utc': datetime.now(timezone.utc).isoformat(), 'reviewer': bind(__file__),
              'input': bind(new_input), 'producer_job': jobs[0], 'reviewer_job': jobs[1],
              'producer_dependencies': producer_deps, 'reviewer_dependencies': reviewer_deps,
              'preflight': bind(preflight_path), 'qualification': {'junit': bind(junit), 'passed': 14},
              'executions': executions, 'source_arrays_or_score_values_read': False,
              'scope': 'Exactly two metadata aliases added; all numerical producer text unchanged. Run producer then unchanged independent numerical reviewer within data_roles allocation. ROOT execution and board closure required.'}
    out = ROOT/'reports/openalex4m-N2-diagnostics-manager-admission-v2.json'
    with out.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps(bind(out)))


if __name__ == '__main__':
    main()
