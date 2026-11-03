"""Manager checks for frozen v3 report jobs; no score arithmetic is run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from . import run_method_comparison_report_v3 as runner
from .publish_first_test_gate import binding, read, sha, write


PINS = {
    'method_comparison_report_adapter_v3.py': '9a8472ca11a9b801f10b3680b8401df8f139db0aff70e0e8aa1fdbdf71e09ee7',
    'run_method_comparison_report_v3.py': 'cbe93d7623a9ee721ae0f9acd24278a03e7119f8ec0de4ccc0073903794c8a99',
    'tests/test_report_adapter_v3.py': '5cdfef3746beed0512ebd21057862a08ad41438f67949c18fcaf28cee7f9a680',
    'tests/test_report_runner_v3.py': '2422a601614bda7cd3977f850ac7435f192e3537f72f0a9a937ab8ebb599c2bd',
    'report.py': '9f9497f96359a96812460a26cbd9664c6e4384e5d816fc93f5fbadcbbc1c5354',
    'metrics.py': '14ffca9867a32dcc68cb9732dc3d4cf7bbd83f8a14f623ef4de5b25f16627a69',
}
REG = '59d55f7b5762fb23c07405301a9b117a3feeecada95fb55123185d7de7f3ca7c'


def review(root, packet_path, output):
    assert not output.exists()
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    packet = read(packet_path)

    def verify(item):
        assert binding(item['path']) == item, item
        return Path(item['path'])

    for name, digest in PINS.items():
        assert sha(here/name) == digest, name
    test = packet['scheduler_test']
    receipt = read(verify(test['receipt']))
    spec = read(verify(test['spec']))
    retained = read(root/'jobs'/receipt['id']/'spec.json')
    assert spec == retained
    assert receipt['status'] == 'complete' and receipt['returncode'] == 0
    assert receipt['spec_sha256'] == hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    suites = ET.parse(verify(test['junit'])).getroot()
    cases = list(suites.iter('testcase'))
    assert len(cases) == 8 and not any(list(c) for c in cases)
    for key in ('source_snapshot_before', 'source_snapshot_after'):
        snapshot = read(receipt[key]['path'])
        files = snapshot['files']
        identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        assert identity == snapshot['identity_sha256'] == receipt[key]['identity_sha256']
        for name, digest in PINS.items():
            relative = str((here/name).relative_to(repo))
            assert files[relative] == digest, (key, name)
            assert sha(root/'code/objects'/digest) == digest
    runner.adapter.frozen_function_bindings()
    inventory = read(verify(packet['report_job_drafts']))
    checked = []
    for item in packet['report_bundles']:
        path = verify(item)
        bundle, registration, cells = runner.validate_bundle(path, load_values=False)
        assert bundle['reporting_registration']['sha256'] == REG
        assert sha(bundle['reporting_registration']['path']) == REG
        n = bundle['training_rows']
        assert n in (524288, 2000000, 4000000)
        dataset = bundle['dataset_id']
        size = {524288: '512k', 2000000: '2m', 4000000: '4m'}[n]
        expected_refs = set(bundle['reference_panels'])
        aliases = {f'ref_train_{size}': f'ref-train-{size}',
                   f'train_union_proj_3x_{size}': 'train_union_proj_3x'}
        canonical = lambda panel: aliases.get(panel, panel)
        assert {canonical(p) for p in expected_refs} == {f'ref-train-{size}', 'ref_heldout_1000000', 'train_union_proj_3x'}
        assert len(bundle['reference_panels']) == 3
        methods = [c['cell']['method'] for c in cells]
        assert len(set(methods)) == len(methods)
        assert set(methods) in ({'N2', 'U2-d'}, {'N2', 'U2-d', 'U2-n60'})
        assert set(methods) == set(bundle['methods'])
        manifests = set()
        for record in cells:
            cell = record['cell']
            assert cell['dataset_id'] == dataset and cell['training_rows'] == n
            manifests.add(cell['manifest_id'])
            expected_keys = {f'{q}::{r}' for q in ('dev_queries', 'fitted_train_prefix4096') for r in expected_refs}
            assert len(cell['panels']) == len(record['panels']) == 6
            assert set(record['panels']) == expected_keys
            assert cell.get('cohorts')
            fits = set()
            for key, panel in record['panels'].items():
                summary = read(panel['summary_path'])
                identity = summary['comparison_identity']
                assert identity['map_dimensions'] == 2
                ref = canonical(key.split('::')[1])
                assert identity['reference_count'] == (n if ref.startswith('ref-train') else 1000000 if ref.startswith('ref_heldout') else 3*n)
                fits.add(panel['fit_receipt_sha256'])
            assert len(fits) == 1
        assert len(manifests) == 1
        matching = [entry for entry in inventory['drafts'] if entry['input_bundle'] == item]
        assert len(matching) == 1
        inventory_entry = matching[0]
        assert inventory_entry['dataset_id'] == dataset and inventory_entry['training_rows'] == n
        assert set(inventory_entry['methods']) == set(methods)
        job_path = verify(inventory_entry['scheduler_spec'])
        job = read(job_path)
        argv = job['argv']
        assert argv[:5] == [str(repo/'.venv/bin/python'), '-m', 'experiments.benchmark_20261019.run_method_comparison_report_v3', '--input-bundle', str(path)]
        assert len(argv) == 7 and argv[5] == '--output'
        assert job['expected_outputs'] == [argv[6]] and not Path(argv[6]).exists()
        assert not (root/'jobs'/job['id']).exists()
        assert job['threads'] == 2 and job['memory_gib'] == 1 and job['seconds'] == 600
        assert job['gpu'] is False and job['is_fit'] is False and job['disk_gib'] == .02
        # The inventory must retain this exact job file, including its bytes.
        assert str(job_path) in json.dumps(inventory) and sha(job_path) in json.dumps(inventory)
        checked.append({'dataset_id': dataset, 'training_rows': n, 'methods': methods,
                        'bundle': item, 'scheduler_spec': binding(job_path),
                        'claim_scope': 'pilot_only' if n < registration['comparative_claim_min_training_rows'] else 'registered_comparison'})
    write(output, {'schema': 'benchmark-method-report-manager-admission-v1', 'status': 'admitted',
                   'failures': [], 'qualification_packet': binding(packet_path),
                   'reviewer': binding(__file__), 'qualified_source_sha256': PINS,
                   'score_values_read': False, 'jobs': checked,
                   'execution_order': 'FineWeb 512K first; other admitted jobs follow only after root review of that report.',
                   'resource_policy': 'Sequential jobs within the data_roles 2 CPU / 1 GiB pool.'})
    print(binding(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    review(args.root, args.packet, args.output)
