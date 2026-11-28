"""Stage a Jina multilingual 2M N2 public-dev replay after fit acceptance (correct nested receipt schema).

Reads only fit/review/config metadata and writes a parametric inference spec/job.
It refuses to stage until the exact completed fit and passed fit review exist.
No sealed role is opened and this script does not launch the replay.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
FIT = R / 'matrix-templates-v6/jina-multilingual-matrix-1bf1c2af3865/2m/N2/fit_receipt.json'
FIT_BINDING = R / 'matrix-templates-v6/jina-multilingual-matrix-1bf1c2af3865/2m/N2/fit_binding.json'
FIT_SPEC = R / 'matrix-templates-v6/jina-multilingual-matrix-1bf1c2af3865/2m/specs/N2.ready.v1.json'
GRAPH = R / 'matrix-templates-v6/jina-multilingual-matrix-1bf1c2af3865/2m/graph/graph_receipt.json'
FIT_REVIEW = R / 'reports/jina-multilingual-rowwise2m-N2-manager-fit-review-v1.json'
MANIFEST = R / 'datasets/jina-multilingual/roles-rowwise-v3/manifest.json'
AUDIT = R / 'reports/jina-multilingual-rowwise-role-independent-audit-v3.json'
SEARCH = R / 'test-source-search-v2/jina-multilingual-2m/search_receipt.json'
TEMPLATE = R / 'jobs/specs/jina-multilingual-rowwise512k-N2-test-inference-spec-v1.json'
SPEC = R / 'jobs/specs/jina-multilingual-rowwise2m-N2-test-inference-spec-v2.json'
JOB = R / 'jobs/specs/jina-multilingual-rowwise2m-N2-dev-replay-v2.job.json'
OUTPUT = R / 'reports/jina-multilingual-rowwise2m-N2-dev-replay-v2.json'
TEST_OUTPUT = R / 'test-inference-v11/jina-multilingual-rowwise2m-N2'
MID = '1bf1c2af3865169fd5060f6b13db8c3ac2df5aba8e5f2e4250fe5c1a601577c2'
MANIFEST_SHA = '51bf22c86c56f378c6d3e3b50825c81cff8a85186dc08118e11611185a6ad0d5'
AUDIT_SHA = '10806a9e7c6d4afe5ab7a99cbe86ce5d4b26b1c2d81aab18ac6c3b6250255491'

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()

def canonical_sha(value: dict) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()

def dump_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')

def main() -> None:
    required = (FIT, FIT_BINDING, FIT_SPEC, GRAPH, FIT_REVIEW, MANIFEST, AUDIT, SEARCH, TEMPLATE)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('fit/review/source prerequisites missing: ' + ', '.join(missing))
    fit, binding, cfg, graph, review, manifest, audit = [
        json.loads(p.read_text()) for p in (FIT, FIT_BINDING, FIT_SPEC, GRAPH, FIT_REVIEW, MANIFEST, AUDIT)
    ]
    if fit.get('status') != 'complete' or fit.get('binding') != binding:
        raise ValueError('fit receipt is incomplete or disagrees with immutable fit_binding')
    if fit.get('binding_sha256') != canonical_sha(binding):
        raise ValueError('fit receipt binding digest mismatch')
    if binding.get('dataset') != cfg.get('dataset') or binding.get('dataset') != 'jina-multilingual-rowwise-2m-1bf1c2af38-N2':
        raise ValueError('fit/config dataset binding mismatch')
    if binding.get('dimension') != 2 or binding.get('train_rows') != 2_000_000 or binding.get('role_manifest_id') != MID:
        raise ValueError('fit is not the registered Jina 2M N2 cell')
    if review.get('status') != 'passed' or review.get('failures'):
        raise ValueError('fit review is not passed')
    bound = review.get('fit_receipt', {})
    if bound.get('path') != str(FIT) or bound.get('sha256') != sha(FIT):
        raise ValueError('fit review does not bind this exact fit receipt')
    if manifest.get('manifest_id') != MID or manifest.get('dataset_id') != 'jina-multilingual' or sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError('Jina manifest identity mismatch')
    if audit.get('status') != 'passed' or audit.get('failures') or audit.get('manifest_sha256') != sha(MANIFEST) or sha(AUDIT) != AUDIT_SHA:
        raise ValueError('Jina role audit is not passed/bound')
    if not Path(fit.get('model_path', '')).is_file() or sha(Path(fit['model_path'])) != fit.get('model_sha256'):
        raise ValueError('saved fit model digest mismatch')
    if sha(SEARCH) != 'be59cc14c78d3574f7c2d73301839e81072b85c1ecfc9ead303dc2c53b1debbe' or json.loads(SEARCH.read_text()).get('status') != 'complete':
        raise ValueError('sealed source search is not the accepted Jina 2M search')
    for p in (SPEC, JOB, OUTPUT):
        if p.exists():
            raise FileExistsError(p)
    template = json.loads(TEMPLATE.read_text())
    spec = dict(template)
    spec.update({
        'dataset': 'jina-multilingual', 'fit_dataset': binding['dataset'], 'method': 'N2', 'method_id': 'N2',
        'dimension': 2, 'training_size': 2_000_000,
        'fit_binding_path': str(FIT_BINDING), 'fit_binding_sha256': sha(FIT_BINDING),
        'fit_receipt_path': str(FIT), 'fit_receipt_sha256': sha(FIT),
        'fit_spec_path': str(FIT_SPEC), 'fit_spec_sha256': sha(FIT_SPEC),
        'graph_receipt_path': str(GRAPH), 'graph_receipt_sha256': sha(GRAPH),
        'model_path': fit['model_path'], 'model_sha256': fit['model_sha256'],
        'role_manifest_path': str(MANIFEST), 'role_manifest_sha256': sha(MANIFEST), 'role_manifest_id': MID,
        'search_receipt_path': str(SEARCH), 'search_receipt_sha256': sha(SEARCH),
        'output_dir': str(TEST_OUTPUT), 'dev_replay_output': str(OUTPUT),
        'test_gate_context': {'method': 'N2', 'training_size': 2_000_000},
        'inference_batch_size': int(cfg['inference_batch_size']), 'torch_threads': int(cfg['torch_threads']),
        'memory_fraction': float(cfg['memory_fraction']),
    })
    dump_new(SPEC, spec)
    job = {
        'id': 'jina-multilingual-rowwise2m-N2-dev-replay-v2',
        'argv': [str(REPO / '.venv/bin/python'), '-m', 'experiments.benchmark_20261019.gated_parametric_test_inference_v2', str(SPEC), '--dev-replay'],
        'threads': 4, 'memory_gib': 12, 'disk_gib': 0.1, 'seconds': 900,
        'gpu': True, 'is_fit': False, 'env': {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
        'expected_outputs': [str(OUTPUT)],
    }
    dump_new(JOB, job)
    print(json.dumps({'status':'staged','spec_path':str(SPEC),'spec_sha256':sha(SPEC),'job_path':str(JOB),'job_sha256':sha(JOB),'output':str(OUTPUT)},indent=2,sort_keys=True))

if __name__ == '__main__':
    main()
