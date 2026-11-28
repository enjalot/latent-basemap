"""Stage CLIP 2M N2 public-dev replay after fit acceptance.

This metadata-only stager follows the qualified Jina 2M N2 replay pattern. It
requires the completed CLIP fit and accepted fit review, and writes a fresh
inference spec plus scheduler job. It does not open the sealed test role or
launch inference.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
BASE = R / 'matrix-templates-v5/monet-dino-full-matrix-11dfa12c08d4/2m'
FIT = BASE / 'N2-ready-retry44g/fit_receipt.json'
FIT_BINDING = BASE / 'N2-ready-retry44g/fit_binding.json'
FIT_SPEC = BASE / 'specs/N2.ready.v2.json'
GRAPH = BASE / 'graph-retry44g/graph_receipt.json'
FIT_REVIEW = R / 'reports/full-dino-rowwise2m-N2-manager-fit-review-v1.json'
MANIFEST = R / 'datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json'
AUDIT = R / 'reports/dino-paired-rowwise-role-independent-audit-v1.json'
SEARCH = R / 'test-source-search-v2/monet-dino-full-2m/search_receipt.json'
TEMPLATE = R / 'jobs/specs/jina-multilingual-rowwise2m-N2-test-inference-spec-v2.json'
SPEC = R / 'jobs/specs/monet-dino-full-rowwise2m-N2-test-inference-spec-v4.json'
JOB = R / 'jobs/specs/monet-dino-full-rowwise2m-N2-dev-replay-v4.job.json'
OUTPUT = R / 'reports/monet-dino-full-rowwise2m-N2-dev-replay-v4.json'
TEST_OUTPUT = R / 'test-inference-v15/monet-dino-full-rowwise2m-N2'
MID = '11dfa12c08d4177c5c75600c45af7eb9b2774c024cae91e35373d0449fc390ca'
MANIFEST_SHA = '70b240769d8206ac7627303bc37eea62165f0948fbb93d9b1acf2ce1e4b951aa'
AUDIT_SHA = '6917ae57fe853b3fc839e4fa8a41b2faaad6a48e4b3804651c9c6fe04c33cd5d'
SEARCH_SHA = '85e89fb447d4b4779574c3c6e79e5a95a5a9b6ccaca7131cf5b7650d03f71ecd'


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
    if cfg.get('upstream_artifacts', {}).get('graph_receipt', {}).get('path') != str(GRAPH) or cfg.get('upstream_artifacts', {}).get('graph_receipt', {}).get('sha256') != sha(GRAPH):
        raise ValueError('Full 2M graph path/hash differs from the admitted ready config')
    fuzzy_path = Path(cfg.get('upstream_artifacts', {}).get('fuzzy_receipt', {}).get('path', ''))
    if not fuzzy_path.is_file() or sha(fuzzy_path) != cfg.get('upstream_artifacts', {}).get('fuzzy_receipt', {}).get('sha256'):
        raise ValueError('Full 2M fuzzy receipt path/hash differs from the admitted ready config')
    if fit.get('status') != 'complete' or fit.get('binding') != binding:
        raise ValueError('fit receipt is incomplete or disagrees with immutable fit_binding')
    if fit.get('binding_sha256') != canonical_sha(binding):
        raise ValueError('fit receipt binding digest mismatch')
    if binding.get('dataset') != cfg.get('dataset') or binding.get('dataset') != 'monet-dino-full-rowwise-2m-11dfa12c08-N2':
        raise ValueError('fit/config dataset binding mismatch')
    if binding.get('dimension') != 2 or binding.get('train_rows') != 2_000_000 or binding.get('role_manifest_id') != MID:
        raise ValueError('fit is not the registered CLIP 2M N2 cell')
    if review.get('status') != 'passed' or review.get('failures'):
        raise ValueError('fit review is not passed')
    bound = review.get('fit_receipt', {})
    if bound.get('path') != str(FIT) or bound.get('sha256') != sha(FIT):
        raise ValueError('fit review does not bind this exact fit receipt')
    if manifest.get('manifest_id') != MID or manifest.get('dataset_id') != 'monet-dino-full' or sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError('CLIP manifest identity mismatch')
    if audit.get('status') != 'passed' or audit.get('failures') or audit.get('manifest_sha256') != sha(MANIFEST) or sha(AUDIT) != AUDIT_SHA:
        raise ValueError('CLIP role audit is not passed/bound')
    if not Path(fit.get('model_path', '')).is_file() or sha(Path(fit['model_path'])) != fit.get('model_sha256'):
        raise ValueError('saved fit model digest mismatch')
    if sha(SEARCH) != SEARCH_SHA or json.loads(SEARCH.read_text()).get('status') != 'complete':
        raise ValueError('sealed source search is not the accepted CLIP 2M search')
    for p in (SPEC, JOB, OUTPUT):
        if p.exists():
            raise FileExistsError(p)
    template = json.loads(TEMPLATE.read_text())
    spec = dict(template)
    spec.update({
        'dataset': 'monet-dino-full', 'fit_dataset': binding['dataset'], 'method': 'N2', 'method_id': 'N2',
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
        'id': 'monet-dino-full-rowwise2m-N2-dev-replay-v4',
        'argv': [str(REPO / '.venv/bin/python'), '-m', 'experiments.benchmark_20261019.gated_parametric_test_inference_v2', str(SPEC), '--dev-replay'],
        'threads': 4, 'memory_gib': 12, 'disk_gib': 0.1, 'seconds': 900,
        'gpu': True, 'is_fit': False, 'env': {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
        'expected_outputs': [str(OUTPUT)],
    }
    dump_new(JOB, job)
    print(json.dumps({'status': 'staged', 'spec_path': str(SPEC), 'spec_sha256': sha(SPEC),
                      'job_path': str(JOB), 'job_sha256': sha(JOB), 'output': str(OUTPUT)}, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
