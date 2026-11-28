"""Run only the admitted, currently missing v6 larger sealed witnesses.

Score dependencies are revalidated immediately before every witness launch.
One controller owns all launch decisions and waits for each child scheduler to
finish before checking the next candidate.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from experiments.benchmark_20261019.guard_scalar_witness_dependencies_v1 import guard
from experiments.benchmark_20261019.metrics_queue_controller_v3 import discover_live_jobs, execute

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
PARENT_INVENTORY = ROOT / 'reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v7.json'
INVENTORY = ROOT / 'reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v8-missing-targets.json'
OUT = ROOT / 'reports/score-reviews/larger-sealed-missing-witnesses-v6-execution-retry1'
TARGETS = {
    ('jina-fineweb-en', 'U2-d'),
    ('jina-fineweb-en', 'U2-n60'),
    ('minilm-wikipedia-en', 'U2-d'),
    ('minilm-wikipedia-en', 'U2-n60'),
    ('monet-dino-pca768', 'U2-d'),
}
# These are the metrics-owned jobs live at staging. The root's manager jobs and
# baseline jobs are intentionally not in this set; discover_live_jobs still
# includes them in the controller's global reservation check.
INITIAL_METRICS_IDS = {
    'minilm-wikipedia-en-rowwise2m-U2-n60-fitted_train_prefix4096-train_union_proj_3x_2m-score-v4',
    'monet-dino-pca768-rowwise2m-U2-d-dev_queries-train_union_proj_3x_2m-score-v2',
    'openalex-rowwise4m-N2-fitted_train_prefix4096-ref_train_4m-score-v1',
    'openalex-rowwise4m-N2-fitted_train_prefix4096-train_union_proj_3x_4m-score-v1',
    'monet-dino-pca768-rowwise2m-U2-d-fitted_train_prefix4096-ref_heldout_1000000-score-v2',
    'monet-dino-pca768-rowwise2m-U2-d-fitted_train_prefix4096-ref_train_2m-score-v2',
    'monet-dino-pca768-rowwise2m-U2-d-fitted_train_prefix4096-train_union_proj_3x_2m-score-v2',
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    if INVENTORY.exists():
        raise FileExistsError(INVENTORY)
    parent = json.loads(PARENT_INVENTORY.read_text())
    if parent.get('schema') != 'benchmark-larger-sealed-scalar-witness-job-inventory-v7':
        raise ValueError('unexpected parent inventory schema')
    parent_hash = sha(PARENT_INVENTORY)
    refreshed_jobs = []
    for item in parent['jobs']:
        if (item['dataset_id'], item['method']) not in TARGETS:
            continue
        score = item['score_spec']
        score_path = Path(score['path'])
        spec = json.loads(score_path.read_text())
        if sha(score_path) != score['sha256'] or spec.get('id') != score['id']:
            raise ValueError(f"score spec mismatch while refreshing: {score['id']}")
        receipt_path = ROOT / 'jobs' / score['id'] / 'receipt.json'
        if not receipt_path.is_file():
            raise FileNotFoundError(f"score receipt missing: {score['id']}")
        receipt = json.loads(receipt_path.read_text())
        summary = Path(item['score_summary']['path'])
        if (receipt.get('id') != score['id'] or receipt.get('status') != 'complete'
                or receipt.get('returncode') != 0
                or receipt.get('spec_sha256') != canonical_sha(spec)
                or str(summary) not in spec.get('expected_outputs', [])
                or str(summary) not in receipt.get('expected_outputs', [])
                or not summary.is_file()):
            raise ValueError(f"score receipt/summary not complete: {score['id']}")
        item = dict(item)
        item['score_summary'] = {'complete_at_staging': True, 'present_at_staging': True,
                                 'path': str(summary), 'sha256': sha(summary)}
        item['score_receipt_at_refresh'] = {'path': str(receipt_path), 'sha256': sha(receipt_path),
                                            'status': 'complete', 'returncode': 0,
                                            'spec_sha256': receipt['spec_sha256']}
        refreshed_jobs.append(item)
    if len(refreshed_jobs) != 15:
        raise ValueError(f'expected 15 target jobs for refreshed inventory, got {len(refreshed_jobs)}')
    inventory = {'schema': 'benchmark-larger-sealed-scalar-witness-job-inventory-v8-missing-targets',
                 'status': 'refreshed_completion_bindings_ready_for_witness_execution',
                 'derived_from': {'path': str(PARENT_INVENTORY), 'sha256': parent_hash},
                 'refresh_policy': 'metadata-only refresh of successful score receipt and summary digests; all score/witness specs unchanged',
                 'runner': {'path': str(Path(__file__).resolve()), 'sha256': sha(Path(__file__))},
                 'score_publications': parent['score_publications'],
                 'witness_implementation': parent['witness_implementation'],
                 'jobs': refreshed_jobs}
    with INVENTORY.open('x') as stream:
        json.dump(inventory, stream, indent=2, sort_keys=True); stream.write('\n')
    inventory = json.loads(INVENTORY.read_text())
    if inventory.get('schema') != 'benchmark-larger-sealed-scalar-witness-job-inventory-v8-missing-targets':
        raise ValueError('unexpected witness inventory schema')
    implementation = inventory['witness_implementation']
    if sha(Path(implementation['path'])) != implementation['sha256']:
        raise ValueError('witness implementation changed')
    targeted = [x for x in inventory['jobs']
                if (x['dataset_id'], x['method']) in TARGETS]
    if len(targeted) != 15:
        raise ValueError(f'expected 15 target panels, found {len(targeted)}')
    items = []
    already_complete = []
    for item in targeted:
        witness_path = Path(item['witness_output'])
        witness_receipt = ROOT / 'jobs' / item['witness_spec']['id'] / 'receipt.json'
        if witness_path.exists() and witness_receipt.is_file():
            receipt = json.loads(witness_receipt.read_text())
            spec_path = Path(item['witness_spec']['path'])
            spec = json.loads(spec_path.read_text())
            if (sha(spec_path) != item['witness_spec']['sha256']
                    or receipt.get('id') != item['witness_spec']['id']
                    or receipt.get('status') != 'complete' or receipt.get('returncode') != 0
                    or receipt.get('spec_sha256') != canonical_sha(spec)):
                raise ValueError(f"partial or invalid existing witness: {item['witness_spec']['id']}")
            already_complete.append(item['witness_spec']['id'])
        elif witness_path.exists() or witness_receipt.exists():
            raise ValueError(f"partial witness state requires manager reconciliation: {item['witness_spec']['id']}")
        else:
            items.append(item)
    if len(items) != 12:
        raise ValueError(f'expected exactly 12 missing witnesses, found {len(items)}')
    OUT.mkdir(parents=True)
    guards = OUT / 'guards'
    decisions = OUT / 'decisions'
    logs = OUT / 'launcher-logs'
    for directory in (guards, decisions, logs):
        directory.mkdir()
    known_ids = set(INITIAL_METRICS_IDS)
    completions = []
    for item in items:
        score = item['score_spec']
        witness = item['witness_spec']
        score_path = Path(score['path'])
        score_spec = json.loads(score_path.read_text())
        if sha(score_path) != score['sha256'] or score_spec.get('id') != score['id']:
            raise ValueError(f"score spec binding mismatch: {score['id']}")
        if sha(Path(item['score_publication']['path'])) != item['score_publication']['sha256']:
            raise ValueError(f"score publication binding mismatch: {score['id']}")
        if sha(Path(item['score_gate']['path'])) != item['score_gate']['sha256']:
            raise ValueError(f"score gate binding mismatch: {score['id']}")
        score_receipt_path = ROOT / 'jobs' / score['id'] / 'receipt.json'
        if not score_receipt_path.is_file():
            raise FileNotFoundError(f"score is not complete: {score['id']}")
        score_receipt = json.loads(score_receipt_path.read_text())
        summary = Path(item['score_summary']['path'])
        if (score_receipt.get('id') != score['id'] or score_receipt.get('status') != 'complete'
                or score_receipt.get('returncode') != 0
                or score_receipt.get('spec_sha256') != canonical_sha(score_spec)
                or str(summary) not in score_spec.get('expected_outputs', [])
                or str(summary) not in score_receipt.get('expected_outputs', [])
                or not summary.is_file() or sha(summary) != item['score_summary']['sha256']):
            raise ValueError(f"score completion evidence mismatch: {score['id']}")
        witness_path = Path(witness['path'])
        witness_spec = json.loads(witness_path.read_text())
        if sha(witness_path) != witness['sha256'] or witness_spec.get('id') != witness['id']:
            raise ValueError(f"witness spec binding mismatch: {witness['id']}")
        if Path(item['witness_output']).exists() or (ROOT / 'jobs' / witness['id'] / 'receipt.json').exists():
            raise FileExistsError(f"witness already has output/receipt: {witness['id']}")
        one = {'schema': 'scalar-witness-dependency-inventory-v1',
               'witness_implementation': implementation,
               'jobs': [{'score_spec': score,
                         'score_summary': {'path': str(summary), 'sha256': sha(summary)},
                         'witness_spec': witness,
                         'witness_output': item['witness_output']}]}
        guard_inventory = guards / f"{witness['id']}.inventory.json"
        guard_report = guards / f"{witness['id']}.guard.json"
        with guard_inventory.open('x') as stream:
            json.dump(one, stream, indent=2, sort_keys=True); stream.write('\n')
        guard(guard_inventory, score['id'], ROOT, guard_report)

        while True:
            live = discover_live_jobs()
            active = [j for j in live if j['id'] in known_ids]
            t = sum(j['threads'] for j in active)
            m = sum(j['memory_gib'] for j in active)
            if t + int(witness_spec['threads']) <= 8 and m + float(witness_spec['memory_gib']) <= 16:
                break
            time.sleep(0.25)
        active = [j for j in live if j['id'] in known_ids]
        candidate_id = witness['id']
        registry = {
            'schema': 'metrics-queue-registry-v3',
            'campaign_root': str(ROOT),
            'candidate_id': candidate_id,
            'metrics_owned_job_ids': sorted(known_ids | {candidate_id}),
            'metrics_active_job_ids': sorted(j['id'] for j in active),
            'expected_live_scheduler_ids': [j['id'] for j in live],
            'metrics_caps': {'threads': 8, 'memory_gib': 16},
            'global_caps': {'threads': 24, 'memory_gib': 88},
            'required_guard_reports': [str(guard_report)],
        }
        registry_path = OUT / f"{candidate_id}.registry.json"
        with registry_path.open('x') as stream:
            json.dump(registry, stream, indent=2, sort_keys=True); stream.write('\n')
        decision_path = decisions / f'{candidate_id}.json'
        log_path = logs / f'{candidate_id}.log'
        def launch(argv: list[str], path: Path = log_path) -> int:
            with path.open('xb') as stream:
                subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            return 0
        decision = execute(witness_path, registry_path, decision_path, launch=launch)
        known_ids.add(candidate_id)
        for _ in range(200):
            if candidate_id in {j['id'] for j in discover_live_jobs()}:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(f'child scheduler did not become visible: {candidate_id}')
        receipt_path = ROOT / 'jobs' / candidate_id / 'receipt.json'
        while not receipt_path.is_file():
            time.sleep(0.25)
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('status') != 'complete' or receipt.get('returncode') != 0:
            raise RuntimeError(f'witness job failed: {candidate_id}: {receipt}')
        if not Path(item['witness_output']).is_file():
            raise FileNotFoundError(f'witness output missing: {item["witness_output"]}')
        completions.append({'dataset_id': item['dataset_id'], 'method': item['method'],
                            'reference_panel': item['reference_panel'],
                            'score_spec_id': score['id'], 'witness_spec_id': candidate_id,
                            'witness_receipt': {'path': str(receipt_path), 'sha256': sha(receipt_path)},
                            'witness_output': {'path': item['witness_output'], 'sha256': sha(Path(item['witness_output']))},
                            'guard': {'path': str(guard_report), 'sha256': sha(guard_report)},
                            'decision': {'path': str(decision_path), 'sha256': sha(decision_path)}})
        print(json.dumps(completions[-1], sort_keys=True), flush=True)
    completion_path = OUT / 'completion-inventory.json'
    with completion_path.open('x') as stream:
        json.dump({'schema': 'larger-sealed-missing-witnesses-v6-execution-v1',
                   'status': 'complete', 'source_inventory': {'path': str(INVENTORY), 'sha256': sha(INVENTORY)},
                   'already_complete_at_start': already_complete,
                   'entries': completions}, stream, indent=2, sort_keys=True); stream.write('\n')
    print(json.dumps({'status': 'complete', 'completion_inventory': str(completion_path),
                      'sha256': sha(completion_path)}, sort_keys=True))


if __name__ == '__main__':
    main()
