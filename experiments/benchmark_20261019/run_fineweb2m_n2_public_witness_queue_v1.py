"""Guard and launch the six admitted FineWeb 2M N2 public scalar witnesses.

One controller owns sequential decisions. Before each launch it validates the
exact completed score spec/receipt/summary and the bound witness spec, writes a
dependency guard receipt, then launches only through metrics_queue_controller_v3.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from experiments.benchmark_20261019.guard_scalar_witness_dependencies_v1 import guard
from experiments.benchmark_20261019.metrics_queue_controller_v3 import discover_live_jobs, execute

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
SCORES = ROOT / 'reports/score-reviews/fineweb-rowwise2m-N2-public-score-job-inventory-v1.json'
WITNESSES = ROOT / 'reports/score-reviews/fineweb-rowwise2m-N2-public-witness-inventory-v1.json'
OUT = ROOT / 'reports/score-reviews/fineweb2m-N2-public-witness-execution-v1'
INITIAL_METRIC_IDS = {
    'minilm-wikipedia-en-rowwise2m-U2-n60-fitted_train_prefix4096-train_union_proj_3x_2m-score-v4',
    'monet-dino-pca768-rowwise2m-U2-d-dev_queries-train_union_proj_3x_2m-score-v2',
    'openalex-rowwise4m-N2-fitted_train_prefix4096-ref_train_4m-score-v1',
    'openalex-rowwise4m-N2-fitted_train_prefix4096-train_union_proj_3x_4m-score-v1',
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    scores = json.loads(SCORES.read_text())
    witnesses = json.loads(WITNESSES.read_text())
    if len(scores.get('entries', [])) != 6 or len(witnesses.get('entries', [])) != 6:
        raise ValueError('expected six admitted score and witness entries')
    if sha(Path(witnesses['implementation']['path'])) != witnesses['implementation']['sha256']:
        raise ValueError('witness implementation digest changed')
    by_witness = {x['score_job_id']: x for x in witnesses['entries']}
    if len(by_witness) != 6:
        raise ValueError('witness score IDs are not unique')
    OUT.mkdir(parents=True)
    launch_logs = OUT / 'launcher-logs'
    launch_logs.mkdir()
    known_metric_ids = set(INITIAL_METRIC_IDS)
    reports = []
    for entry in scores['entries']:
        score_id = entry['id']
        witness_entry = by_witness.get(score_id)
        if witness_entry is None:
            raise ValueError(f'missing witness for score {score_id}')
        score_spec_path = Path(entry['spec_path'])
        score_spec = json.loads(score_spec_path.read_text())
        if sha(score_spec_path) != entry['spec_sha256'] or score_spec.get('id') != score_id:
            raise ValueError(f'exact score spec mismatch for {score_id}')
        summary_path = Path(entry['output'])
        score_receipt_path = ROOT / 'jobs' / score_id / 'receipt.json'
        if not score_receipt_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(f'score or expected summary is incomplete: {score_id}')
        score_receipt = json.loads(score_receipt_path.read_text())
        if (score_receipt.get('id') != score_id or score_receipt.get('status') != 'complete'
                or score_receipt.get('returncode') != 0
                or score_receipt.get('spec_sha256') != canonical_sha(score_spec)
                or str(summary_path) not in score_spec.get('expected_outputs', [])
                or str(summary_path) not in score_receipt.get('expected_outputs', [])):
            raise ValueError(f'score completion receipt mismatch for {score_id}')
        witness_spec_path = Path(witness_entry['spec_path'])
        witness_spec = json.loads(witness_spec_path.read_text())
        if sha(witness_spec_path) != witness_entry['spec_sha256'] or witness_spec.get('id') != witness_entry['id']:
            raise ValueError(f'exact witness spec mismatch for {score_id}')
        if (str(Path(witness_entry['output'])) not in witness_spec.get('expected_outputs', [])
                or not witness_spec.get('argv') or witness_spec['argv'][witness_spec['argv'].index('--summary') + 1] != str(summary_path)):
            raise ValueError(f'witness does not consume the exact completed score summary for {score_id}')

        guard_inventory_path = OUT / f'{score_id}.dependency-inventory.json'
        guard_report_path = OUT / f'{score_id}.dependency-guard.json'
        guard_inventory = {'schema': 'scalar-witness-dependency-inventory-v1',
                           'witness_implementation': witnesses['implementation'],
                           'jobs': [{'score_spec': {'id': score_id, 'path': str(score_spec_path),
                                                    'sha256': sha(score_spec_path)},
                                     'score_summary': {'path': str(summary_path), 'sha256': sha(summary_path)},
                                     'witness_spec': {'id': witness_entry['id'], 'path': str(witness_spec_path),
                                                      'sha256': sha(witness_spec_path)},
                                     'witness_output': witness_entry['output']}]
                           }
        with guard_inventory_path.open('x') as f:
            json.dump(guard_inventory, f, indent=2, sort_keys=True)
            f.write('\n')
        guard(guard_inventory_path, score_id, ROOT, guard_report_path)

        while True:
            live = discover_live_jobs()
            live_ids = [j['id'] for j in live]
            active_metric = [j['id'] for j in live if j['id'] in known_metric_ids]
            active_threads = sum(j['threads'] for j in live if j['id'] in known_metric_ids)
            active_memory = sum(j['memory_gib'] for j in live if j['id'] in known_metric_ids)
            if active_threads + int(witness_spec['threads']) <= 8 and active_memory + float(witness_spec['memory_gib']) <= 16:
                break
            time.sleep(0.25)
        witness_id = witness_entry['id']
        registry_path = OUT / f'{score_id}.registry.json'
        decision_path = OUT / f'{score_id}.prelaunch-decision.json'
        registry = {'schema': 'metrics-queue-registry-v3', 'campaign_root': str(ROOT),
                    'candidate_id': witness_id, 'metrics_owned_job_ids': active_metric + [witness_id],
                    'metrics_active_job_ids': active_metric, 'expected_live_scheduler_ids': live_ids,
                    'metrics_caps': {'threads': 8, 'memory_gib': 16},
                    'global_caps': {'threads': 24, 'memory_gib': 88},
                    'required_guard_reports': [str(guard_report_path)]}
        with registry_path.open('x') as f:
            json.dump(registry, f, indent=2, sort_keys=True)
            f.write('\n')
        log_path = launch_logs / f'{witness_id}.launcher.log'
        def launch(argv: list[str], path: Path = log_path) -> int:
            with path.open('xb') as stream:
                subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            return 0
        decision = execute(witness_spec_path, registry_path, decision_path, launch=launch)
        known_metric_ids.add(witness_id)
        reports.append({'score_id': score_id, 'witness_id': witness_id,
                        'guard_report': str(guard_report_path), 'prelaunch_decision': str(decision_path),
                        'scheduler_launch': decision})
        print(json.dumps(reports[-1], sort_keys=True), flush=True)
        # The scheduler must be visible (or already complete) before a new snapshot.
        for _ in range(200):
            if witness_id in {j['id'] for j in discover_live_jobs()} or (ROOT / 'jobs' / witness_id / 'receipt.json').is_file():
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(f'launched witness scheduler never became visible: {witness_id}')

    complete = OUT / 'completion-inventory.json'
    with complete.open('x') as f:
        json.dump({'schema': 'fineweb2m-N2-public-witness-queue-v1',
                   'status': 'all_witnesses_launched', 'score_inventory': {'path': str(SCORES), 'sha256': sha(SCORES)},
                   'witness_inventory': {'path': str(WITNESSES), 'sha256': sha(WITNESSES)},
                   'entries': reports}, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps({'status': 'all_witnesses_launched', 'completion_inventory': str(complete),
                      'sha256': sha(complete)}, sort_keys=True))


if __name__ == '__main__':
    main()
