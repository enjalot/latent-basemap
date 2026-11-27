"""Freeze the campaign and audit historical benchmark recipes without refitting."""
from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

REPO = Path('/home/enjalot/code/latent-basemap')
OLD = Path('/data2/latent-basemap-research/benchmark-20261019')
ROOT = Path('/data2/latent-basemap-research/ranking-zoom-20261021')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(tmp, path)


def main():
    ROOT.mkdir(exist_ok=True)
    for folder in ('jobs', 'specs', 'reports', 'correction', 'code'):
        (ROOT / folder).mkdir(exist_ok=True)
    old_contract = json.loads((OLD / 'campaign.json').read_text())
    resources = dict(old_contract['resources'])
    resources.update(gpu_stage_hours_cap=20, new_disk_bytes_cap=20 * 1024**3)
    contract = dict(schema='ranking-zoom-campaign-v1', created_utc='2026-10-21T19:13:00+00:00',
                    deadline_utc='2026-10-22T19:13:00+00:00',
                    new_fit_cutoff_utc='2026-10-22T17:13:00+00:00', resources=resources,
                    authorization='Owner requested execution of stages 1–4 for 24 hours, then made common-recipe OpenAlex correction priority 1.',
                    scope=['audit and repair common-recipe baseline', 'saved development diagnosis',
                           '512K numerical qualification', '2M flat ranking with matched controls',
                           'conditional two-level zoom with static/capacity controls'],
                    scientific_policy={'selection_role': 'dev_queries', 'test_access': False,
                                       '512k_claim_scope': 'qualification_only',
                                       'minimum_comparative_training_rows': 2000000,
                                       'legacy_openalex_native': 'historical separate method; excluded from common-recipe baseline',
                                       'baseline_correction': 'same champion implementation, seed 42, edge-dose horizon and preprocessing as seven other conditions; no warm start'},
                    budget_note='New bounded phase; 20 GPU job-hours and 20 GiB output cap, local only. Failed attempts count. Existing benchmark remains immutable.',
                    state='recipe_audit')
    if not (ROOT / 'campaign.json').exists():
        write(ROOT / 'campaign.json', contract)
    source = OLD / 'reports/resource-cost-table-v9/2m-2d-final-v1/candidate-v9.csv'
    cells = list(csv.DictReader(source.open()))
    audit = []
    shared = []
    for cell in cells:
        if cell['method'] not in ('N2', 'N3') or not cell['fit_receipt_path']:
            continue
        receipt_path = Path(cell['fit_receipt_path'])
        receipt = json.loads(receipt_path.read_text())
        binding = receipt.get('binding', {})
        config = binding.get('constructor')
        if config:
            canonical = {k: v for k, v in config.items() if k not in
                         ('n_components', 'n_epochs', 'total_steps_estimate', 'rankneg_window',
                          'gpu_resident_vram_budget_gb')}
            shared.append(canonical)
        audit.append(dict(dataset=cell['dataset'], rows=int(cell['training_rows']), method=cell['method'],
                          recipe_id=binding.get('recipe', {}).get('recipe_id', 'openalex-native-oct2026-v1'),
                          realized_updates=receipt.get('realized_positive_lr_updates', receipt.get('successful_updates')),
                          constructor=config, native_recipe=receipt.get('recipe') if not config else None,
                          receipt_path=str(receipt_path), receipt_sha256=sha(receipt_path),
                          common_recipe=config is not None))
    assert shared and all(x == shared[0] for x in shared), 'non-OpenAlex shared recipe mismatch requires investigation'
    result = dict(schema='benchmark-common-recipe-audit-v1', created_utc=datetime.now(timezone.utc).isoformat(),
                  source_csv={'path': str(source), 'sha256': sha(source)}, cells=audit,
                  non_openalex_shared_constructor=shared[0], non_openalex_consistency_passed=True,
                  finding='OpenAlex used a distinct native recipe; shared-recipe comparisons require replacement fits.',
                  differences=['horizon: 15000 versus edge-dose law (~323k at 2M)',
                               'constant 0.0003 LR versus cosine schedule starting at 0.001',
                               'directed k15 positive sampler versus uniform symmetric fuzzy-edge sampler',
                               'uniform negative endpoints versus rank-window negatives with correction',
                               'model/sampler seed and inference precision path'],
                  correction_policy=contract['scientific_policy'])
    write(ROOT / 'reports/common-recipe-audit-v1.json', result)
    # Produce a bounded scheduler with its own ownership file; retain every other
    # admission, lock, accounting and termination check of the benchmark runner.
    original = REPO / 'experiments/benchmark_20261019/scheduler.py'
    text = original.read_text()
    text = text.replace("ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')", f"ROOT = Path('{ROOT}')")
    text = text.replace('gpu-benchmark-luna.json', 'gpu-ranking-zoom.json').replace("'benchmark-luna'", "'ranking-zoom'")
    text = text.replace("'experiments/hierarchy', 'experiments/hierarchy_transfer'", "'experiments/hierarchy', 'experiments/hierarchy_transfer', 'experiments/ranking_zoom_20261021'")
    text = text.replace('Owner-authorized October19 benchmark; root manager with Luna workers.',
                        'Owner-authorized October21 24-hour recipe correction, ranking and zoom study.')
    target = REPO / 'experiments/ranking_zoom_20261021/scheduler.py'
    if target.exists():
        assert target.read_text() == text, 'scheduler already changed'
    else:
        target.write_text(text)
    write(ROOT / 'reports/scheduler-adaptation-v1.json', dict(source=str(original), source_sha256=sha(original),
          target=str(target), target_sha256=sha(target), changes=['campaign root', 'coordination owner', 'source snapshot includes study module', 'owner description'],
          admission_and_lease_logic_unchanged=True))
    print(json.dumps({'root': str(ROOT), 'audited_neural_fits': len(audit), 'shared_recipe_consistent': True}))


if __name__ == '__main__':
    main()
