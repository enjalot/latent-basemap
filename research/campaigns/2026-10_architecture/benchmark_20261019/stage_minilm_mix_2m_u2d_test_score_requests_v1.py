"""Stage MiniLM-mix 2M U2-d sealed score requests from accepted receipts.

This version adds the exact MiniMix v5 manifest, fit review, inference, and
truth locations to the already qualified 2M UMAP request builder. It stages
reference arrays and requests only; it does not execute score jobs.
"""
from __future__ import annotations

from pathlib import Path
from . import stage_2m_umap_test_score_requests_v4 as base

base.DATASETS['minilm-mix'] = {
    'manifest': 'datasets/minilm-mix/roles-v5/manifest.json',
    'audit': 'reports/minilm-mix-role-independent-audit-v5d.json',
    'truth': 'truth-test-v5/minilm-mix-2m-core/minilm-mix/density_truth_receipt.json',
    'inference_root': 'test-inference-v8',
    'audit_sha256': '652bb0c75191391235eb35e1a1f13a5b256a8a19ec43d5d00eec04422c2e8a90',
    'audit_name': 'minilm-mix-role-independent-audit-v5d.json',
    'fit_reviews': {
        'U2-d': 'reports/minilm-mix-rowwise2m-U2-d-manager-fit-review-v1.json',
    },
}

if __name__ == '__main__':
    import argparse
    import json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=Path, required=True)
    args = p.parse_args()
    staged = base.build('minilm-mix', 'U2-d')
    base.write_new(args.index, {
        'schema': 'minilm-mix-rowwise2m-U2-d-sealed-score-request-index-v1',
        'status': 'draft-awaiting-root-review',
        'staged': staged,
    })
    print(json.dumps(base.bind(args.index), indent=2, sort_keys=True))
