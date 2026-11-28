"""Stage Full-DINO U2-d sealed three-panel score request from accepted artifacts.

This calls the already-qualified 2M UMAP request builder with the Full-DINO
manifest and accepted bindings. It only stages saved coordinates/IDs and score
metadata; it does not open source vectors or calculate test scores.
"""
from __future__ import annotations

from pathlib import Path

from . import stage_2m_umap_test_score_requests_v4 as builder

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
DATASET = 'monet-dino-full'
METHOD = 'U2-d'
INDEX = ROOT / 'reports/score-reviews/monet-dino-full-rowwise2m-U2-d-test-score-staging-v1.json'


def main() -> None:
    builder.DATASETS[DATASET] = {
        'manifest': 'datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json',
        'audit': 'reports/dino-paired-rowwise-role-independent-audit-v1.json',
        'truth': 'truth-test-v5/monet-dino-full-2m-core/monet-dino-full/density_truth_receipt.json',
        'inference_root': 'test-inference-v8',
        'audit_sha256': '6917ae57fe853b3fc839e4fa8a41b2faaad6a48e4b3804651c9c6fe04c33cd5d',
        'audit_name': 'dino-paired-rowwise-role-independent-audit-v1.json',
        'fit_reviews': {
            'U2-d': 'reports/full-dino-rowwise2m-U2-d-manager-fit-review-v1.json',
        },
    }
    staged = builder.build(DATASET, METHOD)
    builder.write_new(INDEX, {
        'schema': '2m-umap-sealed-score-request-index-v4',
        'status': 'draft-awaiting-root-review',
        'staged': staged,
    })


if __name__ == '__main__':
    main()
