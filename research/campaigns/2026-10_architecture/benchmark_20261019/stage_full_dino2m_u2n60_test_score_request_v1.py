"""Stage the Full-DINO U2-n60 sealed score request from actual receipts.

This uses the qualified 2M UMAP request builder with an explicit inference
receipt/job pair because the root-published Full n60 receipt lives under the
v13 method-specific path.
"""
from pathlib import Path

from . import stage_2m_umap_test_score_requests_v5 as builder

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
DATASET = 'monet-dino-full'
METHOD = 'U2-n60'
INDEX = ROOT / 'reports/score-reviews/monet-dino-full-rowwise2m-U2-n60-test-score-request-index-v1.json'


def main() -> None:
    builder.DATASETS[DATASET] = {
        'manifest': 'datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json',
        'audit': 'reports/dino-paired-rowwise-role-independent-audit-v1.json',
        'truth': 'truth-test-v5/monet-dino-full-2m-core/monet-dino-full/density_truth_receipt.json',
        'inference_root': 'test-inference-v13',
        'inference_bindings': {
            METHOD: {
                'receipt': 'test-inference-v13/monet-dino-full-rowwise2m-U2-n60-v1/receipt.json',
                'scheduler_receipt': 'jobs/monet-dino-full-rowwise2m-U2-n60-test-inference-v1/receipt.json',
            },
        },
        'audit_sha256': '6917ae57fe853b3fc839e4fa8a41b2faaad6a48e4b3804651c9c6fe04c33cd5d',
        'audit_name': 'dino-paired-rowwise-role-independent-audit-v1.json',
        'fit_reviews': {
            METHOD: 'reports/full-dino-rowwise2m-U2-n60-manager-fit-review-v1.json',
        },
    }
    staged = builder.build(DATASET, METHOD)
    builder.write_new(INDEX, {
        'schema': '2m-umap-sealed-score-request-index-v5',
        'status': 'draft-awaiting-root-review',
        'staged': staged,
    })


if __name__ == '__main__':
    main()
