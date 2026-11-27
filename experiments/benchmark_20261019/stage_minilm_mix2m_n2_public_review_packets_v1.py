"""Bind the six MiniLM Mix 2M N2 public score/witness outputs for review."""
from __future__ import annotations

import json
from pathlib import Path

from .stage_2m_public_review_packets_v1 import stage

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REV = R / 'reports/score-reviews'


def main() -> None:
    result = stage(
        'minilm-mix',
        'N2',
        'minilm-mix-rowwise2m-N2-public-score-job-inventory-v1.json',
        'minilm-mix-rowwise2m-N2-public-witness-inventory-v1.json',
        None,
        REV / 'minilm-mix-rowwise2m-N2-public-review-packets-v1',
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
