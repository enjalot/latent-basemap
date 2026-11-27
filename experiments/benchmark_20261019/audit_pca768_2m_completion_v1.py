#!/usr/bin/env python3
"""Metadata-only completion audit for the registered PCA768 2M cells.

The per-cell predicate is reused unchanged from
``audit_wiki_fineweb2m_completion_v3.audit_cell``.  This adapter only selects
the PCA768 records from the frozen registration/board and records authority
bindings; it does not read score arrays or alter campaign status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import audit_wiki_fineweb2m_completion_v3 as completion

DATASET = 'monet-dino-pca768'
TRAINING_ROWS = 2_000_000
METHODS = ('N2', 'U2-d', 'U2-n60')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> Any:
    return json.loads(path.read_text())


def run(reviews_path: Path, registration_path: Path, cost_path: Path,
        cost_review_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(output_path)
    board = load(reviews_path)
    registration = load(registration_path)
    costs = load(cost_path)
    cost_review = load(cost_review_path)
    if (cost_review.get('status') != 'passed' or
            cost_review.get('candidate', {}).get('sha256') != sha256(cost_path)):
        raise ValueError('cost-table manager review does not bind the supplied candidate')

    registered = {
        (cell['dataset'], int(cell['training_size']), cell['method'])
        for cell in registration['cells']
    }
    target_ids = [(DATASET, TRAINING_ROWS, method) for method in METHODS]
    if any(key not in registered for key in target_ids):
        raise ValueError('PCA768 2M target cell missing from frozen registration')

    board_index: dict[tuple[str, int, str], dict[str, Any]] = {}
    for cell in board['cells']:
        key = (cell.get('dataset'), int(cell.get('size', -1)), cell.get('method'))
        if key in board_index:
            raise ValueError(f'duplicate board cell: {key}')
        board_index[key] = cell

    cells = []
    for key in target_ids:
        if key not in board_index:
            raise ValueError(f'missing board cell: {key}')
        # Keep the frozen v3 per-cell predicate unchanged.
        audited = completion.audit_cell(
            board_index[key], costs.get('cell_rows', []), cost_review, DATASET)
        # The shared predicate's descriptive scope text names its original
        # Wiki/FineWeb adapter; correct only that wrapper-level metadata.
        audited['campaign_matrix_scope'] = (
            'The 88-cell registration is tracked separately; this audit covers '
            'only the three PCA768 2M cells listed above.')
        cells.append(audited)

    result = {
        'schema': 'monet-dino-pca768-2m-cell-completion-evidence-audit-v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'authority': {
            'reviews_snapshot': {
                'path': str(reviews_path.resolve()), 'sha256': sha256(reviews_path),
                'updated_utc': board.get('updated_utc'),
            },
            'evaluation_registration': {
                'path': str(registration_path.resolve()), 'sha256': sha256(registration_path),
            },
            'cost_candidate': {'path': str(cost_path.resolve()), 'sha256': sha256(cost_path)},
            'cost_manager_review': {
                'path': str(cost_review_path.resolve()), 'sha256': sha256(cost_review_path),
            },
            'cell_predicate': {
                'path': str(Path(completion.__file__).resolve()),
                'sha256': sha256(Path(completion.__file__).resolve()),
                'function': 'audit_cell',
            },
        },
        'scope': ('metadata-only; reuses the registered Wiki/FineWeb v3 audit_cell '
                  'predicate unchanged; no score arrays, coordinates, embeddings, '
                  'truth tensors or source vectors are read; reviews.json is not mutated'),
        'registered_matrix_cells': registration.get('cell_count'),
        'board_cells': len(board.get('cells', [])),
        'audited_cells': len(cells),
        'campaign_matrix_complete': False,
        'campaign_matrix_scope': 'This audit covers only the three PCA768 2M cells; all other registered cells are tracked separately.',
        'cells': cells,
        'all_target_cells_scientifically_complete': all(
            cell['scientific_cell_complete'] for cell in cells),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--reviews', type=Path, required=True)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--cost-table', type=Path, required=True)
    parser.add_argument('--cost-review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.reviews, args.registration, args.cost_table,
                  args.cost_review, args.output)
    print(json.dumps({
        'output': str(args.output),
        'all_target_cells_scientifically_complete': result['all_target_cells_scientifically_complete'],
        'missing_by_method': {cell['method']: cell['missing_requirements']
                              for cell in result['cells']},
    }, sort_keys=True))


if __name__ == '__main__':
    main()
