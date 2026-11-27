"""Resolve the retained array bindings behind accepted public score panels."""
import json
from pathlib import Path
import numpy as np
from .bootstrap import sha


def old_arrays(panel, summary_path, names=('recall', 'budget_labels', 'rank_tie_count', 'truth_weights')):
    assert panel['panel_kind'] == 'public'
    bindings = {v['kind'].removeprefix('score_array:'): v
                for v in panel['coordinate_arithmetic_and_array_bindings']
                if v['kind'].startswith('score_array:')}
    if not bindings:
        def visit(x):
            if isinstance(x, dict):
                records = x.get('score_array_files', {})
                if records and Path(records['recall']['path']).parent == summary_path.parent:
                    bindings.update(records)
                for value in x.values():
                    visit(value)
            elif isinstance(x, list):
                for value in x:
                    visit(value)
        for record in panel['coordinate_arithmetic_and_array_bindings']:
            if record['kind'] == 'arithmetic_review':
                assert sha(record['path']) == record['sha256']
                visit(json.loads(Path(record['path']).read_text()))
    assert bindings
    result = {}
    for name in names:
        rec = bindings[name]
        assert sha(rec['path']) == rec['sha256']
        result[name] = np.load(rec['path'], allow_pickle=False)
    return result
