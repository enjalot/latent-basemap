"""Compare the three registered fixed blends with practical and endpoint controls."""
import csv
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from followup_stats import analyze


def bound(root, filename, receipt):
    assert sha(root/filename) == receipt['files'][filename]
    return np.load(root/filename)


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'static-blend-intent-v1.json')
    write(out/'intent.json', intent)
    terminal = read(H/'zoom-transitions-v1/terminal.json')
    assert terminal['status'] == 'complete'
    assert sha(H/'zoom-transitions-v1/summary.json') == terminal['summary_sha256']
    records, rows = [], []
    with threadpool_limits(limits=2):
        for name in intent['panels']:
            for d in intent['dimensions']:
                guard()
                start = time.monotonic()
                key = f'{name}-{d}d'
                folder = out/key
                folder.mkdir()
                transition, assembly, static = (H/stage/key for stage in
                                                ['zoom-transitions-v1', 'local-assembly-v1', 'static-evaluation-v2'])
                tr, ar, sr = [read(p/'complete.json') for p in [transition, assembly, static]]
                for filename, digest in tr['input_receipts'].items():
                    assert sha(Path(filename)) == digest
                assert tr['source_receipt_sha256'] == ar['source_receipt_sha256'] == sr['source_search_receipt_sha256']
                assert tr['source_receipt_sha256'] == sha(H/'source-search-v1'/name/'complete.json')
                controls = {'whole250': bound(static, 'whole250-recall.f64.npy', sr),
                            'local_stitch': bound(assembly, 'local_stitch-recall.f64.npy', ar),
                            'parent100': bound(static, 'parent100-recall.f64.npy', sr)}
                np.testing.assert_array_equal(controls['local_stitch'], bound(transition, 'fine_global_to_medium-alpha0-recall.f64.npy', tr))
                np.testing.assert_array_equal(controls['parent100'], bound(transition, 'fine_global_to_medium-alpha1-recall.f64.npy', tr))
                columns, delta, means, witnesses = [], [], {}, {}
                score_bindings = {}
                for alpha in intent['alphas']:
                    label = f'blend-alpha{alpha:g}'
                    filename = f'fine_global_to_medium-alpha{alpha:g}-recall.f64.npy'
                    values = bound(transition, filename, tr)
                    score_bindings[str(transition/filename)] = sha(transition/filename)
                    sample = next(s for s in tr['pairs']['fine_global_to_medium']['alphas'] if s['alpha'] == alpha)
                    np.testing.assert_array_equal(values.mean(0), sample['means'])
                    assert sample['full_distance_witnesses']['max_recall_difference'] <= 1e-13
                    witnesses[label] = {'distance': sample['full_distance_witnesses'], 'blend': sample['blend_witness']}
                    means[label] = values.mean(0).tolist()
                    for control in intent['controls']:
                        delta.append(values-controls[control])
                        columns.extend({'candidate': label, 'alpha': alpha, 'control': control, 'budget': b} for b in intent['budgets'])
                differences = np.concatenate(delta, axis=1)
                assert differences.shape == (2048, 36)
                inference = analyze(name, key, differences, columns, intent['inference']['seed'], folder)
                means.update({k: v.mean(0).tolist() for k, v in controls.items()})
                for c in inference['contrasts']:
                    bi = intent['budgets'].index(c['budget'])
                    lo, hi = c['conditional_family_adjusted95_interval']
                    rows.append([name, d, c['alpha'], c['candidate'], c['control'], c['budget'],
                                 100*means[c['candidate']][bi], 100*means[c['control']][bi], 100*c['delta'], 100*lo, 100*hi])
                # Fits and searches are shared, but the parent insertion is an extra deployment operation.
                parent_seconds = sr['cases']['parent100']['projection_seconds']
                local_seconds = ar['reused_local_projection_seconds']
                result = {'status': 'complete', 'utc': now(), 'name': name, 'dimension': d, 'budgets': intent['budgets'],
                          'means': means, 'inference': inference, 'score_bindings': score_bindings,
                          'input_receipts': {str(p/'complete.json'): sha(p/'complete.json') for p in [transition, assembly, static]},
                          'reused_actual_coordinate_and_distance_witnesses': witnesses,
                          'endpoint_score_replay_bitexact': True,
                          'costs': {'training_row_epochs': 250*65536, 'local_insertion_observed_seconds': local_seconds,
                                    'additional_parent_insertion_observed_seconds': parent_seconds,
                                    'one_final_coordinate_payload_bytes': 264192*d*4,
                                    'extra_training': 0, 'extra_source_searches': 0,
                                    'scope': 'Shared-host measured placement times; assembly/blend overhead and full serving assets remain separate.'},
                          'files': {p.name: sha(p) for p in folder.glob('*.npy')},
                          'seconds': time.monotonic()-start, 'scope': intent['inference']['scope']}
                write(folder/'complete.json', result)
                records.append({'name': name, 'dimension': d, 'receipt_sha256': sha(folder/'complete.json')})
                write(out/'progress.json', {'status': 'fixed_static_blend_comparisons', 'utc': now(), 'complete': len(records), 'total': 16})
    with (out/'contrasts.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow(['representation', 'dimension', 'alpha', 'candidate', 'control', 'budget',
                         'candidate_percent', 'control_percent', 'delta_pp', 'CI_low_pp', 'CI_high_pp'])
        writer.writerows(rows)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick, 'cases': records,
                              'files': {'contrasts.csv': sha(out/'contrasts.csv')}, 'scope': intent['inference']['scope']})


if __name__ == '__main__':
    run()
