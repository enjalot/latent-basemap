"""Training-only family and geometric coverage selection from fixed reservoirs."""
import mmap
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now, array_sha
from gpu import Lease
from representative_math import unit64, first_per_family, greedy, coverage, distance_witness, fixtures


def statistics(values, mask):
    distance = np.sqrt(np.maximum(0, values[mask]))
    return {'rows': len(distance), 'mean': float(distance.mean()),
            'quantiles_0_1_10_50_90_99_100': np.quantile(distance, [0, .01, .1, .5, .9, .99, 1]).tolist()}


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'representative-support-intent-v1.json')
    write(out/'intent.json', intent)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    deadline = min(float(os.environ['TRANSFER_DEADLINE']), read(H/'contract.json')['fit_cutoff_timestamp'])
    records = []
    with Lease('hierarchy-transfer-representative-support-selection') as lease:
        torch.cuda.set_per_process_memory_fraction(.8)
        qualified = fixtures('cuda', lease.check)
        write(out/'GPU-fixtures.json', qualified)
        for name in intent['panels']:
            guard()
            folder = out/name
            folder.mkdir()
            source = H/'training-panels-v1'/name
            sr = read(source/'complete.json')
            path = source/'vectors.f32.npy'
            assert sha(path) == sr['files'][path.name]
            raw = np.load(path, mmap_mode='r')
            x = unit64(raw)
            raw._mmap.madvise(mmap.MADV_DONTNEED)
            family_path = source/'family.npy'
            if not family_path.exists():
                family_path = source/'source-rows.u32.npy'
            assert sha(family_path) == sr['files'][family_path.name]
            family = np.load(family_path)
            uniform = np.arange(65536, dtype=np.int32)
            family_start = time.monotonic()
            first = first_per_family(family, 65536)
            family_selection_seconds = time.monotonic()-family_start
            selection_start = time.monotonic()
            order, far_distance, greedy_check = greedy(x, 65536, 'cuda', lease.check, folder, deadline)
            farthest = np.sort(order)
            choices = {'uniform': uniform, 'first_per_family': first, 'farthest_first': farthest}
            distances = {'farthest_first': far_distance}
            checks = {'farthest_first': distance_witness(x, farthest, far_distance)}
            distances['uniform'] = coverage(x, uniform, 'cuda', lease.check)
            checks['uniform'] = distance_witness(x, uniform, distances['uniform'])
            same = np.array_equal(first, uniform)
            if same:
                distances['first_per_family'] = distances['uniform']
                checks['first_per_family'] = {'identity_to_uniform': True}
            else:
                distances['first_per_family'] = coverage(x, first, 'cuda', lease.check)
                checks['first_per_family'] = distance_witness(x, first, distances['first_per_family'])
            common = np.ones(len(x), bool)
            common[np.unique(np.concatenate(list(choices.values())))] = False
            assert common.sum() > 0
            np.save(folder/'common-unselected.bool.npy', common)
            np.save(folder/'farthest-selection-order.i32.npy', order)
            descriptions = {}
            for label, indices in choices.items():
                np.save(folder/f'{label}-indices.i32.npy', indices)
                np.save(folder/f'{label}-minimum-squared-distance.f64.npy', distances[label])
                descriptions[label] = {'all_reservoir': statistics(distances[label], np.ones(len(x), bool)),
                                       'common_unselected': statistics(distances[label], common),
                                       'unique_selected_families': len(np.unique(family[indices])),
                                       'selected_source_vector_sha256': array_sha(raw[indices])}
            record = {'status': 'complete', 'utc': now(), 'name': name, 'reservoir_rows': len(x), 'support_rows': 65536,
                      'selection_and_coverage_seconds': time.monotonic()-selection_start,
                      'family_selection_seconds': family_selection_seconds,
                      'first_per_family_identity_to_control': same, 'greedy_qualification': greedy_check,
                      'coverage_witnesses': checks, 'coverage': descriptions,
                      'training_receipt_sha256': sha(source/'complete.json'), 'family_sha256': sha(family_path),
                      'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'map_quality_scored': False,
                      'scope': 'Coverageoverfixedtrainingreservoir, notheldoutmapqualityorfullcorpusuniformfamilyrepresentation.'}
            write(folder/'complete.json', record)
            records.append(record)
            del x, raw, distances
            torch.cuda.empty_cache()
            write(out/'progress.json', {'status': 'representative_selections', 'utc': now(), 'completed': len(records), 'total': 8})
    for left, right in [('monet-clip512', 'monet-dino1536'), ('jina-fineweb-paired', 'qwen-fineweb-paired')]:
        np.testing.assert_array_equal(np.load(out/left/'first_per_family-indices.i32.npy'), np.load(out/right/'first_per_family-indices.i32.npy'))
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'panels': records, 'GPU_fixtures': qualified, 'paired_family_selection_positions_identical': True, 'map_quality_scored': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
