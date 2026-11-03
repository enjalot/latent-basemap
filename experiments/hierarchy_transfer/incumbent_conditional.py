"""Retained affine plus conditional t-SNE placement on current corpus roles."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, C, guard, read, write, sha, now
from incumbent_helpers import conditional_math, checked, bind_files, validate_dependencies


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    intent = read(H/'openalex-incumbent-intent-v2.json')
    implementation = read(H/'openalex-incumbent-implementation-v2.json')
    write(out/'intent.json', intent)
    for path, digest in implementation['retained_input_sha256'].items():
        checked(path, digest)
    evaluation = validate_dependencies()
    native_dir = H/'incumbent-native-v2'
    source = H/'incumbent-source-v2'
    bind_files(native_dir)
    bind_files(source/'global', 'complete.json')
    assert read(source/'summary.json')['all_searches_qualified']
    oldnn = np.load(C/'support4m-graph-v1/placement-search/nearest.u32.npy', mmap_mode='r')[:32]
    oldcos = np.load(C/'support4m-graph-v1/placement-search/cosine.f32.npy', mmap_mode='r')[:32]
    nn = np.load(source/'global/nearest.u32.npy')
    cosine = np.load(source/'global/cosine.f32.npy')
    records = []
    for dimension in [2, 3]:
        helper = conditional_math(dimension, evaluation)
        oldnative = np.load(native_dir/f'old32-native-{dimension}d.f32.npy')
        native = np.load(native_dir/f'native-{dimension}d.f32.npy')
        for mode in ['cold32', 'mixed32plus_current_roles']:
            guard()
            write(out/'progress.json', {'status': 'retained_conditional_placement', 'utc': now(),
                  'dimension': dimension, 'mode': mode})
            if mode == 'cold32':
                direct, nearest, cos = oldnative, oldnn, oldcos
            else:
                direct = np.concatenate([oldnative, native])
                nearest = np.concatenate([oldnn, nn])
                cos = np.concatenate([oldcos, cosine])
            affine, selected, record = helper.place(direct, nearest, cos)
            for case, coordinates in [('affine4M', affine), ('selected', selected)]:
                prior = np.load(evaluation.controls(dimension)[case][0], mmap_mode='r')[:32]
                np.testing.assert_array_equal(coordinates[:32].view(np.uint32), prior.view(np.uint32))
                if mode != 'cold32':
                    np.save(out/f'{case}-{dimension}d.f32.npy', coordinates[32:])
            record.update(dimension=dimension, mode=mode, old32_affine_and_selected_bitexact=True)
            records.append(record)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'rows': len(nn), 'replays': records, 'source_summary_sha256': sha(source/'summary.json'),
          'native_summary_sha256': sha(native_dir/'summary.json'),
          'implementation_intent_sha256': sha(H/'openalex-incumbent-implementation-v2.json'),
          'files': {p.name: sha(p) for p in out.glob('*.npy')},
          'scope': 'Fixed4Msupport;100conditionalupdates2D,10in3D; bothreferenceandqueryinputs useidenticalrule. '
                   'Cold32andmixedold32pluscurrentroleswitnessesmustreplaybitexact. No mapquality here.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
