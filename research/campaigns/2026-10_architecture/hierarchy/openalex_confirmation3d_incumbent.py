"""Cold incumbent affine/conditional replay followed by fixed fresh-query placement."""
import gc
import time
from threadpoolctl import threadpool_limits
from openalex_evaluation import *

OUT = H/'openalex-confirmation3d-incumbent-v3'
SEARCH = H/'openalex-confirmation3d-search-v3'
NATIVE = H/'openalex-confirmation3d-native-v3'


def place(direct, nearest, cosine):
    check(); math = math_module(3)
    native = np.load(C/'support4m-projection-v1/native-3d.f32.npy').astype(np.float64)
    initial = np.load(C/'support4m-projection-v1/initialization-3d.f64.npy')
    final = np.load(C/'support4m-refinement-v2/fits/3d/i00200/anchors.f64.npy')
    scale = read(C/'support4m-projection-v1/contract.json')['scale']['3']; movement = (final-initial)/scale
    proposed, stats = math.affine_displacement(direct, native, movement, nearest, cosine, .1)
    assert np.all(stats['linear_norm'] <= stats['cap_limit']+1e-12)
    affine, _ = totalcap(direct, proposed)
    np.testing.assert_allclose(scalar_cap(direct, proposed), affine, atol=2e-6, rtol=1e-7)
    del native, initial, final, movement; gc.collect()
    reference, shift, center, scale, _ = pc.frame(3, 1); fixed = pc.array_sha(reference)
    assert fixed == read(pc.STUDY/'qualification-first.json')['dimensions']['3']['fixed_reference_sha256']
    transformed = (affine.astype(np.float64)-center)*scale-shift
    partial = pc.new_partial(transformed, reference, csr(nearest, cosine, 4000000))
    for _ in range(0, 10, 5): check(); pc.optimize(partial, 5)
    assert pc.array_sha(reference) == fixed
    proposed = ((np.asarray(partial)+shift)/scale+center).astype(np.float32)
    selected, _ = totalcap(direct, proposed)
    np.testing.assert_allclose(scalar_cap(direct, proposed), selected, atol=2e-6, rtol=1e-7)
    assert np.linalg.norm(selected.astype(np.float64)-direct, axis=1).max() <= 5
    return affine, selected, {'rows': len(direct), 'updates': 10, 'fixed_reference_sha256': fixed,
                             'fixed_reference_unchanged': True, 'maximum_movement': float(np.linalg.norm(selected.astype(np.float64)-direct, axis=1).max())}


def run():
    from openalex_confirmation3d_common import gate
    if not gate(OUT, 'incumbent'): return
    start = time.monotonic(); plan = read(H/'openalex-confirmation3d-incumbent-intent-v3.json'); write(OUT/'contract.json', plan)
    while not (SEARCH/'terminal.json').exists(): check(); time.sleep(5)
    assert read(SEARCH/'terminal.json')['status'] == 'complete' and read(SEARCH/'summary.json')['all_searches_qualified']
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for directory in DEPENDENCIES:
        for name, digest in read(C/directory/'manifest.json').items(): checked(C/directory/name, digest)
    for name, digest in read(NATIVE/'summary.json')['files'].items(): checked(NATIVE/name, digest)
    for name, digest in read(SEARCH/'global/complete.json')['files'].items(): checked(SEARCH/'global'/name, digest)
    oldnn = np.load(C/'support4m-graph-v1/placement-search/nearest.u32.npy', mmap_mode='r')[:32]
    oldcos = np.load(C/'support4m-graph-v1/placement-search/cosine.f32.npy', mmap_mode='r')[:32]
    oldnative = np.load(NATIVE/'witness-native-3d.f32.npy')
    records = []
    for mode in ['cold32', 'old32_plus_fresh5000']:
        direct, nearest, cosine = oldnative, oldnn, oldcos
        if mode != 'cold32':
            direct = np.concatenate([oldnative, np.load(NATIVE/'native-3d.f32.npy')])
            nearest = np.concatenate([oldnn, np.load(SEARCH/'global/nearest.u32.npy')])
            cosine = np.concatenate([oldcos, np.load(SEARCH/'global/cosine.f32.npy')])
        affine, selected, record = place(direct, nearest, cosine)
        for case, points in [('affine4M', affine), ('selected', selected)]:
            np.testing.assert_array_equal(points[:32].view(np.uint32), np.load(controls(3)[case][0], mmap_mode='r')[:32].view(np.uint32))
            if mode != 'cold32': np.save(OUT/f'{case}-3d.f32.npy', points[32:])
        record.update(mode=mode, all32_old_reference_affine_and_selected_bitexact=True); records.append(record)
        write(OUT/'progress.json', {'status': 'qualifying_incumbent_confirmation_placement', 'utc': now(), 'completed': mode})
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'dimension': 3, 'queries': 5000, 'replays': records, 'search_summary_sha256': sha(SEARCH/'summary.json'),
          'native_summary_sha256': sha(NATIVE/'summary.json'), 'files': {p.name: sha(p) for p in OUT.glob('*.npy')},
          'confirmation_quality_opened': False, 'final_test_queries_used': False,
          'scope': 'Both cold32 and mixed5032 batch reproduce incumbent affine and conditional maps bitexact. Same10-update recipe places the frozen new5K queries. No map scores.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
