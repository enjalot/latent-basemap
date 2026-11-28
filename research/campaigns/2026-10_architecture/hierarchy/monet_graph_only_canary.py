"""Check that retained precomputed graphs avoid rereading dense CLIP for fitting."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_fit_canary import VENDOR, umap, parameters

OUT = H/'monet-graph-only-canary-v1'
FIT = H/'monet-scale-fits200k-v1'
GRAPH = H/'monet-scale-graphs200k-v1'
S = Path('/data/latent-basemap/sandbox')


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def run():
    started = time.monotonic(); plan = read(H/'monet-graph-only-canary-intent-v1.json'); write(OUT/'contract.json', plan)
    dependency = H/'monet-scale-optimizer-canary-v1'
    while not (dependency/'terminal.json').exists(): check(); time.sleep(5)
    assert read(dependency/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    records = []
    for d in [2, 3]:
        key = f'{d}d-w00'; path = FIT/key; graph = GRAPH/key; folder = OUT/key; folder.mkdir()
        while not (path/'complete.json').exists():
            check()
            if (FIT/'terminal.json').exists(): assert read(FIT/'terminal.json')['status'] == 'complete'
            time.sleep(5)
        fr = read(path/'complete.json'); gr = read(graph/'complete.json')
        checked(graph/'complete.json', fr['graph_receipt_sha256']); assert gr['training_admitted']
        for root, record in [(path, fr), (graph, gr)]:
            for name, digest in record['files'].items(): checked(root/name, digest)
        ids = np.load(graph/'reference-fullpos.u32.npy')
        name = 'monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905'
        mm = np.load(S/name/'coords.f32.npy', mmap_mode='r'); native = mm[ids].astype(np.float64); del mm
        centered = native-native.mean(0); initial = (centered/abs(centered).max()*10).astype(np.float32)
        knn = np.load(graph/'neighbors-with-self.i32.npy')[:, :15].copy()
        dist = np.load(graph/'cosdist-with-self.f32.npy')[:, :15].copy()
        kwargs = parameters(d, fr['fit_seed'], initial.copy()); kwargs['negative_sample_rate'] = 60
        tick = time.monotonic(); model = umap.UMAP(**{**kwargs, 'n_epochs': [99, 200]}, precomputed_knn=(knn.copy(), dist.copy(), None))
        points = model.fit_transform(np.zeros((len(ids), 1), np.float32))
        np.testing.assert_array_equal(points, np.load(path/'flat200-local.f32.npy'))
        np.testing.assert_array_equal(model.embedding_list_[0], np.load(path/'parent100-local.f32.npy'))
        np.testing.assert_array_equal(points, model.embedding_list_[1])
        np.testing.assert_array_equal(model._knn_indices, knn); np.testing.assert_array_equal(model._knn_dists, dist)
        record = {'status': 'complete', 'utc': now(), 'dimension': d, 'rows': len(ids), 'seconds': time.monotonic()-tick,
                  'original_actual_CLIP512_fit_receipt_sha256': sha(path/'complete.json'), 'graph_receipt_sha256': sha(graph/'complete.json'),
                  'placeholder_shape': [len(ids), 1], 'actual_source_feature_dimension': 512,
                  'parent100_and_flat200_bitexact': True, 'supplied_knn_and_distances_unchanged': True,
                  'no_source_feature_file_read': True, 'scope': 'Onlypublicfitwithqualifiedprecomputedgraph/nativeinit;notgeneraltransformorfeaturedependentUMAPbehavior.'}
        write(folder/'complete.json', record); records.append(record)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'dimensions': records, 'qualification_passed': True, 'candidate_quality_computed': False,
          'scope': 'RetainedCLIPsourcegraphisactualinput;N-by1zeroplaceholderonlysatisfiespublicAPI. Bitexactboth200KdimensionsversusrealCLIPfit,parentandfinal. Permitsgraphonly1Mfitwithoutdensefeaturescopy;doesnotqualifyarbitrarysourcegraphortransform.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
