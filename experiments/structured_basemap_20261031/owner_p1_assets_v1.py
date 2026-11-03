"""P1 R1 CPU PCA/features using authenticated, byte-identical R4 inputs.

Fit the registered training-only PCA once. Existing source, learned-code and
native-root arrays are reused by immutable identity, never selected by quality.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import time
import traceback
from .durable_common import bind, checked, read, write, immutable


def prepare(spec, out, np, torch):
    from . import p1_assets, p1_features_v2 as features
    from .owner_r4_assets_v1 import save_array
    scientific = read(checked(spec['scientific']))
    reuse = read(checked(spec['reuse_registration']))
    cached = read(checked(reuse['source_cache']))['result']
    original = read(checked(read(checked(reuse['source_cache']))['scientific_registration']))
    if original['p1_source_identity'] != scientific['p1_source_identity']:
        raise ValueError('R1/R4 source identities differ')
    if original['root'] != scientific['root']:
        raise ValueError('R1 native root identity differs')
    if scientific['p1_feature_policy'] != features.POLICY:
        raise ValueError('Registered feature arithmetic differs')
    roles = read(checked(scientific['p1_source_identity']['roles']))
    training = roles['records']['train_A_1000000']
    if cached['roles']['train_A_1000000']['parent'] != training:
        raise ValueError('Training role order differs')
    producer = read(checked(reuse['graph']))
    if cached['canonical']['train_A_1000000']['canonical_bytes_sha256'] != producer['canonical_input_sha256']:
        raise ValueError('Canonical source byte identity differs')
    canonical = np.load(checked(cached['canonical']['train_A_1000000']), mmap_mode='r', allow_pickle=False)
    role_ids = np.load(checked(training['ids']), mmap_mode='r', allow_pickle=False)
    role_rows = np.load(checked(training['selector']), mmap_mode='r', allow_pickle=False)
    cache_ids = np.load(checked(cached['roles']['train_A_1000000']['ids']), mmap_mode='r', allow_pickle=False)
    if not np.array_equal(role_ids, cache_ids):
        raise ValueError('Source cache reordered training IDs')

    class CachedRole:
        source = SimpleNamespace(ds='openalex', roles=roles,
                                 role_path=scientific['p1_source_identity']['roles']['path'])
        name = 'train_A_1000000'
        shape = canonical.shape
        ids = role_ids
        rows = role_rows
        def __len__(self): return len(canonical)
        def __getitem__(self, key): return canonical[key]

    begun = time.monotonic()
    try:
        pca_record = features.fit_pca(CachedRole(), training, spec['scientific'], out/'retained/pca')
        pca = {key: np.load(checked(value), allow_pickle=False) for key, value in pca_record['arrays'].items()}
        pca_seconds = time.monotonic()-begun
        coordinates = {}
        parity = {}
        for name in ('train_A_1000000', 'reference_clean', 'dev', 'fitted_A'):
            source = canonical if name == 'train_A_1000000' else np.load(
                checked(cached['canonical'][name]), mmap_mode='r', allow_pickle=False)
            directory = out/'retained'/name
            directory.mkdir()
            path = directory/'pca32.npy'
            array = np.lib.format.open_memmap(path, mode='w+', shape=(len(source), 32), dtype=np.float32)
            for start in range(0, len(source), features.BATCH):
                array[start:start+features.BATCH] = features.pca_block(
                    source[start:start+features.BATCH], pca['mean'], pca['components'])
            array.flush()
            test = np.array(source[:32], dtype=np.float32, copy=True)
            expected = np.array(array[:32], copy=True)
            singleton = np.concatenate([features.pca_block(test[i:i+1], pca['mean'], pca['components']) for i in range(32)])
            reverse = features.pca_block(test[::-1], pca['mean'], pca['components'])[::-1]
            index = np.array([0, 31, 0, 12, 5, 5, 23, 1], dtype=np.int64)
            mixed = features.pca_block(test[index], pca['mean'], pca['components'])
            parity[name] = dict(singleton=np.array_equal(singleton, expected),
                reverse=np.array_equal(reverse, expected), duplicate=np.array_equal(mixed, expected[index]))
            if not all(parity[name].values()):
                raise ValueError('Fixed-shape PCA parity differs: '+name)
            coordinates[name] = dict(**cached['coordinates'][name], pca32=dict(
                **bind(path), shape=list(array.shape), dtype='float32', logical_bytes=array.nbytes))
            array._mmap.close()
            if source is not canonical: source._mmap.close()
            print('P1 PCA projection complete:', name, flush=True)
        record = {}
        old = read(checked(cached['features']))
        for name in ('root2', 'pca32', 'learned32'):
            if name == 'learned32':
                record[name] = old['features'][name]
                if record[name]['array'] != cached['coordinates']['train_A_1000000']['learned32-u81920']:
                    raise ValueError('Learned feature export differs')
            else:
                binding = coordinates['train_A_1000000'][name]
                values = np.load(checked(binding), mmap_mode='r', allow_pickle=False)
                normalization = p1_assets.vector_normalization(values)
                record[name] = dict(array=binding,
                    mean_fp64=normalization['mean_fp64'].tolist(), vector_rms_fp64=normalization['vector_rms_fp64'],
                    mean_fp32=normalization['mean_fp32'].tolist(), vector_rms_fp32=float(normalization['vector_rms_fp32']))
                values._mmap.close()
        feature_record = dict(schema='p1-training-features-v1', status='complete',
            scientific_registration=spec['scientific'], purpose='p1_full', policy=features.POLICY,
            training_role=training, source_roles=scientific['p1_source_identity']['roles'],
            canonical_source_sha256=producer['canonical_input_sha256'], features=record,
            producer_bindings=dict(reuse=spec['reuse_registration'], pca=bind(out/'retained/pca/complete.json')),
            scope='Exact immutable reuse plus fresh training-only PCA. No candidate-dependent choice; R1 scientific roster and uncertainty remain separate.')
        immutable(out/'retained/features.json', feature_record)
        return dict(features=bind(out/'retained/features.json'), pca=bind(out/'retained/pca/complete.json'),
            pca_fit_seconds=pca_seconds, coordinates=coordinates, parity=parity,
            roles=cached['roles'], canonical=cached['canonical'], reuse_registration=spec['reuse_registration'],
            elapsed_seconds=time.monotonic()-begun)
    finally:
        for array in (canonical, role_ids, role_rows, cache_ids): array._mmap.close()


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path); out=Path(spec['output'])
    (out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
    begun=time.monotonic()
    try:
        np,torch,guard=environment(spec)
        result=prepare(spec,out,np,torch)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-begun))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),
            elapsed_seconds=time.monotonic()-begun,scientific_rejection=False));raise


if __name__=='__main__':main(sys.argv[1])
