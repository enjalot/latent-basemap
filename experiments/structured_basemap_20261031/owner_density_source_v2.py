"""Fixed clean 4M source, retaining exact nested 1M identities.

No models or quality outcomes are loaded. All rows come from the existing
guarded reference_clean role; canonical bytes are reconstructible scratch.
"""
from pathlib import Path
import hashlib
import mmap
import sys
import time
import traceback
from .durable_common import bind, checked, read, write


def prepare(spec, out, np):
    from .sources import Source
    from .p1_pipeline_v1 import clamp_known_import_effects
    from .owner_r4_assets_v1 import save_array
    science = read(checked(spec['scientific']))
    prescription = science['roles']['reference_prefixes']['4000000']['prescription']
    existing = science['roles']['reference_prefixes']['1000000']
    source = Source('openalex'); guard, _ = clamp_known_import_effects()
    if bind(source.role_path) != prescription['roles']:
        raise ValueError('Frozen reference role manifest changed')
    components = np.load(checked(prescription['components']), mmap_mode='r', allow_pickle=False)
    role = source.role('reference_clean', 4000000)
    ids = np.asarray(role.ids, np.int64); families = np.asarray(components[role.rows], np.int64)
    if len(ids) != 4000000 or len(np.unique(ids)) != 4000000:
        raise ValueError('Exact unique-ID clean4M role required')
    original_ids = np.load(checked(existing['actual_role_files']['ids']), allow_pickle=False)
    original_families = np.load(checked(existing['actual_role_files']['families']), allow_pickle=False)
    if not np.array_equal(ids[:1000000], original_ids) or not np.array_equal(families[:1000000], original_families):
        raise ValueError('Nested clean1M identity changed')
    raw_ids = hashlib.sha256(ids.tobytes()).hexdigest()
    from experiments.benchmark_20261019.truth import array_sha256
    typed_ids = array_sha256(ids)
    # Historical producer hashes dtype + JSON shape + bytes. The frozen
    # prescription mislabels its digest as raw; preserve the actual producer.
    if typed_ids != science['roles']['reference_prefixes']['4000000']['expected_ordered_ids_raw_sha256']:
        raise ValueError('Frozen ordered4M ID digest changed')
    cached = read(checked(spec['source_cache']))['result']
    old = np.load(checked(cached['canonical']['reference_clean']), mmap_mode='r', allow_pickle=False)
    path = out/'scratch/reference4M-canonical.npy'
    target = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(4000000,768))
    digest = hashlib.sha256(); prefix = hashlib.sha256(); begun = time.monotonic()
    try:
        for first in range(0,4000000,4096):
            last = min(first+4096,4000000); values = np.ascontiguousarray(role[first:last], dtype=np.float32)
            if not np.isfinite(values).all(): raise ValueError('Nonfinite canonical source')
            target[first:last] = values; digest.update(memoryview(values).cast('B'))
            overlap = min(last,1000000)-first
            if overlap > 0:
                if not np.array_equal(values[:overlap].view(np.uint32), np.asarray(old[first:first+overlap]).view(np.uint32)):
                    raise ValueError('Nested canonical1M bytes changed')
                prefix.update(memoryview(values[:overlap]).cast('B'))
            if first % (4096*32) == 0:
                target.flush(); target._mmap.madvise(mmap.MADV_DONTNEED)
                write(out/'progress.json', dict(rows=last, required=4000000, elapsed_seconds=time.monotonic()-begun))
        target.flush()
        if prefix.hexdigest() != existing['actual_family_and_canonical_byte_digest']['canonical_source']:
            raise ValueError('Nested canonical source digest changed')
    finally:
        target._mmap.close(); old._mmap.close(); source.close(); components._mmap.close()
    files = dict(ids=save_array(out/'retained/reference4M-ids.npy',ids),
                 families=save_array(out/'retained/reference4M-families.npy',families),
                 selectors=save_array(out/'retained/reference4M-selectors.npy',np.asarray(role.rows,np.uint32)),
                 canonical_parent=dict(**bind(path),canonical_bytes_sha256=digest.hexdigest(),shape=[4000000,768],dtype='float32'),rows=4000000)
    query = science['roles']['query']['actual_prefix_artifacts']
    return dict(scientific=spec['scientific'],reference=files,
                query=dict(ids=query['ids'],families=query['families'],canonical_parent=cached['canonical']['dev'],rows=2048),
                source_cache=spec['source_cache'],reference_role=prescription,
                raw_ordered_ids_sha256=raw_ids,typed_ordered_ids_sha256=typed_ids,digest_label_correction='Frozenexpected_ordered_ids_raw_sha256 is inherited typed-array SHA256, verified against original producer source; no row or ordering change.',raw_families_sha256=hashlib.sha256(families.tobytes()).hexdigest(),
                nested1M_exact=True,nested1M_canonical_sha256=prefix.hexdigest(),
                construction_seconds=time.monotonic()-begun,
                scope='Source-only; exact fixed clean4M with frozen clean1M prefix and dev2048. No model, neighbor outcome, confirmation or protected role.')


def main(path):
    from .owner_p4_worker_v1 import environment
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);started=time.monotonic()
    try:
        np,torch,guard=environment(spec);result=prepare(spec,out,np)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-started));raise


if __name__=='__main__':main(sys.argv[1])
