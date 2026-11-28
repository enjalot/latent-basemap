"""Reserve unused query families; no nearest-neighbor or map quality is computed."""
import gc
import os
from pathlib import Path
import time

import numpy as np
import pyarrow as pa

from bounded_gather import stream
from common import H, PRIOR, array_sha, guard, now, read, sha, write
import evaluation_panels as original
from training_panels import contains, gather

TRAIN = H / 'training-panels-v1'
OLD = H / 'evaluation-panels-v1'
WIDE = H / 'wide-roles-v2'
COUNT = 2048
GROUPS = {
    'monet': ['monet-clip512', 'monet-dino1536'],
    'openalex': ['openalex'],
    'fineweb': ['jina-fineweb', 'jina-fineweb-paired', 'qwen-fineweb-paired'],
    'pile': ['jina-pile'],
    'wikipedia': ['minilm-wikipedia'],
}


class CapturedPool(Exception):
    pass


def capture_pool(callback):
    """Execute the original draw, stopping before its first vector read/write."""
    previous = original.save_family

    def capture(out, names, specs, queries, references, query_family,
                reference_family, extra):
        raise CapturedPool((names, specs, queries, query_family, extra))

    original.save_family = capture
    try:
        callback()
    except CapturedPool as captured:
        result = captured.args[0]
    else:
        raise AssertionError('Original generator did not reach the capture boundary')
    finally:
        original.save_family = previous
    return result


def select_positions(family, hashes, forbidden_family, forbidden_hashes, count):
    """First jointly eligible unique families/vectors in original priority order."""
    allowed = ~contains(family, forbidden_family)
    family_rejections = int((~allowed).sum())
    digest_rejections = []
    for values in hashes:
        valid = ~contains(values, forbidden_hashes)
        digest_rejections.append(int((~valid).sum()))
        allowed &= valid
    selected, seen_family = [], set()
    seen_hashes = [set() for _ in hashes]
    duplicate_rejections = 0
    for i in np.flatnonzero(allowed):
        key = family[i].tobytes()
        keys = [values[i].tobytes() for values in hashes]
        if key in seen_family or any(k in seen for k, seen in zip(keys, seen_hashes)):
            duplicate_rejections += 1
            continue
        selected.append(int(i))
        seen_family.add(key)
        for key, seen in zip(keys, seen_hashes):
            seen.add(key)
    return np.asarray(selected[:count], dtype=np.int32), {
        'family_rejections': family_rejections,
        'existing_vector_rejections_per_model': digest_rejections,
        'jointly_eligible_before_within_pool_duplicates': int(allowed.sum()),
        'within_pool_duplicate_rejections': duplicate_rejections,
        'eligible_unique_after_all_exclusions': len(selected),
    }


def checked_array(folder, filename, registry):
    receipt_path = folder / 'complete.json'
    receipt = read(receipt_path)
    assert receipt['status'] == 'complete'
    path = folder / filename
    actual = sha(path)
    assert actual == receipt['files'][filename], str(path)
    registry[str(path)] = {'sha256': actual, 'bytes': path.stat().st_size,
                           'receipt_sha256': sha(receipt_path)}
    return np.load(path)


def exclusions(group, registry, fresh):
    families, hashes = [], []
    for name in GROUPS[group]:
        training = TRAIN / name
        family_file = 'source-rows.u32.npy' if name == 'openalex' else 'family.npy'
        families.append(checked_array(training, family_file, registry))
        hashes.append(checked_array(training, 'vector-digest.v16.npy', registry))
        for role in ['query', 'reference']:
            families.append(checked_array(OLD / name, role + '-family.npy', registry))
            hashes.append(checked_array(OLD / name, role + '-vector-digest.v16.npy', registry))
        if (WIDE / name / 'complete.json').exists():
            families.append(checked_array(WIDE / name, 'extra-family.npy', registry))
            hashes.append(checked_array(WIDE / name, 'extra-vector-digest.v16.npy', registry))
    for previous in fresh.get(group, []):
        families.append(previous['families'])
        hashes.extend(previous['hashes'])
    return np.unique(np.concatenate(families)), np.unique(np.concatenate(hashes))


def source_metadata(extra, specs):
    """Bind source headers/stat identities without hashing entire embedding corpora."""
    for spec in specs:
        for header in spec['shards']:
            st = Path(header['path']).stat()
            assert (st.st_size, st.st_ino, st.st_mtime_ns) == (
                header['bytes'], header['inode'], header['mtime_ns'])
    for entry in extra.get('family_metadata', []):
        st = Path(entry['path']).stat()
        assert (st.st_size, st.st_mtime_ns) == (entry['bytes'], entry['mtime_ns'])
    return {
        'source_shard_headers': specs,
        'original_generator_metadata': extra,
        'raw_corpus_binding': 'Source header/stat identities and existing receipt hashes; not full raw-corpus byte checksums.',
    }


def reserve(out, group, captured, registry, fresh):
    tick = time.monotonic()
    names, specs, rows, family, extra = captured
    assert len(family) == 8192 and len(np.unique(family)) == len(family)
    assert all(len(x) == len(family) and len(np.unique(x)) == len(x) for x in rows)
    metadata = source_metadata(extra, specs)
    banned_family, banned_hash = exclusions(group, registry, fresh)
    staged, hashes, replay_records = [], [], []
    for name, spec, row in zip(names, specs, rows):
        guard()
        folder = out / name
        folder.mkdir(exist_ok=False)
        temporary = folder / 'candidate-vectors.f32.npy'
        labels, digests, norms, streaming = stream(spec, row, temporary, batch=1024)
        candidate = np.load(temporary, mmap_mode='r')
        receipt = read(OLD / name / 'complete.json')
        old_positions = np.asarray(receipt['chosen_priority_indices'], dtype=np.int32)
        assert len(old_positions) == COUNT
        for filename, values in [
            ('query-rows.u32.npy', row[old_positions]),
            ('query-family.npy', family[old_positions]),
            ('query-vector-digest.v16.npy', digests[old_positions]),
            ('query-vectors.f32.npy', candidate[old_positions]),
        ]:
            expected = checked_array(OLD / name, filename, registry)
            np.testing.assert_array_equal(values, expected)
        del candidate, expected
        assert contains(family[old_positions], banned_family).all()
        replay_records.append({'name': name, 'old_queries_replayed_bit_exact': COUNT,
                               'rows_families_digests_and_vectors': True})
        hashes.append(digests)
        staged.append((name, spec, row, folder, labels, norms, streaming))
    selected, rejection = select_positions(family, hashes, banned_family, banned_hash, COUNT)
    if len(selected) != COUNT:
        write(out / (group + '-ineligible.json'), {
            'status': 'insufficient_fresh_families', 'utc': now(), 'group': group,
            'names': names, 'selected': len(selected), 'required': COUNT,
            'rejections': rejection, 'no_lowered_count_or_alternative_draw': True,
        })
        raise AssertionError(f'{group}: insufficient unused original query families')
    assert not contains(family[selected], banned_family).any()
    records = []
    witness = np.unique(np.r_[np.arange(8), np.arange(COUNT - 8, COUNT)]).astype(int)
    for (name, spec, row, folder, labels, norms, streaming), digest in zip(staged, hashes):
        candidate = np.load(folder / 'candidate-vectors.f32.npy', mmap_mode='r')
        vectors = np.array(candidate[selected], copy=True)
        del candidate
        replay, replay_labels, _ = gather(spec, row[selected[witness]])
        np.testing.assert_array_equal(vectors[witness], replay)
        np.testing.assert_array_equal(labels[selected[witness]], replay_labels)
        assert len(np.unique(digest[selected])) == COUNT
        assert not contains(digest[selected], banned_hash).any()
        outputs = {
            'query-vectors.f32.npy': vectors,
            'query-rows.u32.npy': row[selected],
            'query-family.npy': family[selected],
            'query-vector-digest.v16.npy': digest[selected],
            'query-shard.u16.npy': labels[selected],
            'candidate-priority-selected.i32.npy': selected,
        }
        if group == 'monet':
            source = np.load(PRIOR / 'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
            outputs['query-source.u8.npy'] = source[row[selected]]
            del source
        for filename, values in outputs.items():
            np.save(folder / filename, values)
        # Only this stage's temporary, reproducible candidate vectors are removed.
        (folder / 'candidate-vectors.f32.npy').unlink()
        write(folder / 'source-metadata.json', metadata)
        record = {
            'status': 'complete', 'utc': now(), 'name': name, 'queries': COUNT,
            'corpus_family': group, 'candidate_queries': len(family),
            'candidate_family_array_sha256': array_sha(family),
            'candidate_row_array_sha256': array_sha(row), 'rejections': rejection,
            'paired_joint_selection': len(names) > 1,
            'compatible_corpus_exclusions': GROUPS[group],
            'excludes_earlier_new_query_groups': bool(fresh.get(group)),
            'old_role_replays': replay_records,
            'new_raw_source_witness_positions': witness.tolist(),
            'candidate_raw_norm_quantiles': norms, 'streaming': streaming,
            'source_metadata_sha256': sha(folder / 'source-metadata.json'),
            'input_role_files': dict(registry),
            'files': {p.name: sha(p) for p in folder.glob('*.npy')},
            'seconds': time.monotonic() - tick,
            'source_neighbors_or_map_outcomes_computed': False,
            'future_use': 'Freeze recipes, controls, reference intersection, metrics, budgets, cohorts, margins and inference families before opening. Exclude these families from every later fit/preprocessing reservoir.',
        }
        write(folder / 'complete.json', record)
        records.append(record)
        print({'reserved': name, 'queries': COUNT,
               'eligible_unused_families': rejection['eligible_unique_after_all_exclusions']}, flush=True)
    fresh.setdefault(group, []).append({'families': family[selected].copy(),
                                        'hashes': [x[selected].copy() for x in hashes]})
    return records


def fixture(folder):
    from bounded_gather import fixture as stream_fixture
    family = np.arange(12, dtype=np.uint64)
    a = np.array([x.to_bytes(16, 'little') for x in range(12)], dtype='V16')
    b = np.array([(x + 20).to_bytes(16, 'little') for x in range(12)], dtype='V16')
    a[5] = a[4]
    b[7] = b[6]
    chosen, stats = select_positions(family, [a, b], np.array([0, 1], 'u8'),
                                     np.sort(np.r_[a[2:3], b[3:4]]), 4)
    np.testing.assert_array_equal(chosen, [4, 6, 8, 9])
    assert stats['eligible_unique_after_all_exclusions'] == 6
    prior = original.save_family

    def call():
        original.save_family(None, ['fixture'], [{}], [family], [], family, [], {})
        raise AssertionError('Capture must stop before original generator writes')

    captured = capture_pool(call)
    assert original.save_family is prior and captured[0] == ['fixture']
    def fail():
        raise ValueError('fixture propagation')
    try:
        capture_pool(fail)
    except ValueError:
        pass
    else:
        raise AssertionError('Original error should propagate')
    assert original.save_family is prior
    return {'status': 'passed', 'paired_union_priority_and_duplicate_fixture': True,
            'capture_boundary_and_exception_restoration': True,
            'bounded_cast_normalization': stream_fixture(Path(folder) / 'stream')}


def run():
    out = Path(os.environ['TRANSFER_OUT'])
    tick = time.monotonic()
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    intent = read(H / 'validation-query-roles-intent-v1.json')
    assert intent['queries_per_representation'] == COUNT
    write(out / 'intent.json', intent)
    registry, fresh, records = {}, {}, []
    callbacks = [
        ('monet', lambda: original.monet(out)),
        ('openalex', lambda: original.openalex(out)),
        ('fineweb', lambda: original.text_one(out, 'jina-fineweb',
            '/data/chunks/fineweb-edu-sample-10BT-chunked-500/train', 202610181503)),
        ('pile', lambda: original.text_one(out, 'jina-pile',
            '/data/chunks/pile-uncopyrighted-chunked-500/train', 202610181504)),
        ('wikipedia', lambda: original.text_one(out, 'minilm-wikipedia',
            '/data/chunks/wikipedia-en-chunked-120/train', 202610181505)),
        ('fineweb', lambda: original.paired_text(out)),
    ]
    for group, callback in callbacks:
        guard()
        write(out / 'progress.json', {'status': 'reserving_queries', 'utc': now(),
                                      'group': group, 'complete': len(records), 'total': 8})
        captured = capture_pool(callback)
        records.extend(reserve(out, group, captured, registry, fresh))
        del captured
        gc.collect()
        assert sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) < 2**30
    assert len(records) == 8
    write(out / 'summary.json', {
        'status': 'complete', 'utc': now(), 'seconds': time.monotonic() - tick,
        'panels': [{'name': r['name'], 'receipt_sha256': sha(out / r['name'] / 'complete.json')} for r in records],
        'reserved_queries_per_representation': COUNT,
        'total_replayed_development_queries': COUNT * 8,
        'paired_representations_not_independent_datasets': True,
        'source_neighbors_or_map_quality_opened': False,
        'scope': 'Fresh unused query families reserved only; this is not quality validation. Existing protected sealed roles remain closed.',
        'future_opening_gate': intent['future_opening_gate'],
        'source_generator_sha256': sha(Path(original.__file__)),
    })


if __name__ == '__main__':
    run()
