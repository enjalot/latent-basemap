"""Owner-authorized reclamation, with checked compact states and explicit tombstones."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import time
from datetime import datetime, timezone
import numpy as np
from compact_tsne_state import capture, restore, same, save

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
OUT = C / 'reclamation-20261018-v1'
BASE = C / 'large-tsne-2m-v1/fits/p100-2d-s0/state.pkl'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(p, x):
    with p.open('x') as f:
        json.dump(x, f, indent=2, allow_nan=False)
        f.write('\n')


def digest_array(a):
    assert a.flags.c_contiguous
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()


def in_use(paths):
    targets = {str(p.resolve()) for p in paths}
    found = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            for fd in (proc / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                    if target in targets:
                        found.append({'pid': int(proc.name), 'fd': fd.name, 'path': target})
                except OSError:
                    pass
            maps = (proc / 'maps').read_text()
            for p in targets:
                if p in maps:
                    found.append({'pid': int(proc.name), 'mapped': p})
        except (OSError, PermissionError):
            continue
    return found


def prepare():
    started = time.monotonic()
    OUT.mkdir(exist_ok=False)
    candidates = []
    protected = read(C / 'campaign-completion-audit-v1.json')['evidence_sha256']
    assert read(C / 'campaign-closeout-report-v2.json')['objective_complete']
    def candidate(p, expected, category, regeneration, replacement=None):
        assert p.is_file() and not p.is_symlink() and str(p) not in protected
        before = p.stat()
        assert before.st_nlink == 1
        actual = sha(p)
        assert actual == expected, (str(p), actual, expected)
        row = {'path': str(p), 'sha256': actual, 'bytes': before.st_size,
               'allocated_bytes': before.st_blocks * 512, 'inode': before.st_ino,
               'mtime_ns': before.st_mtime_ns, 'category': category,
               'regeneration': regeneration, 'replacement': replacement}
        candidates.append(row)
        print(json.dumps({'verified': str(p.relative_to(C)), 'allocated_gib': row['allocated_bytes'] / 2**30}), flush=True)

    # Keep the 4M vector cache for the next campaign. The two smaller caches
    # can be gathered from the canonical FP16 store and their retained row IDs.
    for sub in ['large-tsne-2m-v1/graph', 'tsne-graph']:
        p = C / sub / 'anchor-vectors.f32.npy'
        receipt = read(C / sub / 'complete.json')
        candidate(p, receipt['files'][p.name], 'derived_vector_cache',
                  'Gather the retained anchor row IDs from candidate-pool/embeddings.f16.npy and FP32-normalize with the frozen graph builder. Keep the 4M vector cache available for hierarchy experiments.')
    for sub, name in [('support4m-affinity-v1', 'conditional.f64.npy'),
                      ('affinity-scale-build-v1', 'p30-conditional.f64.npy')]:
        receipt = read(C / sub / 'complete.json')
        candidate(C / sub / name, receipt['files'][name], 'completed_affinity_build_scratch',
                  'Recompute conditional probabilities from retained neighbor IDs/distances with the frozen builder; final graph data and diagnostics remain retained.')
    # Alternative global affinities did not pass their practical comparison.
    # Keep their fits, coordinates, scores, checksums and construction source.
    receipt = read(C / 'affinity-scale-build-v1/complete.json')
    for family in ['p30', 'mean30_100']:
        for name in ['data.f64.npy', 'indices.i32.npy', 'indptr.i32.npy']:
            rel = f'{family}/{name}'
            candidate(C / 'affinity-scale-build-v1' / rel, receipt['files'][rel],
                      'rebuildable_nonselected_global_affinity',
                      'Rebuild with affinity-scale-build-code-v1 from the retained 2M k300 graph and common p100 affinities. Previous values and failed selection decisions are preserved in receipts.')
    base_sha = sha(BASE)
    assert base_sha == read(BASE.parent / 'complete.json')['checkpoint_sha256']
    with BASE.open('rb') as f:
        base_state = pickle.load(f)
    affinities = base_state['embedding'].affinities
    p_hashes = {name: digest_array(getattr(affinities.P, name)) for name in ['data', 'indices', 'indptr']}
    states = [
        ('large-tsne-2m-v1/fits/p100-3d-s0/state.pkl', 1894,
         read(C / 'large-tsne-3d-completion-v1/fit/complete.json')['parent_state_sha256']),
        ('large-tsne-3d-completion-v1/fit/state.pkl', 2250,
         read(C / 'large-tsne-3d-completion-v1/fit/complete.json')['checkpoint_sha256']),
        ('native-init-tsne-2m-v1/fit/state.pkl', 2250,
         read(C / 'native-init-tsne-2m-v1/fit/terminal.json')['checkpoint_sha256']),
    ]
    for index, (rel, actual_updates, expected) in enumerate(states):
        p = C / rel
        assert str(p) not in protected
        with p.open('rb') as f:
            original = pickle.load(f)
        embedding = original['embedding']
        fingerprints = {name: digest_array(getattr(embedding.affinities.P, name)) for name in p_hashes}
        assert fingerprints == p_hashes, rel
        binding = {'original_path': str(p), 'original_sha256': expected,
                   'common_affinity_state': str(BASE), 'common_affinity_state_sha256': base_sha,
                   'affinity_array_sha256': p_hashes,
                   'runtime': str(C / 'tsne-env/bin/python'), 'openTSNE': '1.0.4',
                   'count_policy': 'Preserve original metadata; corrected successful update count comes from the terminal-count audit.'}
        compact = capture(embedding, actual_updates, binding)
        replacement = OUT / f'compact-state-{index}.pkl'
        payload = {'original_metadata': {k: v for k, v in original.items() if k != 'embedding'},
                   'compact': compact}
        save(replacement, payload)
        with replacement.open('rb') as f:
            loaded = pickle.load(f)
        rebuilt = restore(loaded['compact'], affinities, binding)
        same(compact, capture(rebuilt, actual_updates, binding))
        assert loaded['original_metadata'] == payload['original_metadata']
        candidate(p, expected, 'redundant_embedded_affinity_checkpoint',
                  'Load compact replacement and restore with the affinities from the retained common p100 2D state. Coordinate, gain, momentum, parameters and original metadata replay exactly; this check does not run a new optimization step.',
                  {'path': str(replacement), 'sha256': sha(replacement), 'bytes': replacement.stat().st_size,
                   'exact_state_reconstruction': True})
        del original, embedding, compact, payload, loaded, rebuilt
        gc.collect()
    del base_state, affinities
    gc.collect()
    uses = in_use([Path(x['path']) for x in candidates])
    assert not uses, uses
    plan = {'status': 'prepared_verified_for_owner_authorized_cleanup',
            'utc': datetime.now(timezone.utc).isoformat(), 'seconds': time.monotonic() - started,
            'authorization': 'Owner requested reclaiming disk from the just-completed OpenAlex campaign for hierarchy experiments.',
            'source_sha256': sha(Path(__file__)), 'protected_final_audit_paths': len(protected),
            'common_affinity_state': str(BASE), 'common_affinity_state_sha256': base_sha,
            'candidates': candidates, 'open_process_references': uses,
            'candidate_allocated_bytes': sum(x['allocated_bytes'] for x in candidates),
            'replacement_bytes': sum(x['replacement']['bytes'] for x in candidates if x['replacement']),
            'free_bytes_after_compact_copies': shutil.disk_usage(C).free,
            'retained': ['All source embeddings, row identities, 2M/4M/12M neural heads and their checkpoints',
                         'All neighbor graphs, 4M normalized vectors and selected p100 affinities',
                         'Selected maps, all score arrays, figures, contracts, source and result/audit JSON',
                         'All 334 files covered by the final campaign audit',
                         'MONET data and all other owners artifacts'],
            'restoration_limit': 'Original pickle byte streams will be retired. Three retain exact compact numerical state; two nonselected affinity alternatives and scratch/cache files require regeneration.'}
    write(OUT / 'plan.json', plan)
    print(json.dumps({'plan': str(OUT / 'plan.json'), 'candidate_gib': plan['candidate_allocated_bytes'] / 2**30,
                      'replacement_gib': plan['replacement_bytes'] / 2**30}), flush=True)


def execute():
    plan = read(OUT / 'plan.json')
    assert plan['source_sha256'] == sha(Path(__file__))
    assert not (OUT / 'complete.json').exists()
    uses = in_use([Path(x['path']) for x in plan['candidates']])
    assert not uses, uses
    protected = read(C / 'campaign-completion-audit-v1.json')['evidence_sha256']
    for x in plan['candidates']:
        p = Path(x['path']); s = p.stat()
        assert p.is_relative_to(C) and p.resolve() == p and not p.is_symlink()
        assert str(p) not in protected
        assert (s.st_ino, s.st_size, s.st_mtime_ns, s.st_nlink) == (x['inode'], x['bytes'], x['mtime_ns'], 1)
        if x['replacement']:
            assert sha(Path(x['replacement']['path'])) == x['replacement']['sha256']
    before = shutil.disk_usage(C).free
    for x in plan['candidates']:
        p = Path(x['path'])
        tombstone = p.with_name(p.name + '.reclaimed-20261018.json')
        write(tombstone, {**x, 'status': 'retired_by_owner_authorized_cleanup',
                         'utc': datetime.now(timezone.utc).isoformat(), 'plan': str(OUT / 'plan.json')})
        p.unlink()
        with (OUT / 'deletion-journal.jsonl').open('a') as f:
            f.write(json.dumps({'path': str(p), 'removed': True, 'utc': datetime.now(timezone.utc).isoformat()}) + '\n')
            f.flush(); os.fsync(f.fileno())
    assert all(Path(p).exists() for p in protected)
    after = shutil.disk_usage(C).free
    result = {'status': 'complete', 'utc': datetime.now(timezone.utc).isoformat(),
              'plan_sha256': sha(OUT / 'plan.json'), 'files_removed': len(plan['candidates']),
              'allocated_bytes_removed': plan['candidate_allocated_bytes'],
              'compact_replacement_bytes': plan['replacement_bytes'],
              'net_allocated_reclamation_bytes': plan['candidate_allocated_bytes'] - plan['replacement_bytes'],
              'free_bytes_before_unlink': before, 'free_bytes_after_unlink': after,
              'observed_free_increase_bytes': after - before,
              'all334_final_audit_files_retained': True, 'GPU_used': False}
    write(OUT / 'complete.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'execute'])
    {'prepare': prepare, 'execute': execute}[p.parse_args().stage]()
