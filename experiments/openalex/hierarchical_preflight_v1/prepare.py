"""Register two descriptive CPU diagnostics before their computation."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
C = ROOT / 'research/fidelity-20261017'
STUDY = C / 'hierarchical-preflight-v1'
CODE = C / 'hierarchical-preflight-code-v1'
PROBE = Path('/data/latent-basemap/sandbox/hier-relayout-20261017')
TRAIN = C / 'training-generalization-v1'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run():
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve registered diagnostic')
    STUDY.mkdir()
    CODE.mkdir()
    for source in Path(__file__).parent.glob('*.py'):
        shutil.copy2(source, CODE / source.name)
    write(CODE / 'manifest.json', {p.name: sha(p) for p in sorted(CODE.glob('*.py'))})
    reported = json.loads((PROBE / 'res_2d_k128_m6000.json').read_text())
    global_reported = json.loads((PROBE / 'res_global_tsne2d.json').read_text())
    maps = {'native': {'path': str(C / 'anneal/cosine-2d/u0200000/evaluation.f32.npy'),
                       'reported_recall': [.06396, .4157333333333333, .6735733333333333]}}
    for name in ['hard', 'blend', 'global']:
        stats = global_reported if name == 'global' else reported[name]
        path = PROBE / ('Y_global_tsne2d.npy' if name == 'global' else f'Y_2d_k128_m6000_{name}.npy')
        maps[name] = {'path': str(path), 'reported_recall': [stats[f'B{b}'] / 100 for b in [15, 250, 2000]]}
    for binding in maps.values():
        binding['sha256'] = sha(binding['path'])
    inputs = [Path(v['path']) for v in maps.values()]
    inputs += [PROBE / f for f in ['common.py', 'hier.py', 'global_tsne.py', 'baseline.py',
                                   'res_2d_k128_m6000.json', 'res_global_tsne2d.json']]
    inputs += [TRAIN / f for f in ['contract.json', 'identity-audit.json', 'truth-complete.json',
                                   'training_query_indices.u32.npy', 'reference_store_rows.u32.npy',
                                   'query_store_rows.u32.npy', 'offsets.u64.npy', 'truth_indices.u32.npy',
                                   'truth_mass.f64.npy', 'native-2d-complete.json', 'native-3d-complete.json',
                                   'native-2d-training.f32.npy', 'native-3d-training.f32.npy']]
    inputs += [ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy',
               ROOT / 'training/uniform-2000000/graph/complete.json',
               ROOT / 'validation/source-truth/complete.json',
               C / 'anneal/cosine-2d/u0200000/recall.f64.npy']
    plan = {'status': 'registered', 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'audit an existing separate transductive probe; diagnose training-only window coverage before any new fit',
        'probe_maps': maps,
        'probe_code_inspection': {
            'fitting_population': 'first255K pool rows:250K reference plus5K development queries; inspected code, not independent fit replay',
            'source_input': 'original half embeddings promoted and L2-normalized FP32',
            'baseline': '2D200K cosine anneal, different from main native300K constant control',
            'window_fit': 'K128 MiniBatchKMeans;6000 nearest map points/center; localp30tSNE with tiny native init; weighted similarity Procrustes',
            'placement': 'hard nearest containing center or weighted average; uncovered points retain native coordinates',
            'scorer': 'sklearn explicit top-k lists; source fractional truth retained, no complete map-tie treatment',
            'saved_arrays': 'FP32 after scoring FP64; audit evaluates the saved arrays and records numeric differences',
            'limitations': ['transductive query inclusion', 'different anchor count, starting checkpoint and tSNE schedule',
                            'no fit replay or proof of original execution provenance', 'no density2M/full125M evidence',
                            'cannot causally attribute previous wide-recall loss to out-of-sample placement alone']},
        'training_dimensions': [2, 3], 'training_anchor_count': 2000000,
        'training_query_count': 512, 'training_reference_count': 1999488,
        'training_only_truth': 'first512 queries from frozen training-generalization-v1; latter512 dev queries never read',
        'base': 'saved native300K CPU FP32 training-anchor coordinates',
        'centers': {'method': 'MiniBatchKMeans', 'n_clusters': 128, 'random_state': 0, 'n_init': 3,
                    'batch_size': 8192, 'max_iter': 100, 'max_no_improvement': 10,
                    'reassignment_ratio': .01, 'tol': 0., 'init': 'k-means++'},
        'window_sizes': [6000, 47059],
        'window_size_rationale': 'literal sideprobe size and ceil(6000/255000*2000000); fixed without training-window results',
        'window_selection': 'FP64 Euclidean distance then anchor index; exactlyM; log boundary ties; exhaustive center witnesses',
        'owner': 'nearest center among windows containing point; lower center ID breaks exact ties; uncovered=-1',
        'coverage_columns': ['any_shared_window', 'inside_query_owner_window', 'same_owner', 'inside_owner_but_different_owner'],
        'interpretation': 'descriptive training-only opportunities/seam exposure, not a recall ceiling, optimization or promotion result',
        'parameter_selection': 'none', 'new_layout_fits': 0, 'final_test_queries_used': False,
        'cpu_threads': 4, 'elapsed_cap_seconds': 1200, 'maximum_rss_gib': 4,
        'minimum_available_host_gib': 16, 'minimum_free_disk_gib': 150,
        'additional_storage_plan_gib': .5, 'GPU_claimed': False,
        'scoring_manifest_sha256': sha(C / 'priority-code-v1/manifest.json'),
        'input_sha256': {str(p): sha(p) for p in inputs}}
    # Check inherited identities against their original audited receipts before freezing.
    for dimension in [2, 3]:
        receipt = json.loads((TRAIN / f'native-{dimension}d-complete.json').read_text())
        name = f'native-{dimension}d-training.f32.npy'
        assert sha(TRAIN / name) == receipt['files'][name]
    truth = json.loads((TRAIN / 'truth-complete.json').read_text())
    for name in ['offsets.u64.npy', 'truth_indices.u32.npy', 'truth_mass.f64.npy']:
        assert sha(TRAIN / name) == truth['files'][name]
    identities = json.loads((TRAIN / 'identity-audit.json').read_text())
    for name in ['training_query_indices.u32.npy', 'reference_store_rows.u32.npy', 'query_store_rows.u32.npy']:
        assert sha(TRAIN / name) == identities['files'][name]
    write(STUDY / 'contract.json', plan)
    write(STUDY / 'execution.json', {'contract_sha256': sha(STUDY / 'contract.json'),
          'worker_sha256': sha(CODE / 'hierarchical_preflight.py'), 'manifest_sha256': sha(CODE / 'manifest.json')})
    write(STUDY / 'preparation.json', {'status': 'passed', 'created_utc': datetime.now(timezone.utc).isoformat(),
          'membership_hand_fixture': 'counts, bit membership and nearest containing owner checked on six-point overlapping windows',
          'inherited_training_identity_and_truth_hashes': 'passed', 'final_test_queries_used': False})
    print(json.dumps({'study': str(STUDY), 'contract_sha256': sha(STUDY / 'contract.json'),
                      'manifest_sha256': sha(CODE / 'manifest.json')}))


if __name__ == '__main__':
    run()
