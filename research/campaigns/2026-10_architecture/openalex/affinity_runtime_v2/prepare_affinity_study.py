"""Register the full attraction factorial only after normalization is audited."""
from datetime import datetime, timezone
from pathlib import Path
import ast
import hashlib
import json
import shutil

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT = C.parents[1]
REPO = Path(__file__).parent
INDEX = Path('/home/enjalot/code/latent-basemap/experiments/openalex/comparison.json')
STUDY = C/'affinity-training-v1'
CODE = C/'affinity-training-code-v1'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def run():
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Existing attraction registration; preserve it')
    original = read(C/'normalization-v1/comparison.json')
    dense = read(C/'normalization-density-v1/comparison.json')
    input_hashes = {}
    for directory, audit_name in [('normalization-v1', 'comparison-audit.json'),
                                   ('normalization-density-v1', 'result-audit.json')]:
        folder = C/directory
        audit = read(folder/audit_name)
        if audit['status'] != 'passed' or audit['comparison_sha256'] != sha(folder/'comparison.json'):
            raise ValueError('Normalization comparison is not independently audited')
        for name in ['contract.json', 'comparison.json', audit_name]:
            input_hashes[str(folder/name)] = sha(folder/name)
    if original['status'] != 'complete' or dense['status'] != 'complete':
        raise ValueError('Normalization studies are incomplete')
    learned_passes = all(original['results'][d]['passes_screen'] and
                         dense['results'][d]['passes_supplementary_screen'] for d in ['2', '3'])
    recipe = 'learned_logit' if learned_passes else 'native'
    decision = {'recipe': recipe, 'learned_passes_original_and_dense_in_both_dimensions': learned_passes,
        'original_pass_dimensions': [d for d in ['2', '3'] if original['results'][d]['passes_screen']],
        'dense_pass_dimensions': [d for d in ['2', '3'] if dense['results'][d]['passes_supplementary_screen']],
        'rule': 'Use learned_logit only if it passes both registered screens in both dimensions; otherwise retain the original native objective for a common2D/3D attraction comparison.',
        'scope': 'Adaptive choice from earlier development studies; no independent-confirmation claim.'}
    dependencies = {}
    for directory, expected in [('priority-code-v1', '31fbf1a8e1e86300b685804c147ae20d197fbc173fd8e912530994b457083d40'),
        ('affinity-sampler-gpu-code-v2', '838dcf278dba37ea4412976c71304bdc4e2f2cd369bf623aa37137984eb2b560'),
        ('native-local-cap-code-v1', '28a10e2a92fc30286a2848f05a92c4fc92b541615aaba6b3047ab17860b16804')]:
        folder = C/directory
        if sha(folder/'manifest.json') != expected:
            raise ValueError('Changed frozen dependency')
        dependencies[str(folder)] = expected
        for name, digest in read(folder/'manifest.json').items():
            if sha(folder/name) != digest:
                raise ValueError('Changed frozen source')
    source_files = {}
    for directory, names in [
        ('affinity-training-runtime-code-v2', ['affinity_study_common.py', 'affinity_study_inference.py', 'train_affinity_study.py']),
        ('affinity-comparison-runtime-code-v2', ['affinity_study_scoring.py', 'score_affinity_study.py'])]:
        for name in names:
            source = C/directory/name
            if sha(source) != read(C/directory/'manifest.json')[name] or sha(REPO/name) != sha(source):
                raise ValueError('Production source differs from the CPU-qualified component')
            source_files[name] = source
    for directory in ['affinity-training-runtime-v2', 'affinity-comparison-runtime-v2']:
        receipt = read(C/directory/'complete.json')
        if receipt['status'] != 'passed' or receipt['contract_sha256'] != sha(C/directory/'contract.json'):
            raise ValueError('CPU component qualification failed')
        for name in ['contract.json', 'complete.json']:
            input_hashes[str(C/directory/name)] = sha(C/directory/name)
    for name in ['run_affinity_study.py', 'prepare_affinity_study.py']:
        source_files[name] = REPO/name
    for source in source_files.values():
        ast.parse(source.read_text())
    # All future CUDA results must bind this already frozen qualification.
    cuda = read(C/'affinity-sampler-gpu-v2/contract.json')
    qualified = read(C/'affinity-sampler-gpu-v2/complete.json')
    if qualified['status'] != 'passed' or len(qualified['restart_cases']) != 16 or len(qualified['timing_cases']) != 4:
        raise ValueError('Successor CUDA qualification incomplete')
    input_hashes.update(cuda['input_sha256'])
    for name in ['contract.json', 'execution.json', 'complete.json']:
        input_hashes[str(C/'affinity-sampler-gpu-v2'/name)] = sha(C/'affinity-sampler-gpu-v2'/name)
    panel = C/'density-2m-v1'
    for name in ['contract.json', 'source-truth/complete.json']:
        input_hashes[str(panel/name)] = sha(panel/name)
    for name, digest in read(panel/'contract.json')['prepared_files'].items():
        input_hashes[str(panel/name)] = digest
    for name in ['query-metadata.json', 'source-truth/complete.json']:
        input_hashes[str(ROOT/'validation'/name)] = sha(ROOT/'validation'/name)
    for dimension in [2, 3]:
        for panel_name in ['original250k', 'density2m']:
            folder = C/f'native-local-cap-v1/control-{dimension}d'/panel_name
            for name in ['score.json', 'recall.f64.npy', 'continuity.f64.npy']:
                input_hashes[str(folder/name)] = sha(folder/name)
    parents = read(C/'normalization-v1/contract.json')['parents']
    # Registration construction continues below after all prerequisite checks.
    return finish_registration(source_files, input_hashes, dependencies, parents, recipe, decision)


def finish_registration(source_files, input_hashes, dependencies, parents, recipe, decision):
    index = read(INDEX)['fidelity_campaign']
    allocation = index['storage_plan_gib_with_registered_followups']+8
    free = shutil.disk_usage(C).free/2**30
    if free < 158:
        raise RuntimeError('Insufficient disk headroom')
    stamp = datetime.now(timezone.utc).isoformat()
    plan = {'status': 'registered', 'created_utc': stamp, 'deadline_utc': '2026-10-18T00:25:27Z',
        'rationale': 'Separate positive-support breadth and conditional weighting on the same2M training rows after the normalization comparison.',
        'objective_decision': decision, 'recipe': recipe,
        'dimensions': [2, 3], 'widths': [15, 300], 'weighted': [False, True],
        'training_rows': 2000000, 'parent_total_updates': 200000,
        'milestones_total_updates': [250000, 300000], 'additional_updates_per_fit': 100000,
        'production_fits': 8, 'total_new_successful_updates': 800000, 'parents': parents,
        'input_sha256': input_hashes, 'dependency_manifests_sha256': dependencies,
        'positive_laws': 'Uniform source row, commonFP64uniform draws; first15/300 rank-uniform or p100 conditional weights renormalized within selected width.',
        'shared_between_cells': 'Parent model, optimizer moments, scaler and RNG; graph and source embeddings; objective/noise policy; model optimizer, batch, successful-update dose and evaluation roles.',
        'noise_law': 'Uniform self-allowed native noise' if recipe == 'native' else 'Uniform ordered nonself learned-logit noise',
        'sampling_note': 'The new first15 overlaps99.89365% of historical native directed edges. Common-graph control is explicit; random-draw cadence also differs from the historical recipe.',
        'qualification_probe_states_are_not_parents': True,
        'evaluation': {'queries': 5000, 'reference_panels': [250000, 2000000], 'source_k': 15,
            'original_budgets': [15, 30, 50, 100, 250, 500, 1000, 2000],
            'dense_budgets': [15, 250, 2000, 16000],
            'inference': 'Same normalized-half input convention; fullFP32 inference withTF32off; eight rebatched GPU witnesses per snapshot.',
            'interim': '250K descriptive only; no interim selection', 'selection_updates': 300000},
        'candidate_laws': ['weighted15', 'uniform300', 'weighted300'],
        'controls': ['same-dimension common-graph uniform15', 'same-dimension original native300K'],
        'metrics_per_contrast': ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
            'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity'],
        'bootstrap_family_size': 126, 'bootstrap_resamples': 100000, 'bootstrap_seed': 2026101737,
        'family_definition': '2dimensions*3candidates*2controls*9metrics +2dimensions*9width-by-weight interactions',
        'interaction': 'weighted300-uniform300-weighted15+uniform15; reported separately, not a selection criterion',
        'screen': {'tight_gain_both_panels_min': .01, 'tight_family95_lower_min_exclusive': 0,
            'wider_recall_loss_max': .005, 'all12budget_cohort_macro_loss_max': .01,
            'continuity_loss_max_both_panels': .005,
            'controls_required': 'Both controls for every candidate, assessed separately by dimension'},
        'GPU_admission': 'Successful full16-case CUDA qualification, actual prior deferred-density controller/child exit, sharedGpuLease, and measured full-dose runtime forecast.',
        'gpu_fit_cap_seconds': 19800, 'program_cap_seconds': 23400,
        'timing_multiplier': 1.2, 'setup_checkpoint_allowance_seconds': 600,
        'timing_scope': 'Use measured weighted300 rate in each dimension for all four corresponding positive laws, then add20% and600seconds. Other laws are not separately long-timed.',
        'cpu_scoring_active_cap_seconds': 900, 'scoring_completion_grace_seconds': 900,
        'independent_result_audit_required': True,
        'cap_policy': 'One program window including input verification, all fits and scoring; no reset, automatic retry or automatic resume. Existing checkpoints and failures are retained.',
        'additional_storage_plan_gib': 8, 'campaign_storage_plan_gib': allocation,
        'free_disk_floor_gib': 150, 'host_available_floor_gib': 16, 'whole_device_cap_bytes': 30000000000,
        'free_disk_gib_at_registration': free, 'automatic_promotion': False,
        'interpretation': 'Adaptive reused development after prior objective results; one inherited parent trajectory per dimension, not independent confirmation.',
        'final_test_queries_used': False, 'full125m_projection_complete': False}
    STUDY.mkdir()
    CODE.mkdir()
    for name, source in source_files.items():
        shutil.copy2(source, CODE/name)
    write(CODE/'manifest.json', {name: sha(CODE/name) for name in source_files})
    write(STUDY/'contract.json', plan)
    execution = {'status': 'prepared', 'created_utc': stamp,
        'contract_sha256': sha(STUDY/'contract.json'), 'manifest_sha256': sha(CODE/'manifest.json'),
        'frozen_code': str(CODE), 'production_started': False,
        'training_runtime_qualification_sha256': sha(C/'affinity-training-runtime-v2/complete.json'),
        'comparison_runtime_qualification_sha256': sha(C/'affinity-comparison-runtime-v2/complete.json')}
    write(STUDY/'execution.json', execution)
    print(json.dumps({'study': str(STUDY), 'recipe': recipe, 'objective_decision': decision,
        'contract_sha256': execution['contract_sha256'], 'manifest_sha256': execution['manifest_sha256'],
        'campaign_storage_plan_gib': allocation, 'status': 'registered_not_launched'}, indent=2), flush=True)


if __name__ == '__main__':
    run()
