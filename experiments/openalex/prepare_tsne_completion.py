"""Prepare completion of the existing3D control; no live checkpoint is opened."""
import ast
import shutil
from tsne_completion_common import *


def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    if STUDY.exists() or CODE.exists():
        raise FileExistsError('Preserve existing preparation')
    assert read(C/'tsne-terminal-accounting-v1/complete.json')['status'] == 'passed'
    assert read(BASELINE/'audits/p100-3d-s0-i01250.json')['status'] == 'passed'
    assert read(C/'normalization-local-cap-v1/result-audit.json')['status'] == 'passed'
    assert not (PARENT/'complete.json').exists()
    inputs = {}
    def bind(path, digest=None):
        actual = sha256(path)
        if digest is not None:
            assert actual == digest, str(path)
        inputs[str(path)] = actual
    paths = [BASELINE/'contract.json', BASELINE/'fit-window.json', PARENT/'contract.json',
        BASELINE/'preparation-complete.json', BASELINE/'audits/p100-3d-s0-i01250.json',
        C/'normalization-local-cap-v1/summary.json', C/'normalization-local-cap-v1/result-audit.json',
        C/'affinity-fittedP-audit-v1/complete.json', C/'tsne-terminal-accounting-v1/complete.json',
        C/'tsne-terminal-accounting-v1/contract.json',
        BASELINE/'anchor_store_rows.u32.npy', ROOT/'training/uniform-2000000/graph/store_rows.u32.npy',
        C/'density-2m-v1/reference_store_rows.u32.npy', C/'density-2m-v1/query_store_rows.u32.npy',
        C/'density-2m-v1/query_source_rows.u32.npy', ROOT/'validation/query-metadata.json',
        C/'native-init-tsne-2m-v1/contract.json']
    for path in paths:
        bind(path)
    for path, digest in read(C/'tsne-terminal-accounting-v1/contract.json')['source_sha256'].items():
        if path.endswith('/openTSNE/tsne.py'):
            bind(Path(path), digest)
    for path in control_coordinates().values():
        bind(path)
    for folder in [PARENT/'i01250/original250k', PARENT/'i01250/density2m']:
        for name in ['score.json', 'recall.f64.npy']:
            bind(folder/name)
    for path in [PARENT/'i01250/complete.json', PARENT/'i01250/placed/complete.json', PARENT/'i01250/scoring-complete.json']:
        bind(path)
    for folder in [C/'native-local-cap-v1/control-3d', C/'normalization-local-cap-v1/3d-learned-cap2']:
        bind(folder/'complete.json')
        for panel in ['original250k', 'density2m']:
            for name in ['score.json', 'recall.f64.npy', 'continuity.f64.npy']:
                bind(folder/panel/name)
    for folder in [ROOT/'validation/source-truth', C/'density-2m-v1/source-truth', BASELINE/'placement-search']:
        bind(folder/'complete.json')
        for name, receipt in read(folder/'complete.json')['files'].items():
            bind(folder/name, receipt if isinstance(receipt, str) else receipt['sha256'])
    prior = read(BASELINE/'progress.json')
    baseline_tokens = [process_token(pid) for pid in [prior['pid']]+[v['pid'] for v in prior['children'].values()]]
    baseline_tokens = [token for token in baseline_tokens if token is not None]
    assert any(token['pid'] == read(PARENT/'progress.json')['pid'] for token in baseline_tokens)
    init_tokens = [process_token(pid) for pid in [2966794, 2974317]]
    assert all(token is not None for token in init_tokens)
    source = Path(__file__).parent
    names = ['tsne_completion_common.py', 'prepare_tsne_completion.py', 'run_tsne_completion.py',
             'fit_tsne_completion.py', 'score_tsne_completion.py', 'audit_tsne_completion.py', 'render_tsne_completion.py']
    for name in names:
        ast.parse((source/name).read_text())
    disk_guard(ROOT, 25*2**30)
    STUDY.mkdir(); CODE.mkdir()
    for name in names:
        shutil.copyfile(source/name, CODE/name)
    write_json(CODE/'manifest.json', {name: sha256(CODE/name) for name in names})
    (STUDY/'parent-log-prefix.txt').write_text((BASELINE/'fit-3d.log').read_text())
    bind(STUDY/'parent-log-prefix.txt')
    write_json(STUDY/'contract.json', {'status': 'prepared_not_admitted', 'created_utc': now(),
        'purpose': 'Finish the already specified3D p100 PCA control at2250 actual updates if its original6h shared window expires first.',
        'separate_execution': 'Preserve the original window, checkpoint and incomplete result. A new bounded continuation is a separate artifact, not a retry resetting the old budget.',
        'target_total_actual_updates': 2250, 'dimension': 3, 'anchors': 2000000,
        'method': 'Continue the same coordinates, joint affinities, gains and momentum; dof1, BH16threads, exaggeration1, momentum.8, auto learning rate. No new initialization.',
        'admission': 'Require explicit recorded agent review of the original terminal run, all baseline processes exited, stable checkpoint/log hashes, then actual exit of native-init controller, children and audit watcher.',
        'parent_qualification': 'Validate complete single-attempt log, original fit binding, actual saved update count, finite states/P and pair witnesses. Full2M-state2-step versus1+pickle+1 exact restart canary; discard canary updates.',
        'parent_qualification_cap_seconds': 300,
        'final_checkpoint_audit_cap_seconds': 180,
        'fit_window_seconds_including_qualification': 7200, 'program_window_seconds': 9000,
        'score_and_independent_audit_cap_seconds': 900, 'render_cap_seconds': 60,
        'forecast': 'Remaining actual updates times maximum recent five complete50-step block rate, times1.35, plus180 seconds; must fit remaining fit window.',
        'placement': 'Same fixed2M training-anchor lookup, mode30 tau.05, three mean shifts, bandwidth2*median nearest-other anchor spacing, no jitter.',
        'controls': CONTROLS, 'comparisons': '2250 minus each control on both existing development panels, all12 recall budgets and continuity;9 selected scalar metrics per control.',
        'family_size': FAMILY, 'metrics': METRICS, 'bootstrap_draws': DRAWS, 'bootstrap_seed': SEED,
        'uncertainty': 'Shared paired query resamples, percentile .025/27 and1-.025/27; fixed trajectories and reused development queries, not seed uncertainty.',
        'native_reference_screen': 'Report both B15 gains>=.01 with family lower>0; wider/continuity differences>=-.005; all12-budget field/decade/type macro differences>=-.01. No automatic promotion.',
        'previous1250_comparison': 'Descriptive dose effect; no added acceptance threshold and no claim of plateau from a nonsignificant interval.',
        'partial_policy': 'Preserve any partial new checkpoint; score the registered2250 endpoint only. No automatic further extension.',
        'input_sha256': inputs, 'dependency_manifests': {str(p): sha256(p/'manifest.json') for p in DEPENDENCIES},
        'baseline_processes': baseline_tokens, 'native_init_processes': init_tokens,
        'cpu_fit_threads': 16, 'score_threads': 4, 'fit_rss_cap_gib': 48, 'score_rss_cap_gib': 8,
        'available_host_floor_gib': 16, 'free_disk_floor_gib': 150,
        'additional_storage_plan_gib': 25, 'campaign_storage_plan_gib': 197.85,
        'gpu_used': False, 'final_test_queries_used': False, 'full125m_projection_complete': False})
    write_json(STUDY/'execution.json', {'status': 'prepared_not_admitted', 'created_utc': now(),
        'contract_sha256': sha256(STUDY/'contract.json'), 'manifest_sha256': sha256(CODE/'manifest.json'),
        'no_live_checkpoint_read': True, 'no_new_fit_started': True})
    print(read(STUDY/'execution.json'), flush=True)


if __name__ == '__main__':
    run()
