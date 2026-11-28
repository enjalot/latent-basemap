"""Conditional admission and serialized resources for a fresh3D replication."""
import os
import time
from hierarchy_common import H, C, read, write, now, sha, checked, guard

PROTOCOL = H/'openalex-confirmation3d-protocol-v3.json'
PROTOCOL_SHA = '5e3799aeaf2e3548b9d9b5ac7e6036419cee5f9bb20b67ef3cf029a28553229b'
SELECTION = H/'openalex-confirmation3d-selection-v1.json'
STAGES = ['roles', 'native', 'truth', 'search', 'incumbent', 'local', 'scores', 'audit']


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def skipped(out, stage, reason):
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'stage': stage, 'admitted': False,
          'skip_reason': reason, 'protocol_sha256': PROTOCOL_SHA, 'confirmation_quality_opened': False,
          'final_test_queries_used': False, 'production_promotion': False})
    return False


def gate(out, stage):
    checked(PROTOCOL, PROTOCOL_SHA)
    previous = H/'openalex-3d-audit-v3' if stage == 'roles' else H/f'openalex-confirmation3d-{STAGES[STAGES.index(stage)-1]}-v3'
    while not (previous/'terminal.json').exists(): check(); time.sleep(5)
    terminal = read(previous/'terminal.json')
    if terminal['status'] != 'complete': return skipped(out, stage, 'Required predecessor failed or was interrupted: '+previous.name)
    checked(previous/'summary.json', terminal['summary_sha256']); prior = read(previous/'summary.json')
    if not prior.get('admitted', True): return skipped(out, stage, prior['skip_reason'])
    if stage == 'roles':
        contract = read(H/'contract.json')
        if time.time() >= contract['confirmation_selection_cutoff_timestamp']: return skipped(out, stage, 'Original selection cutoff reached before fresh-role admission')
        score = H/'openalex-full3d-scores-v2'; st = read(score/'terminal.json')
        assert st['status'] == 'complete'; checked(score/'summary.json', st['summary_sha256']); summary = read(score/'summary.json')
        if not (prior['all_gates_reproduced'] and prior['full3D_development_screen_passed'] and summary['development_screen_passed']):
            return skipped(out, stage, 'Frozen full3D candidate did not pass the original audited development screen')
        assert summary['comparisons'][0]['candidate'] == 'selected085' and summary['comparisons'][0]['control'] == 'selected'
        protocol = read(PROTOCOL)
        for path, digest in protocol['input_sha256'].items(): check(); checked(path, digest)
        paths = [PROTOCOL, previous/'summary.json', previous/'full-audit.json', score/'summary.json']
        for name in ['openalex-full3d-graphs-v1', 'openalex-full3d-fits-v1', 'openalex-full3d-search-v2', 'openalex-full3d-insert-v2']:
            folder = H/name; t = read(folder/'terminal.json'); assert t['status'] == 'complete'; checked(folder/'summary.json', t['summary_sha256']); paths.append(folder/'summary.json')
        for case in ['local100', 'selected085']:
            paths.extend([H/f'openalex-full3d-insert-v2/maps/{case}/complete.json', H/f'openalex-full3d-insert-v2/maps/{case}/coordinates.f32.npy'])
        paths.extend([C/'density-2m-v1/reference_store_rows.u32.npy', C/'dose/constant-3d/u0300000/model.pt',
                      C/'density-300k-v1/maps/2m-constant-3d-300000/coordinates.f32.npy',
                      C/'affine-partial-tsne-v1/maps/3d-i00010/coordinates.f32.npy'])
        assert not SELECTION.exists(), 'Never replace a frozen confirmation selection'
        bindings = {str(p): sha(p) for p in paths}
        if time.time() >= contract['confirmation_selection_cutoff_timestamp']:
            return skipped(out, stage, 'Original selection cutoff reached during input verification')
        write(SELECTION, {'status': 'candidate_frozen_before_new_confirmation_identity_selection_and_quality', 'utc': now(),
              'candidate': 'selected085', 'dimension': 3, 'input_sha256': bindings,
              'protocol_sha256': PROTOCOL_SHA, 'development_comparison': summary['comparisons'][0],
              'bootstrap_seed': 2026101974, 'bootstrap_draws': 100000, 'new_query_seed': 2026101973,
              'no_reuse_for_tuning': True, 'production_promotion': False})
    selection = read(SELECTION)
    assert selection['dimension'] == 3 and selection['candidate'] == 'selected085' and selection['protocol_sha256'] == PROTOCOL_SHA
    assert selection['no_reuse_for_tuning'] and selection['bootstrap_seed'] == 2026101974
    for path, digest in selection['input_sha256'].items(): check(); checked(path, digest)
    write(out/'admission.json', {'status': 'admitted', 'utc': now(), 'stage': stage,
          'selection_sha256': sha(SELECTION), 'predecessor_summary_sha256': sha(previous/'summary.json'), 'protocol_sha256': PROTOCOL_SHA})
    return True
