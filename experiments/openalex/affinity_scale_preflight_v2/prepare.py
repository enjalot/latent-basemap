"""Freeze small numerical/byte-budget checks before any new affinity family."""
from datetime import datetime, timezone
import ast
import hashlib
import json
from pathlib import Path
import shutil

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S = C / 'affinity-scale-preflight-v2'
CODE = C / 'affinity-scale-preflight-code-v2'


def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run():
    assert not S.exists() and not CODE.exists()
    graph = C / 'large-tsne-2m-v1/graph'
    receipt = json.loads((graph / 'complete.json').read_text())
    needed = [graph / 'complete.json', graph / 'anchor-vectors.f32.npy', graph / 'cosine-distance.f32.npy',
        C / 'multiscale-tsne-contract.json', C / 'multiscale-tsne-progress.json',
        C / 'affinity-numerics-v1/contract.json', C / 'affinity-numerics-v1/summary.json',
        C / 'affinity-scale-preflight-v1/preparation-failure.json',
        C / 'tsne-env/lib/python3.12/site-packages/openTSNE/affinity.py',
        C / 'native-refinement-transport-v1/fit/i00050/complete.json',
        C / 'native-refinement-3d-v2/fit/i00200/complete.json']
    for name in ['anchor-vectors.f32.npy', 'cosine-distance.f32.npy']:
        assert sha(graph / name) == receipt['files'][name]
    for d in [2, 3]:
        needed += [C / f'tsne/p30x100-{d}d-s0/complete.json']
        assert json.loads(needed[-1].read_text())['status'] == 'complete'
    inputs = {str(p): sha(p) for p in needed}
    for p in Path(__file__).parent.glob('*.py'):
        ast.parse(p.read_text())
    assert shutil.disk_usage(C).free > 150.05 * 2**30
    S.mkdir()
    CODE.mkdir()
    for p in Path(__file__).parent.glob('*.py'):
        shutil.copy2(p, CODE / p.name)
    shutil.copy2(Path(__file__).with_name('raw-solver-provenance.json'), CODE / 'raw-solver-provenance.json')
    (CODE / 'manifest.json').write_text(json.dumps({p.name: sha(p) for p in sorted(CODE.glob('*.py'))}, indent=2) + '\n')
    plan = {'status': 'registered', 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Training-only small-matrix numerical qualification,512 fixed corpus affinity rows,resource arithmetic;no new map-quality scores.',
        'previous_goal_turn_classification': 'progress:4Mgraph/affinity audits,qualified native projection,fullrestart checks and fixed successor production started;literature updated.',
        'fixture_rows': 1024, 'common_k': 300, 'perplexities': [30, 100], 'mixture': 'equal average of separately normalized probabilities,not MultiscaleMixture',
        'seed': 2026101810, 'CPU_threads': 4, 'maximum_seconds': 600, 'maximum_RSS_gib': 3,
        'minimum_available_host_gib': 16, 'minimum_free_disk_gib': 150, 'additional_storage_plan_gib': .05,
        'planned_future_direction': 'Same2M native initialization,50/200 steps,bounded-affine transfer;bandwidth-only commonk300 p30 and mean30/100 arms versus completedp100 controls.',
        'counterevidence': 'Earlier291556-anchor PCA mixture is complete and kept;the proposed comparison is conditional on a different native-layout regime.',
        'no_corpus_fit_admitted': True, 'no_full_affinity_build_admitted': True, 'GPU_used': False, 'final_test_queries_used': False,
        'input_sha256': inputs, 'raw_solver_origin': json.loads(Path(__file__).with_name('raw-solver-provenance.json').read_text())}
    (S / 'contract.json').write_text(json.dumps(plan, indent=2) + '\n')
    execution = {'contract_sha256': sha(S / 'contract.json'), 'manifest_sha256': sha(CODE / 'manifest.json')}
    (S / 'execution.json').write_text(json.dumps(execution, indent=2) + '\n')
    print(json.dumps(execution))


if __name__ == '__main__':
    run()
