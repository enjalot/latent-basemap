"""Stage fresh v4 scorer bindings for the registered OA2M N2 1M panel."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
BASE = ROOT / 'jobs/specs/openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v1.json'
INTERNAL = ROOT / 'jobs/specs/openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v2.json'
SCHEDULER = ROOT / 'jobs/specs/openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v2.job.json'
RECEIPT = ROOT / 'reports/openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-staging-v2.json'
OUT = ROOT / 'scores-density-v2/openalex-denseon/N2-2m/dev_queries/field/proj_4m_prefix_1000000'
CODE = Path('/home/enjalot/code/latent-basemap/experiments/benchmark_20261019')

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def write_once(path: Path, obj: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + '\n')

def main() -> None:
    for p in (INTERNAL, SCHEDULER, RECEIPT, OUT):
        if p.exists():
            raise FileExistsError(p)
    internal = json.loads(BASE.read_text())
    scheduler = json.loads((ROOT / 'jobs/specs/openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v1.job.json').read_text())
    internal['id'] = 'openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v2'
    internal['output_dir'] = str(OUT)
    internal['expected_outputs'] = [str(OUT / 'summary.json')]
    internal['bindings']['density_curve_score_v4.py'] = {
        'path': str(CODE / 'density_curve_score_v4.py'),
        'sha256': sha(CODE / 'density_curve_score_v4.py')}
    internal['bindings']['density_curve_score_runner_v4.py'] = {
        'path': str(CODE / 'density_curve_score_runner_v4.py'),
        'sha256': sha(CODE / 'density_curve_score_runner_v4.py')}
    scheduler['id'] = 'openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v2'
    scheduler['argv'] = [
        '/home/enjalot/code/latent-basemap/.venv/bin/python', '-m',
        'experiments.benchmark_20261019.density_curve_score_runner_v4',
        '--spec', str(INTERNAL)]
    scheduler['expected_outputs'] = internal['expected_outputs']
    write_once(INTERNAL, internal)
    write_once(SCHEDULER, scheduler)
    write_once(RECEIPT, {
        'schema': 'openalex2m-density-score-staging-v2', 'status': 'staged-awaiting-manager-review',
        'supersedes': {'job_id': 'openalex2m-N2-density-dev-field-proj_4m_prefix_1000000-score-v1',
                       'reason': 'v3 scorer rejected the canonical native fit receipt because it lacks generic method/training_size fields; no score output was written'},
        'internal_spec': {'path': str(INTERNAL), 'sha256': sha(INTERNAL)},
        'scheduler_spec': {'path': str(SCHEDULER), 'sha256': sha(SCHEDULER)},
        'adapter': {'path': str(CODE / 'density_curve_score_v4.py'), 'sha256': sha(CODE / 'density_curve_score_v4.py')},
        'runner': {'path': str(CODE / 'density_curve_score_runner_v4.py'), 'sha256': sha(CODE / 'density_curve_score_runner_v4.py')},
        'tests': {'path': str(CODE / 'tests/test_density_curve_score_v4_native_receipt.py'),
                  'sha256': sha(CODE / 'tests/test_density_curve_score_v4_native_receipt.py'),
                  'job_id': 'density-curve-score-v4-native-receipt-tests-v2',
                  'junit_sha256': sha(ROOT / 'reports/density-curve-score-v4-native-receipt-tests-v2.junit.xml')},
        'output_dir_absent_at_staging': not OUT.exists(),
        'arithmetics_and_rank_engine': 'Copied from density_curve_score_v3; AST-equivalence test replaces only the coordinate-receipt validation statement.',
    })

if __name__ == '__main__':
    main()
