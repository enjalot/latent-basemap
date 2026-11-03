"""Freeze a renderer for the existing attraction family; no fitting or scoring."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C/'affinity-training-v1'
FROZEN = C/'affinity-final-figure-code-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    execution_path = STUDY/'final-figure-execution.json'
    if FROZEN.exists() or execution_path.exists() or (STUDY/'figures-v1').exists():
        raise FileExistsError('Preserve previous figure preparation')
    if sha(STUDY/'contract.json') != 'a648523804949fc44eeadb668a4a34a1c07f226c606cfb5b21355a5d6751d701':
        raise ValueError('Changed attraction contract')
    identities = []
    for pid, filename in [(3058930, 'run_affinity_study.py'),
                          (3059456, 'score_affinity_study.py'),
                          (3065181, 'watch_affinity_audit.py')]:
        process = Path('/proc')/str(pid)
        command = (process/'cmdline').read_bytes().replace(b'\0', b' ').decode()
        if filename not in command or str(C) not in command:
            raise ValueError('Prerequisite PID no longer matches expected job')
        fields = (process/'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] == 'Z':
            raise ValueError('Prerequisite already exited during preparation')
        identities.append({'pid': pid, 'start_ticks': int(fields[19]), 'command': command.strip()})
    names = ['render_attraction_final.py', 'prepare_attraction_figures.py']
    for name in names:
        ast.parse(Path(__file__).with_name(name).read_text())
    FROZEN.mkdir()
    for name in names:
        shutil.copy2(Path(__file__).with_name(name), FROZEN/name)
    manifest = {name: sha(FROZEN/name) for name in names}
    (FROZEN/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    execution = {'status': 'prepared_pending_complete_audited_family',
        'prepared_utc': datetime.now(timezone.utc).isoformat(),
        'manifest_sha256': sha(FROZEN/'manifest.json'),
        'study_contract_sha256': sha(STUDY/'contract.json'),
        'audit_execution_sha256': sha(STUDY/'audit-execution.json'),
        'window_sha256': sha(STUDY/'window.json'),
        'prerequisites': identities, 'maximum_seconds': 120,
        'maximum_cpu_rss_bytes': 2*2**30, 'disk_floor_gib': 150,
        'host_available_floor_gib': 16, 'storage_allowance_bytes': 25*2**20,
        'storage_allowance_is_within_existing_study_reservation': True,
        'output_directory': str(STUDY/'figures-v1'),
        'planned_outputs': ['attraction-recall.png', 'attraction-recall.svg',
                            'attraction-tight-changes.png', 'attraction-tight-changes.svg',
                            'plot-data.json', 'contrasts.csv'],
        'metrics_recomputed': False, 'new_bootstrap_draws': False,
        'manual_visual_review_required': True, 'gpu_used': False,
        'final_test_queries_used': False, 'new_scientific_contrasts': False}
    execution_path.write_text(json.dumps(execution, indent=2)+'\n')
    print(json.dumps({'execution': str(execution_path), 'execution_sha256': sha(execution_path),
                      'manifest_sha256': execution['manifest_sha256']}), flush=True)


if __name__ == '__main__':
    run()
