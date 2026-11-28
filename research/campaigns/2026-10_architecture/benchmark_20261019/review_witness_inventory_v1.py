"""Admit public scalar witnesses bound to already admitted score inputs."""
import argparse
from pathlib import Path

from .publish_first_test_gate import binding, read, sha, write
from .review_public_preparation import options


def review(root, inventory_path, admission_path, output):
    assert not output.exists()
    inv, admission = read(inventory_path), read(admission_path)
    assert admission['status'] == 'passed' and not admission['failures']
    assert binding(inv['source_inventory']['path']) == inv['source_inventory']
    admitted = [x for x in admission['inventories'] if x['inventory'] == inv['source_inventory']]
    assert len(admitted) == 1
    source_jobs = {x['job']['path']: x['job'] for x in admitted[0]['panels']}
    assert len(inv['entries']) == len(source_jobs) == 6
    witness = inv['witness_implementation']
    assert witness['sha256'] == '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
    assert binding(witness['path']) == witness
    checked = []
    for entry in inv['entries']:
        score_spec = entry['score_spec']
        assert score_spec == source_jobs[score_spec['path']] == binding(score_spec['path'])
        score_job = read(score_spec['path'])
        summary_path = entry['summary']['path']
        assert sha(summary_path) == entry['summary']['sha256']
        assert score_job['expected_outputs'] == [summary_path]
        summary = read(summary_path)
        score_opts = options(score_job['argv'])
        assert binding(entry['job_spec']['path']) == entry['job_spec']
        job = read(entry['job_spec']['path'])
        assert job['id'] == entry['id']
        assert job['argv'][:3] == [score_job['argv'][0], '-m',
                                  'experiments.benchmark_20261019.exact_map_rank_witness']
        opts = options(job['argv'])
        assert set(opts) == {'--summary','--query-map','--reference-map','--query-ids',
                             '--reference-ids','--truth-dir','--out'}
        assert opts['--summary'] == [summary_path] and opts['--out'] == [entry['output']]
        assert not Path(entry['output']).exists() and not (root/'jobs'/job['id']).exists()
        assert job['expected_outputs'] == [entry['output']]
        assert (job['threads'],job['memory_gib'],job['seconds']) == (1,2,600)
        assert not job['gpu'] and not job['is_fit'] and not job.get('env')
        for name in ('query-map','reference-map','query-ids','reference-ids','truth-dir'):
            assert opts['--'+name] == score_opts['--'+name], name
        for name, rec in entry['bound_inputs'].items():
            assert sha(rec['path']) == rec['sha256'], name
        for name in ('query_map','reference_map','query_ids','reference_ids'):
            rec = entry['bound_inputs'][name]
            assert opts['--'+name.replace('_','-')] == [rec['path']]
            assert summary['identity']['input_sha256'][rec['path']] == rec['sha256']
        td = Path(opts['--truth-dir'][0])
        assert sha(td/'truth.json') == entry['truth_manifest_sha256']
        for name, filename in [('truth_ids','ids.i64.npy'),('truth_offsets','offsets.i64.npy')]:
            rec = entry['bound_inputs'][name]
            assert rec['path'] == str(td/filename)
            assert summary['identity']['truth_artifact_sha256'][rec['path']] == rec['sha256']
        checked.append({'job':entry['job_spec'],'score':binding(summary_path)})
    write(output, {'schema':'benchmark-public-witness-manager-admission-v1',
                   'status':'admitted','failures':[], 'inventory':binding(inventory_path),
                   'score_admission':binding(admission_path),'jobs':checked,
                   'reviewer':binding(__file__),'source_vectors_or_test_values_read':False})
    print(binding(output))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','inventory','admission','output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    review(a.root,a.inventory,a.admission,a.output)
