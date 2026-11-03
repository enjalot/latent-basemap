"""Admit future public projection throughput changes after exact replay."""
from .common import *
from .projection_batch_runner import paths
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate


def run():
    qp = ROOT/'reports/public-projection-batch1024-qualification-v1.json'; q = read(qp)
    assert q['status'] == 'passed' and len(q['records']) == 4
    assert all(r['full_query_batch_change_bitwise'] and r['all_reference_hash_checks_retained'] for r in q['records'])
    assert {(r['dimension'], r['negative_sample_rate']) for r in q['records']} == {(2, 5), (2, 60), (3, 5), (3, 60)}
    evidence = ROOT/'registrations/public-projection-active-memory-v1.json'
    e = read(evidence); assert e['hard_phase_memory_gib'] == 4
    revisions = []
    for p in (ROOT/'queue').glob('*.json'):
        if (ROOT/'queue-cancelled'/p.name).exists():
            continue
        item = read(p); spec = read(item['job']['path'])
        if not any(str(x).endswith('projection_only.py') for x in spec['argv']):
            continue
        if (ROOT/'jobs'/spec['id']/'state.json').exists():
            continue
        assert not spec['gpu'] and not spec['is_fit'] and spec['threads'] == 4 and spec['memory_gib'] == 12
        assert not any(Path(o).exists() for o in spec['expected_outputs'])
        identifier = spec['id']+'-batch1024-memory-v2'; original = Path(spec['argv'][-1])
        revised, audit = paths(original)
        immutable(ROOT/'queue-cancelled'/p.name, dict(reason='Qualified bitwise batch1024 insertion; retained full per-batch frozen-reference checks. Public projection hard memory4GiB; original numeric settings and runtime bound retained.', successor=identifier))
        job(identifier, [spec['argv'][0], '-m', MODULE+'.projection_batch_runner', original],
            seconds=spec['seconds'], threads=4, memory=4, disk=spec['disk_gib'],
            outputs=[*spec['expected_outputs'], audit], dependencies=[*item['dependencies'], qp, evidence],
            priority=item['priority'], env=spec['env'])
        validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
        revisions.append(dict(original=spec['id'], original_spec=item['job'], successor=identifier,
            successor_spec=bind(ROOT/'specs'/(identifier+'.job.json')), projected_runtime_bound_seconds=spec['seconds'],
            actual_projection_spec_producer=str(revised), per_fit_batch_admission=str(audit)))
    assert len(revisions) == 16
    immutable(ROOT/'registrations/public-projection-throughput-v2.json', dict(status='registered', revisions=revisions,
        qualification=bind(qp), memory_evidence=bind(evidence), original_projection_not_interrupted=True,
        scope='Sixteen unstarted canonical UMAP public projection jobs. Same source search, fit, epochs, negatives, seed, threads and original9000/12000/24000second bounds. Only batch1024 and hard4GiB admission differ.',
        per_fit_replay='Each actual future geometry first replays1024 development queries atbatch128 and1024, reversed, and three singles before starting its full projection.',
        timing='Throughput timings include the batch change. Report original-runner time, added per-fit witness time and complete scheduler wall separately; do not attribute this implementation speedup to a learning scaling law.',
        runner=bind(Path(__file__).with_name('projection_batch_runner.py')), source=bind(Path(__file__)), registered_utc=now()))
    print('PUBLIC PROJECTION SUCCESSORS', len(revisions), flush=True)


if __name__ == '__main__':
    run()
