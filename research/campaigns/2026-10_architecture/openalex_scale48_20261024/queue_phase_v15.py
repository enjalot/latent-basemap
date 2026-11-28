"""Complete all R16 readouts before further bulk projection backfill."""
from .common import *
from . import queue_phase_v14 as previous
from .queue_phase_v11 import injected
import sys


QUAL = ROOT/'reports/queue-phase-v15-qualification-v1.json'
POLICY = ROOT/'registrations/round16-readout-priority-v1.json'


def reader(original, overrides):
    def effective(path):
        value = original(path)
        item = overrides.get(str(Path(path)))
        if item is None:
            return value
        assert bind(path) == item['queue_item']
        assert value['job'] == item['job'] and value['priority'] == item['original_priority']
        return dict(value, priority=item['effective_priority'])
    return effective


def adapted():
    loop = previous.adapted()
    overrides = {r['queue_item']['path']: r for r in read(POLICY)['jobs']}
    result = injected(loop, read=reader(loop.__globals__['read'], overrides))
    assert result.__code__ is loop.__code__
    return result


def qualify():
    q = read(previous.QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(previous.__file__)
    rows = []
    for path in sorted((ROOT/'queue').glob('r16-*.json')):
        item = read(path); folder = ROOT/'jobs'/item['id']
        if item['priority'] < 90 or (folder/'receipt.json').exists() or (folder/'state.json').exists():
            continue
        assert bind(item['job']['path']) == item['job']; spec = read(item['job']['path'])
        assert not spec['gpu'] and not spec['is_fit'] and spec['seconds'] <= 600
        assert spec['threads'] <= 4 and spec['memory_gib'] <= 8
        contrast = '-contrast-' in item['id']
        rows.append(dict(queue_item=bind(path), job=item['job'], original_priority=item['priority'],
                         effective_priority=35 if contrast else 34, id=item['id']))
    assert rows and any('retrieval-contrast' in r['id'] for r in rows)
    immutable(POLICY, dict(status='registered', jobs=rows, source=bind(Path(__file__)),
        purpose='Finish every R16 diagnostic and paired contrast now that all 12 exact scores exist, so subsequent research uses FFR, density and uncertainty before bulk canonical projection consumes the remaining CPU slots.',
        all_R16_arms_and_prespecified_contrasts_retained=True, known_scores=12,
        result_dependent_arm_selection=False, no_numerical_or_resource_spec_changes=True,
        original_queue_files_preserved=True, no_running_jobs_preempted=True, registered_utc=now()))
    original = previous.adapted().__globals__['read']
    overlay = reader(original, {r['queue_item']['path']: r for r in rows})
    for r in rows:
        assert overlay(r['queue_item']['path']) == dict(original(r['queue_item']['path']), priority=r['effective_priority'])
    assert overlay(ROOT/'campaign.json') == original(ROOT/'campaign.json')
    # The earlier completed projection priority overlay remains identical.
    for r in read(previous.POLICY)['jobs']:
        assert overlay(r['queue_item']['path']) == original(r['queue_item']['path'])
    adapted()
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), previous=bind(previous.__file__),
        previous_qualification=bind(previous.QUAL), policy=bind(POLICY), checked_overrides=len(rows),
        original_108_projection_overrides_preserved=True, identical_controller_code_object=True,
        unchanged_resource_enforcement_gpu_drain_and_fit_cutoff=True, completed_utc=now()))
    print(json.dumps(dict(qualified=True, readouts=len(rows))))


def run():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    for key in ['previous', 'previous_qualification', 'policy']:
        assert bind(q[key]['path']) == q[key]
    injected(previous.run, adapted=adapted)()


if __name__ == '__main__':
    {'qualify': qualify, 'run': run}[sys.argv[1]]()
