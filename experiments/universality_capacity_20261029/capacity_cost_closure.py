"""Retire only proven-unreachable, unstarted MONET full-population stages."""
from .common import *
from . import capacity_full_corpus as study, capacity_dimension
from .scheduler_v3 import admission_lock, alive
import sys

REG = ROOT/'registrations/operations-monet-full-capacity-cost-closure-v1.json'
RECEIPT = study.folder('monet')/'unstarted-cost-closure-v1.json'


def run():
    parent = study.registry(); gate = study.folder('monet')/'projection-cost.json'
    decision = read(gate); assert decision['registration'] == bind(study.REG)
    assert decision['status'] == 'resource_limited' and decision['predicted_seconds'] > decision['bound_seconds']
    cost_receipt = ROOT/'jobs/35-capacity-full-cost-monet/receipt.json'
    assert read(cost_receipt)['status'] == 'complete'
    definitions = [v for v in parent['stages'] if v['dataset'] == 'monet' and v['action'] != 'cost']
    assert len(definitions) == 7
    with admission_lock(ROOT):
        rows = []; unavailable = {str(gate)}
        for d in definitions:
            p = ROOT/'queue'/(d['id']+'.json'); item = read(p); job = read(checked(item['spec']))
            assert job['id'] == d['id'] and job['registration'] == bind(study.REG)
            assert not (ROOT/'jobs'/job['id']/'receipt.json').exists()
            state = ROOT/'jobs'/job['id']/'state.json'
            if state.exists():
                v = read(state); assert not alive(v.get('child', {})) and v.get('status') != 'running'
            assert all(not Path(p).exists() for p in job['expected_outputs'])
            deps = item['dependencies']
            assert any(v['path'] in unavailable for v in deps), ('Not proven unreachable', job['id'])
            if d['action'] == 'project':
                assert dict(path=str(gate), status='admitted') in deps
            unavailable.update(job['expected_outputs'])
            dest = ROOT/'retired-queue'/p.name; assert not dest.exists()
            rows.append(dict(id=job['id'], queue=bind(p), spec=item['spec'], destination=str(dest),
                             outputs=job['expected_outputs'], seconds=job['seconds'], threads=job['threads']))
        before = capacity_dimension.forecast([])
        released = sum((v['seconds']+20)*(v['threads']+1) for v in rows)/3600
        immutable(REG, dict(status='registered', experiment_id='UC-B2-operations-monet-full-capacity-cost-closure-v1',
            created_utc=now(), campaign=bind(ROOT/'operational-contract-v2.json'), parent=bind(study.REG),
            sources=[bind(p) for p in (__file__, study.__file__, capacity_dimension.__file__)],
            cost_decision=bind(gate), cost_receipt=bind(cost_receipt), stages=rows,
            evidence='Immutable projection forecast28716.27seconds exceeds the original21600second bound. Neither full clean nor serving scoring can execute without that unadmitted projection, even though their individual score timing gates admitted them.',
            action='Move exactly seven unstarted queue entries into retained retirement history. Preserve their specs, source/cost identities and all completed outcomes. No running or completed job is stopped, no scientific artifact is deleted, no success receipt is fabricated.',
            scientific_disposition='Full-population MONET width/dimension comparison unresolved and resource-limited under this execution forecast. Completed1M/4M wide results and all smaller-model full-population profiles remain valid. No rejection of width,3D or universality.',
            forecast_before=before, released_unstarted_cpu_core_hours_bound=released,
            released_future_full_coordinate_gib_bound=1.1,
            storage_scope='Future never-materialized MONET full-coordinate reservation only; zero existing artifact bytes reclaimed. Any new full-population execution must add its storage and CPU bounds afresh.',
            stopping='No automatic projection retry or larger wall limit. A changed cost model or revised bound requires its own reviewed execution identity and complete deadline/resource forecast.'))
        for row in rows:
            p = checked(row['queue']); os.replace(p, row['destination'])
            assert bind(row['destination'])['sha256'] == row['queue']['sha256']
        immutable(ROOT/'accounting/monet-full-capacity-cost-closure-v1.json', dict(id='monet-full-capacity-cost-closure-v1',
            category='preparation', card='U0', cpu_seconds=10, gpu_stage_seconds=0,
            scope='Conservative bounded metadata/source/dependency review and queue retirement allowance.', created_utc=now()))
        after = capacity_dimension.forecast([])
        immutable(RECEIPT, dict(status='unresolved_resource_limited', registration=bind(REG), completed_utc=now(),
            scientific_registration=bind(study.REG), cost_decision=bind(gate), retired_unstarted_jobs=[v['id'] for v in rows],
            retained_queue_entries=[bind(v['destination']) for v in rows], released_cpu_core_hours_bound=released,
            physical_artifact_bytes_reclaimed=0, future_full_coordinate_gib_bound_released=1.1,
            all_seven_jobs_unstarted_and_transitively_unreachable=True, forecast_after=after,
            interpretation='Cost closure, not scientific rejection. Original projection gate remains failed; score gates alone cannot substitute missing coordinates.'))
    print(json.dumps(read(RECEIPT), indent=2))


if __name__ == '__main__': globals()[sys.argv[1]]()
