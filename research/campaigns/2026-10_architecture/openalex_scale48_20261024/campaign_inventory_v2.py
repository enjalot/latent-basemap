"""Add effective hard phase caps and current live processes to the inventory."""
from .common import *
from . import campaign_inventory as original
from .memory_phases import memory_limit
from .scheduler import alive
from contextlib import redirect_stdout
import io
import time


def run():
    with redirect_stdout(io.StringIO()):
        original.run()
    baseline = read(ROOT/'reports/campaign-inventory-latest.json')['inventory']
    result = read(baseline['path']); active = []
    for p in (ROOT/'jobs').glob('*/state.json'):
        state = read(p)
        if state['status'] != 'running' or not (alive(state.get('controller', {})) or alive(state.get('child', {}))):
            continue
        phase = ROOT/'memory-phases'/(state['id']+'.json')
        active.append(dict(id=state['id'], started_utc=state['started_utc'],
            elapsed_seconds=time.time()-datetime.fromisoformat(state['started_utc']).timestamp(),
            threads=state['spec']['threads'], gpu=state['spec']['gpu'],
            original_memory_gib=state['spec']['memory_gib'], effective_hard_memory_gib=memory_limit(state),
            memory_phase=bind(phase) if phase.exists() else None))
    result['active_jobs'] = sorted(active, key=lambda r: r['started_utc'])
    result['active_admission'] = dict(effective_hard_memory_gib=sum(r['effective_hard_memory_gib'] for r in active),
        threads=sum(r['threads'] for r in active), gpu_jobs=sum(r['gpu'] for r in active))
    result['completed_and_active_gpu_stage_hours'] = result['measured_completed_cost']['gpu_stage_hours']+sum(
        r['elapsed_seconds']/3600 for r in active if r['gpu'])
    result['original_inventory'] = baseline
    result['source'] = bind(Path(__file__))
    result['note'] += ' Active reservations use the scheduler-verified hard phase cap, and live processes are checked independently of the queue polling interval.'
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    p = ROOT/'reports/campaign-inventories-v2'/(tag+'.json'); immutable(p, result)
    write(ROOT/'reports/campaign-inventory-v2-latest.json', dict(inventory=bind(p), observed_utc=result['observed_utc']))
    summary = dict(path=str(p), benchmarks=result['benchmark_totals'],
        active=[{k: r[k] for k in ['id', 'elapsed_seconds', 'effective_hard_memory_gib', 'gpu']} for r in result['active_jobs']],
        active_admission=result['active_admission'], cost=result['measured_completed_cost'],
        completed_and_active_gpu_stage_hours=result['completed_and_active_gpu_stage_hours'], resources=result['resources'])
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == '__main__':
    run()
