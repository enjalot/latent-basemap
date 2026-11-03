"""Preserve v2 job/cost inventory and report physical storage separately."""
from .common import *
from . import campaign_inventory_v2 as previous
from .physical_storage import allocation, QUAL
from contextlib import redirect_stdout
import io


def run():
    assert read(QUAL)['status']=='passed'
    with redirect_stdout(io.StringIO()): previous.run()
    baseline=read(ROOT/'reports/campaign-inventory-v2-latest.json')['inventory']
    assert bind(baseline['path'])==baseline
    result=read(baseline['path']);physical=allocation(ROOT)
    result['resources']=dict(result['resources'],
        campaign_allocated_gib=physical['unique_allocated_bytes']/1024**3,
        campaign_per_path_allocated_gib=physical['per_path_allocated_bytes']/1024**3,
        shared_inode_savings_gib=(physical['per_path_allocated_bytes']-physical['unique_allocated_bytes'])/1024**3)
    result.update(original_inventory_v2=baseline,storage_accounting=physical,
        storage_qualification=bind(QUAL),source=bind(Path(__file__)))
    result['note']+=' Allocated campaign files count each (device,inode) once; per-path allocation is retained separately. Filesystem free-space remains independently measured.'
    tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    path=ROOT/'reports/campaign-inventories-v3'/(tag+'.json');immutable(path,result)
    write(ROOT/'reports/campaign-inventory-v3-latest.json',dict(inventory=bind(path),observed_utc=result['observed_utc']))
    print(json.dumps(dict(path=str(path),benchmarks=result['benchmark_totals'],
        active=[{key:row[key] for key in ['id','elapsed_seconds','effective_hard_memory_gib','gpu']} for row in result['active_jobs']],
        active_admission=result['active_admission'],cost=result['measured_completed_cost'],
        completed_and_active_gpu_stage_hours=result['completed_and_active_gpu_stage_hours'],resources=result['resources'])))


if __name__=='__main__':run()
