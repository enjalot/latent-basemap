"""One bounded live CPU-placement diagnostic within an existing reservation."""
from .common import *
from .scheduler_v3 import alive,process,gpu_snapshot
import statistics
import time
import sys

REG=ROOT/'registrations/operations-live-affinity-probe-v1.json'
OUT=ROOT/'audits/live-affinity-probe-v1.json'
JOB='11-fit-monet-coverage1000000-w1024-d2-s42'


def run():
    folder=ROOT/'jobs'/JOB;state=read(folder/'state.json')
    pid=815552;identity=process(pid)
    assert identity and alive(identity) and state['status']=='running'
    assert MODULE+'.fits' in (Path('/proc')/str(pid)/'cmdline').read_bytes().replace(b'\0',b' ').decode()
    assert set(state['cpu_affinity'])=={0,1,2,3}
    before={str(p.name):sorted(os.sched_getaffinity(int(p.name))) for p in (Path('/proc')/str(pid)/'task').iterdir()}
    assert all(set(v)<=set(state['cpu_affinity']) for v in before.values())
    samples=[json.loads(line) for line in (folder/'resources.jsonl').read_text().splitlines()[-30:]]
    baseline=statistics.mean(v['gpu']['utilization_pct'] for v in samples)
    immutable(REG,dict(status='registered',experiment_id='UC-B2-operations-cpu-affinity-v1',created_utc=now(),
        source=bind(__file__),job=JOB,process=identity,original_affinities=before,reserved_cpus=state['cpu_affinity'],
        tested_subset=[0,1],baseline_gpu_utilization=baseline,baseline_resource_samples=samples,
        question='Does restricting this live GPU job to two less-busy members of its already reserved four-core mask improve submission throughput?',
        intervention='Set all existing job threads to CPU0,1; descendants inherit that mask. Keep the4-thread numerical pool, all models/data/RNGs, original4800second timeout and existing resource accounting unchanged. No other process is changed.',
        stopping='120seconds of observations. Retain subset only when mean GPU utilization is at least20percent and at least twice the preceding30resource-sample mean; otherwise restore0-3. Exit/error restores0-3. This is a temporal operational comparison, not randomized causality or a scientific quality gate.',
        cpu_seconds_manual_bound=10,gpu_stage_seconds_extra=0))
    changed=False;retained=False;observed=[]
    try:
        for task in (Path('/proc')/str(pid)/'task').iterdir():
            try:os.sched_setaffinity(int(task.name),{0,1})
            except ProcessLookupError:pass
        changed=True
        for _ in range(30):
            time.sleep(4)
            assert alive(identity),'Original numerical process ended during observation'
            observed.append(dict(utc=now(),**gpu_snapshot()))
        average=statistics.mean(v['utilization_pct'] for v in observed)
        retained=average>=max(20,2*baseline)
        immutable(OUT,dict(status='complete',registration=bind(REG),job=JOB,process=identity,
            before_gpu_utilization_mean=baseline,after_gpu_utilization_mean=average,observations=observed,
            retained_subset=retained,final_mask=[0,1] if retained else [0,1,2,3],
            numeric_recipe_changed=False,reserved_mask_unchanged=[0,1,2,3],completed_utc=now(),
            interpretation='Temporal runtime evidence; all ongoing work and occupancy remain charged to the original numerical job. No chart/model quality outcome was used.'))
    finally:
        if changed and not retained and alive(identity):
            for task in (Path('/proc')/str(pid)/'task').iterdir():
                try:os.sched_setaffinity(int(task.name),{0,1,2,3})
                except ProcessLookupError:pass


if __name__=='__main__':run()
