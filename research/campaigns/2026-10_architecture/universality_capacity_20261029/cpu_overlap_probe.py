"""Brief reversible overlap diagnosis; watchdog prevents an orphaned pause."""
from .common import *
from .scheduler_v3 import alive,process,gpu_snapshot
import signal
import statistics
import subprocess
import sys
import time

REG=ROOT/'registrations/operations-density-overlap-probe-v1.json'
OUT=ROOT/'audits/density-overlap-probe-v1.json'


def watchdog(pid,start_ticks):
    time.sleep(45)
    identity=process(int(pid))
    if identity and identity['start_ticks']==int(start_ticks):os.kill(int(pid),signal.SIGCONT)


def run():
    gpu=process(815552);cpu=process(801435)
    assert gpu and cpu and alive(gpu) and alive(cpu)
    command=(Path('/proc')/str(cpu['pid'])/'cmdline').read_bytes()
    assert (MODULE+'.density').encode() in command
    path=ROOT/'jobs/11-fit-monet-coverage1000000-w1024-d2-s42/resources.jsonl'
    prior=[json.loads(line) for line in path.read_text().splitlines()[-20:]]
    baseline=statistics.mean(v['gpu']['utilization_pct'] for v in prior)
    immutable(REG,dict(status='registered',experiment_id='UC-B2-operations-density-overlap-v1',created_utc=now(),
        source=bind(__file__),gpu_process=gpu,cpu_process=cpu,baseline_resource_samples=prior,
        question='Is the concurrent owned CPU projection materially constraining the live GPU fit, after a CPU-affinity subset probe failed?',
        method='SIGSTOP only the owned density numerical process for32seconds while observing GPU utilization every4seconds, then unconditional SIGCONT. A separate45second PID/start-identity watchdog also resumes it. Neither deadline, numerical source, model state, role nor resource reservation changes. All occupancy stays charged.',
        scope='Temporal overlap evidence under the current external host workload, not randomized cause attribution. No repeated sweep; no other owner process is changed.',
        manual_cpu_seconds_bound=10,gpu_stage_seconds_extra=0))
    subprocess.Popen([PYTHON,'-m',MODULE+'.cpu_overlap_probe','watchdog',str(cpu['pid']),str(cpu['start_ticks'])],
                     cwd=REPO,start_new_session=True,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    observations=[]
    try:
        os.kill(cpu['pid'],signal.SIGSTOP)
        for _ in range(8):
            time.sleep(4);assert alive(gpu) and alive(cpu)
            observations.append(dict(utc=now(),**gpu_snapshot()))
    finally:
        if alive(cpu):os.kill(cpu['pid'],signal.SIGCONT)
    average=statistics.mean(v['utilization_pct'] for v in observations)
    immutable(OUT,dict(status='complete',registration=bind(REG),baseline_gpu_utilization_mean=baseline,
        paused_gpu_utilization_mean=average,observations=observations,projection_resumed=True,
        full_overlap_materially_constraining=average>=max(20,2*baseline),completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
