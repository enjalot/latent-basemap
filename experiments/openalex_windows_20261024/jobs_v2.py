"""Prepare immutable bounded job specifications; caller chooses dependencies."""
from .common import *
import subprocess

def spec(job_id, module, args=(), *, gpu=False, fit=False, seconds=600, threads=4,
         memory=12, disk=.1, outputs=()):
    value = dict(id=job_id, argv=[PYTHON,'-m',module,*map(str,args)], gpu=gpu,is_fit=fit,
        seconds=seconds,threads=threads,memory_gib=memory,disk_gib=disk,
        expected_outputs=list(map(str,outputs)))
    path = ROOT/'specs'/f'{job_id}.job.json'
    immutable(path,value)
    return path

def start(path):
    jp = read(path)
    log = ROOT/'jobs'/f"{jp['id']}.controller.log"
    with log.open('ab',buffering=0) as f:
        p = subprocess.Popen([PYTHON,'-m','experiments.openalex_windows_20261024.scheduler_v2','--spec',str(path)],
            cwd=REPO,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    return dict(pid=p.pid, job_id=jp['id'], controller_log=str(log))
