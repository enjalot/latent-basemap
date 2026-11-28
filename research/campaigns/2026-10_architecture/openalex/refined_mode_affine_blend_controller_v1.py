"""External lifetime/resource bound for the frozen CPU-only blend worker."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback
from datetime import datetime,timezone

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'refined-mode-affine-blend-v1'
CODE=C/'refined-mode-affine-blend-code-v1'
child=None


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(name,value):
    p=S/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)


def now():
    return datetime.now(timezone.utc).isoformat()


def stop(*unused):
    if child is not None and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=10)
        except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)


def run():
    global child
    decision=json.loads((S/'decision.json').read_text())
    assert decision['status']=='admit_fixed_six_candidate_CPU_blend'
    assert decision['controller_sha256']==digest(__file__)
    assert decision['contract_sha256']==digest(S/'contract.json')
    assert decision['manifest_sha256']==digest(CODE/'manifest.json')
    started=time.monotonic();deadline=min(time.time()+900,1792283067)
    peak=0;minimum_available=minimum_disk=float('inf')
    with (S/'worker.log').open('x') as log:
        child=subprocess.Popen(['/home/enjalot/code/latent-basemap/.venv/bin/python','-u',str(CODE/'run.py')],
            stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
            OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',NUMEXPR_NUM_THREADS='4'))
        write('worker-launch.json',{'pid':child.pid,'start_ticks':Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19],
            'utc':now(),'deadline_timestamp':deadline})
        while child.poll() is None:
            try:lines=Path(f'/proc/{child.pid}/status').read_text().splitlines()
            except FileNotFoundError:break
            rss=max([int(l.split()[1])*1024 for l in lines if l.startswith(('VmRSS:','VmHWM:'))] or [0])
            available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
            free=shutil.disk_usage(C).free
            peak=max(peak,rss);minimum_available=min(minimum_available,available);minimum_disk=min(minimum_disk,free)
            write('resource-observation.json',{'utc':now(),'peak_RSS_bytes':peak,'minimum_available_host_bytes':minimum_available,
                'minimum_free_disk_bytes':minimum_disk,'deadline_timestamp':deadline})
            assert rss<=8*2**30 and available>=16*2**30 and free>=150*2**30 and time.time()<deadline
            time.sleep(2)
        child.wait(timeout=10)
    assert child.returncode==0 and json.loads((S/'terminal.json').read_text())['status']=='complete'
    write('resource-complete.json',{'status':'complete','utc':now(),'worker_exited':True,'worker_exit_code':child.returncode,
        'seconds':time.monotonic()-started,'peak_RSS_bytes':peak,'minimum_available_host_bytes':minimum_available,
        'minimum_free_disk_bytes':minimum_disk,'terminal_sha256':digest(S/'terminal.json')})


if __name__=='__main__':
    def interrupt(*unused):
        raise InterruptedError('Own blend controller interrupted')
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:run()
    except BaseException:
        stop()
        write('controller-error.json',{'utc':now(),'traceback':traceback.format_exc(),'partial_outputs_retained':True})
        raise
