"""Monitor and reap only this study's own qualification or production worker."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'partial-dose-extension-v1';CODE=C/'partial-dose-extension-code-v1'
PY=C/'tsne-env/bin/python'
def now():return datetime.now(timezone.utc).isoformat()
def write(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def observe(pid):
    stat=Path(f'/proc/{pid}/stat').read_text();parts=stat[stat.rfind(')')+2:].split()
    return {'state':parts[0],'start_ticks':parts[19],'RSS_bytes':int(parts[21])*os.sysconf('SC_PAGE_SIZE')}

def run():
    mode=sys.argv[1];assert mode in ['qualification','production']
    started=time.monotonic();cutoff=datetime.fromisoformat('2026-10-18T00:24:27+00:00').timestamp()
    deadline=min(cutoff,time.time()+1200) if mode=='qualification' else cutoff
    commands=[['qualify.py','first'],['qualify.py','second']] if mode=='qualification' else [['run.py']]
    peak=0;minimum_free=shutil.disk_usage(C).free;minimum_host=2**63;workers=[]
    for argv in commands:
        with (S/f'{mode}-{argv[-1]}.log').open('x') as log:
            child=subprocess.Popen([str(PY),str(CODE/argv[0]),*argv[1:]],stdout=log,stderr=subprocess.STDOUT,
                cwd=str(CODE),start_new_session=True)
            record={'pid':child.pid,**observe(child.pid),'argv':argv,'utc':now()};workers.append(record)
            write(S/f'{mode}-launch.json',{'utc':now(),'controller_pid':os.getpid(),
                'controller_start_ticks':observe(os.getpid())['start_ticks'],'workers':workers})
            reason=None
            while child.poll() is None:
                try:obs=observe(child.pid);peak=max(peak,obs['RSS_bytes'])
                except FileNotFoundError:continue
                free=shutil.disk_usage(C).free
                host=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                              if x.startswith('MemAvailable:')))*1024
                minimum_free=min(minimum_free,free);minimum_host=min(minimum_host,host)
                if time.time()>=deadline:reason='deadline'
                elif mode=='production' and not (S/'fit-complete.json').exists() and time.time()>=1792281867:reason='fit deadline'
                elif free<150*2**30:reason='disk floor'
                elif host<16*2**30:reason='host floor'
                elif obs['RSS_bytes']>12*2**30:reason='worker RSS cap'
                write(S/f'{mode}-resource-observation.json',{'utc':now(),'pid':child.pid,'state':obs,
                    'peak_RSS_bytes':peak,'minimum_free_disk_bytes':minimum_free,
                    'minimum_available_host_bytes':minimum_host,'seconds':time.monotonic()-started})
                if reason:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=20)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                    break
                time.sleep(2)
            record.update({'returncode':child.wait(),'stop_reason':reason,'exited_utc':now()})
            if record['returncode']!=0 or reason:break
    passed=len(workers)==len(commands) and all(w.get('returncode')==0 and not w.get('stop_reason') for w in workers)
    write(S/f'{mode}-terminal.json',{'status':'complete' if passed else 'incomplete','utc':now(),
        'workers':workers,'seconds':time.monotonic()-started,'peak_RSS_bytes':peak,
        'minimum_free_disk_bytes':minimum_free,'minimum_available_host_bytes':minimum_host,
        'all_started_workers_reaped':True,'final_test_queries_used':False,'GPU_used':False})
    if not passed:raise SystemExit(1)

if __name__=='__main__':
    try:run()
    except BaseException:
        write(S/f'{sys.argv[1]}-controller-exit.json',{'utc':now(),'traceback':traceback.format_exc()})
        raise
