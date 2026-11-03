"""Retry only resource-admission refusals; never bypass locks or clear contexts."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time
from gpu import GpuLease
from common import disk_guard

class WaitingGpuLease:
    def __init__(self,job,root,deadline,log):
        self.job,self.root,self.deadline,self.log=job,root,deadline,Path(log)
        self.lease=None

    def __enter__(self):
        while True:
            if time.time()>=self.deadline:raise TimeoutError('GPU admission deadline')
            disk_guard(self.root)
            lease=GpuLease(self.job,self.root)
            try:
                result=lease.__enter__()
            except (RuntimeError,BlockingIOError) as error:
                retry=isinstance(error,BlockingIOError) or any(str(error).startswith(prefix) for prefix in [
                    'GPU has another compute process despite free locks',
                    'Another live GPU coordination claim:', 'Another pending GPU reservation:'])
                if not retry:raise
                processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
                with self.log.open('a') as f:
                    f.write(json.dumps({'observed_utc':datetime.now(timezone.utc).isoformat(),'job':self.job,
                        'admission_refusal':repr(error),'compute_processes':processes,'GPU_claimed':False})+'\n')
                time.sleep(5)
                continue
            self.lease=lease
            return result

    def __exit__(self,*args):
        return self.lease.__exit__(*args)
