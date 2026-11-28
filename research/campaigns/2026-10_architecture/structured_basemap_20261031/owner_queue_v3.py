"""Queue external GPU occupancy as a resource wait, while CPU work continues."""
import subprocess
import sys
from . import owner_queue_v2 as base

original_admit=base.admit


def admit(spec):
    original_admit(spec)
    if spec['gpu']:
        result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True,timeout=10)
        if result.returncode:raise BlockingIOError('GPU occupancy query unavailable: '+result.stderr.strip())
        if result.stdout.strip():raise BlockingIOError('External GPU occupancy; preserve queued fit: '+result.stdout.strip())


base.admit=admit

if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='controller':base.controller()
    elif len(sys.argv)==3 and sys.argv[1]=='run':base.supervise(sys.argv[2])
    else:raise ValueError('Expected controller or run SPEC')
