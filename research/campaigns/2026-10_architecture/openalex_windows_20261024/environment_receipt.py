"""Record software and hardware identities without importing GPU runtimes."""
from .common import *
import platform
import subprocess
import importlib.metadata


def distributions():
    result={}
    for d in importlib.metadata.distributions():
        name=d.metadata.get('Name')
        if name:result[name]=d.version
    return dict(sorted(result.items(),key=lambda v:v[0].lower()))


def run():
    code="import sys,json,importlib.metadata as m;print(json.dumps({'python':sys.version,'distributions':{d.metadata['Name']:d.version for d in m.distributions() if d.metadata.get('Name')}}))"
    old='/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
    alt=json.loads(subprocess.check_output([old,'-c',code],text=True))
    import sys
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    write(ROOT/'reports/environment-receipt-v1.json',dict(status='complete',captured_utc=now(),
        primary=dict(interpreter=sys.executable,python=sys.version,distributions=distributions()),
        tsne=dict(interpreter=old,**alt),platform=platform.platform(),machine=platform.machine(),
        gpu=gpu,repo_head=head,code_identity='Uncommitted and untracked Python sources are retained per job in content-addressed snapshots; HEAD alone is not the execution identity.',
        source=bind(Path(__file__)),campaign=bind(ROOT/'campaign.json')))
    print('ENVIRONMENT RECEIPT COMPLETE',flush=True)

if __name__=='__main__':run()
