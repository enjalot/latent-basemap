"""Frozen native references for interpretation; no new fitted model."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
from . import panels
import numpy as np
import sys,time
REG=ROOT/'registrations/native-profile-v1.json'

def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-native-profile-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),evaluation=bind(panels.__file__),purpose='Score frozen native coordinates once onallfour shared panels, so gains against trained native controls cannot be mistaken for gains against the incumbent. No fit, new selection or changedgate.',forecast=dict(cpu_wall_each=300,threads=2,host_gib=10,new_disk_gib=.04),scope='Publicdevelopment and historicalfit panels; source-specific/native model arithmetic parity alreadyaudited.'))
    for ds in DATASETS:
        enqueue(spec('02b-native-score-'+ds,MODULE+'.baseline_scores',['run',ds],threads=2,memory=10,seconds=300,disk=.012,outputs=[ROOT/'scores'/f'native-{ds}.json'],card='shared',experiment='BDS-R2-native-profile-v1',registration=REG,sources=[__file__,panels.__file__,Path(__file__).with_name('common.py')]),[dict(path=str(ROOT/'data'/ds/'panels.json'),status='complete')])

def run(ds):
    from threadpoolctl import threadpool_limits
    started=time.monotonic();folder=ROOT/'data'/ds;a=read(folder/'audit.json');n=read(folder/'native.json');base={r:np.load(checked(b)) for r,b in n['maps'].items()};raw={r:np.asarray(np.load(checked(v['raw'])),np.float32) for r,v in a['artifacts'].items()};dest=ROOT/'scores'/f'native-{ds}';dest.mkdir(exist_ok=True);results={}
    with threadpool_limits(limits=2):
        for name in read(folder/'panels.json')['panels']:
            e,t=panels.load_panel(ds,name);qr,rr=e['query_role'],e['reference_role'];qp=t['query_positions'];results[name]=panels.profile(base[qr][qp],base[rr],t['query_ids'],t['reference_ids'],t,t['query_groups'],dest/(name+'.npz'),baseq=base[qr][qp],baser=base[rr],qraw=raw[qr][qp],rraw=raw[rr])
    immutable(ROOT/'scores'/f'native-{ds}.json',dict(status='complete',experiment_id='BDS-R2-native-profile-v1',registration=bind(REG),panels=results,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
