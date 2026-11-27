"""Reclaim completed checkpoint storage before the next large fit reservation."""
from .common import *
from .jobs import enqueue
from .scheduler_v3 import admission_lock,alive
import sys

REG=ROOT/'registrations/operations-checkpoint-archive-order-v1.json'


def apply():
    assert not REG.exists()
    archive_ids=['20-archive-openalex-A4000000-w1024-d3-s42-storage-v2',
                 '20-archive-monet-coverage1000000-w1024-d2-s42-resume-v2-graph-v1-reader-v2']
    entries={}
    for p in (ROOT/'queue').glob('*.json'):
        item=read(p);s=read(checked(item['spec']));entries[s['id']]=dict(path=p,item=item,spec=s)
    # The current MONET continuation must finish untouched. Gate only unstarted
    # large fits; independent small GPU projections and chart graphs stay free.
    fits=[]
    for name,e in entries.items():
        s=e['spec'];folder=ROOT/'jobs'/name
        if not (s['is_fit'] and s['gpu'] and s['disk_gib']>=.5):continue
        if (folder/'receipt.json').exists():continue
        state=read(folder/'state.json') if (folder/'state.json').exists() else {}
        if state.get('status')=='running' and (alive(state.get('controller',{})) or alive(state.get('child',{}))):continue
        fits.append(name)
    assert set(fits)=={'11-fit-openalex-coverage1000000-w1024-d2-s42-resume-v2-enrollment-v2',
                       '13-fit-openalex-A1000000-w1024-d2-s42-window500k',
                       '13-fit-monet-A1000000-w1024-d2-s42-window500k'}
    mapping={name:'05-'+name[3:]+'-order-v1' for name in archive_ids}
    mapping.update({name:name+'-archive-order-v1' for name in fits})
    receipt_map={str(ROOT/'jobs'/old/'receipt.json'):str(ROOT/'jobs'/new/'receipt.json') for old,new in mapping.items()}
    # Rewire only successful-fit consumers; never rewrite live review jobs or
    # historical failed dependencies. Propagate renamed receipt dependencies.
    while True:
        more=[]
        for name,e in entries.items():
            if name in mapping:continue
            if any(d.get('status')=='complete' and d['path'] in receipt_map for d in e['item']['dependencies']):more.append(name)
        if not more:break
        for name in more:
            mapping[name]=name+'-archive-order-v1'
            receipt_map[str(ROOT/'jobs'/name/'receipt.json')]=str(ROOT/'jobs'/mapping[name]/'receipt.json')
    guards=[dict(path=entries[name]['spec']['expected_outputs'][0],status='complete') for name in archive_ids]
    for name in archive_ids:
        s=entries[name]['spec'];assert s['budget_category']=='preparation' and not s['gpu']
    with admission_lock(ROOT):
        for name in mapping:
            folder=ROOT/'jobs'/name
            assert not (folder/'receipt.json').exists(),('terminal consumer',name)
            if (folder/'state.json').exists():
                state=read(folder/'state.json')
                assert state.get('status')=='deferred' or not (alive(state.get('controller',{})) or alive(state.get('child',{}))),name
        immutable(REG,dict(status='registered',experiment_id='UC-B2-checkpoint-archive-order-v1',created_utc=now(),
            campaign=bind(ROOT/'operational-contract-v2.json'),source=bind(__file__),
            rationale='Repeated full active disk reservations overlap materialized rolling checkpoints. Actual allocation around5.3GiB plus the0.9GiB active bound temporarily defers even tiny CPU stages. Completed nativeOpenAlex raw checkpoint archival is ready but competes with later GPU fits. Enforce its existing lossless archival and currentMONETcoverage archival before the next three large fits; schedule these preparation jobs first.',
            numerical_invariants='All argv, numerical source bindings, outputs, CPU/RAM/disk/time bounds and scientific recipes unchanged. No active job interrupted. Original queue/spec identities and costs retained. No materialized-disk credit or relaxed cap/floor introduced.',
            affected=[dict(old_id=name,new_id=new,original_spec=bind(entries[name]['item']['spec']['path'])) for name,new in mapping.items()],
            archive_guards=guards,large_fit_ids=fits,
            scope='Only nextlargefit admission depends on actual archive completion. SmallGPU projection/seam/graph stages and CPU scoring remain independently admissible. This can require a short GPUgap for necessary storage reclamation.',
            resources='Same enrolled full bounds; no new numerical attempt. Preparation/accounting work separately charged. A failed archive requires review, not deleting unverified artifacts or bypassing a guard.'))
        for name,new in mapping.items():
            e=entries[name];s=e['spec'];deps=[]
            for d in e['item']['dependencies']:
                v=dict(d)
                if v.get('status')=='complete' and v['path'] in receipt_map:v['path']=receipt_map[v['path']]
                deps.append(v)
            if name in fits:deps.extend(guards)
            os.replace(e['path'],ROOT/'retired-queue'/e['path'].name)
            updated=dict(s,id=new,registration=bind(REG),experiment_id='UC-B2-checkpoint-archive-order-v1')
            enqueue(updated,deps)
    print(json.dumps(dict(registration=str(REG),renamed=len(mapping),large_fit_ids=fits),indent=2))


if __name__=='__main__':apply()
