"""Close reviewed metadata/environment gaps without changing frozen adapters."""
from .durable_common import *


def prepare():
    old_specs=[ROOT/'specs'/f'A-cost-{kind}-{ds}-w{w}-v1.json' for ds in ['openalex','monet'] for w in [1024,2048] for kind in ['fit','archive']]
    old_specs += [ROOT/'specs'/f'A-cost-score-{ds}-v2.json' for ds in ['openalex','monet']]
    replaced=[];old_to_new={}
    for path in old_specs:
        s=read(path);new=s['id'].rsplit('-v',1)[0]+('-v3' if 'score' in s['id'] else '-v2');old_to_new[s['id']]=new
    for path in old_specs:
        s=read(path);previous=s['id'];assert not (ROOT/'jobs'/previous/'state.json').exists()
        assert not (ROOT/'queue'/('gpu' if s['gpu'] else 'cpu')/(previous+'.json')).exists()
        s['id']=old_to_new[previous];s['reservation_id']=s.get('reservation_id',previous)
        mode='score' if 'score' in previous else 'archive' if 'archive' in previous else 'fit'
        ds=previous.split('-')[3];width=previous.split('-')[4][1:] if mode!='score' else None
        sub=ROOT/'registrations'/('phase-a-cost-analysis-v1.json' if mode=='score' else 'phase-a-cost-fit-v1.json')
        s['subregistration']=bind(sub);extra=[sub,RUNTIME/'cost_dispatch.py',RUNTIME/'prepare_cost_boundaries.py',
            ROOT/'registrations/phase-a-targets-v1.json',ROOT/'registrations/phase-a-science-v1.json',ROOT/'registrations/phase-a-scorer-inventory-v1.json']
        s['sampler_environment']={'GROUPED_NEGATIVES':'0','ENDPOINT_REUSE':'0','PER_BATCH_EDGE_THRESHOLD':'400000000'}
        if mode=='score':
            inherited=[PREV/'data'/ds/name for name in ['evaluation-v1/complete.json','truth-clean-v1/complete.json','projections-n4000000-v1/complete.json']]
            extra.extend(inherited+[ROOT/'registrations/phase-a-cost-score-v1.json'])
            s['inherited_manifests']=[bind(p) for p in inherited]
        bindings={b['path']:b for b in s['sources']}
        for p in extra:bindings[str(p)]=bind(p)
        s['sources']=list(bindings.values())
        s['argv']=[PYTHON,'-m',MODULE+'.cost_dispatch',mode,ds]+([width] if width else [])
        for dep in s['dependencies']:
            for before,after in old_to_new.items():dep['path']=dep['path'].replace('/'+before+'/', '/'+after+'/')
        target=ROOT/'specs'/(s['id']+'.json');immutable(target,s);replaced.append(dict(old=bind(path),new=bind(target)))
    audit=ROOT/'audits/cost-spec-boundaries-v1.json'
    immutable(audit,dict(status='superseded_before_execution',created_utc=now(),numerical_attempts=0,replacements=replaced,
        reason='Independent review required executable bindings for cost subregistration JSON and inherited scorer complete manifests, plus explicit inherited-default sampler environment. Existing numerical adapters remain byte-identical; exact reserved costs unchanged.'))
    return audit


if __name__=='__main__':print(prepare())
