from .common import *
from .compare import comparison
from .project import parent_key
from .readout import retained,benefit
import sys


def run(case_id):
    reg=read(ROOT/'registrations/conditional-followups-v1.json');c=next(c for c in reg['cases'] if c['id']==case_id)
    ds,n,v,seed,d=c['dataset'],c['n'],c['variant'],c['seed'],c['dimension']
    k=f'{ds}-{n}-N{d}-r2_{v}-s{seed}';z=6 if v=='adaptive' else int(v[-1]) if v.startswith('uniform') else 3
    panels=['projection-8000000','mixed-10000000','heldout-1000000'] if n==2000000 else ['heldout-262144'];comparisons=[]
    controls=[('parent',parent_key(ds,n,d),0)]
    if case_id=='openalex-voxel-insertion':controls.append(('2d_insertion',f'{ds}-{n}-N2-r2_parentinsertion-s42',3))
    elif case_id=='selected-hierarchy-2m':controls.extend([('matched_fine',f'{ds}-{n}-N2-r2_uniform3-s42',3),('insertion',f'{ds}-{n}-N2-r2_parentinsertion-s42',3)])
    else:
        controls.append(('seed42',f'{ds}-{n}-N2-r2_{v}-s42',z))
        if n==2000000:controls.append(('insertion',f'{ds}-{n}-N2-r2_parentinsertion-s42',3))
        else:
            dose=read(ROOT/'reports/insertion-dose-readout-v1.json')['selected_steps'];controls.append(('prior_fine',f'{ds}-{n}-N2-r2_learned_t{dose}-s42',3))
    for panel in panels:
        for label,b,bz in controls:
            row=comparison(ds,n,panel,k,z,b,bz);row['contrast']=label;comparisons.append(row)
    primary_control='parent' if case_id=='openalex-voxel-insertion' else 'matched_fine' if case_id=='selected-hierarchy-2m' else 'insertion' if n==2000000 else 'prior_fine'
    primary=next(x for x in comparisons if x['panel']==panels[0] and x['contrast']==primary_control)
    guards=[x for x in comparisons if x['contrast']==primary_control and x['panel'] in panels[:2]]
    decision=dict(primary_control=primary_control,benefit_passed=benefit(primary,.005 if n==2000000 else .01),retention_passed=all(retained(x) for x in guards))
    decision['passed']=decision['benefit_passed'] and decision['retention_passed']
    write(ROOT/'reports'/f'conditional-{case_id}-v1.json',dict(status='complete',case=c,comparisons=comparisons,decision=decision,
        selection=bind(ROOT/'registrations/conditional-followups-v1.json'),limits='Conditional development follow-up; optimization seed repeat retains fixed parent seed and fixed insertion draws.',completed_utc=now()))
    print('Conditional readout',case_id,decision,flush=True)

if __name__=='__main__':run(sys.argv[1])
