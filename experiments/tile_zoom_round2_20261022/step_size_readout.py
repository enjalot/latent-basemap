from .common import *
from .compare import comparison
from .step_size_screen import key
from .project import parent_key


def run():
    rows=[];costs=[];margins={'B15':-.0025,'B250':-.005,'B2000':-.005}
    for ds in ('openalex-denseon','monet-dino-pca768'):
        for geometry in ('parent','learned'):
            for label,rate in [('005',.005),('010',.01),('020',.02)]:
                model=key(ds,geometry,label);fit=read(ROOT/'fits'/model/'fit_receipt.json')
                costs.append(dict(dataset=ds,geometry=geometry,learning_rate=rate,steps=64,model=model,
                    insertion_seconds=sum(x['seconds'] for x in fit['insertion'].values()),
                    anchor_mean_precompute_seconds=fit['anchor_mean_precompute_seconds']))
                controls=[('original256',f'{ds}-262144-N2-r2_{geometry}_t256-s42',3),
                    ('anchor_centred64_lr0p05',f'{ds}-262144-N2-r2_warm_{geometry}_t64-s42',3),
                    ('anchor_mean0',f'{ds}-262144-N2-r2_{geometry}_t0-s42',3),
                    ('parent',parent_key(ds,262144),0)]
                for contrast,b,bz in controls:
                    c=comparison(ds,262144,'heldout-262144',model,3,b,bz)
                    c.update(geometry=geometry,learning_rate=rate,steps=64,contrast=contrast)
                    c['common_tolerance_passed']=all(c['budgets'][budget]['ci95'][0]>=limit for budget,limit in margins.items())
                    rows.append(c)
    choices=[]
    for rate in (.005,.01,.02):
        cases=[c for c in rows if c['learning_rate']==rate and c['contrast']=='original256'];assert len(cases)==4
        choices.append(dict(learning_rate=rate,passed=all(c['common_tolerance_passed'] for c in cases)))
    passing=[x['learning_rate'] for x in choices if x['passed']]
    write(ROOT/'reports/anchor-step-size-readout-v1.json',dict(status='complete',comparisons=rows,
        costs=costs,choices=choices,selected_learning_rate=min(passing) if passing else None,
        steps=64,common_tolerances=margins,registration=bind(ROOT/'registrations/anchor-step-size-v1.json'),
        qualification_and_matched_timing=bind(ROOT/'reports/anchor-step-size-qualification-v1.json'),
        inference='Outcome-motivated exposed-development screen. Common qualification is not a fresh-test result or evidence of2Mtransfer.',
        completed_utc=now(),protected_test_roles_opened=False))
    print('Common 64-step learning rate:',min(passing) if passing else None,flush=True)


if __name__=='__main__':run()
