from .common import *
from .compare import comparison
from .warm_screen import key
from .project import parent_key


def run():
    rows=[];costs=[];margins={'B15':-.0025,'B250':-.005,'B2000':-.005}
    for ds in ('openalex-denseon','monet-dino-pca768'):
        for geometry in ('parent','learned'):
            for steps in (16,64,256):
                model=key(ds,geometry,steps);fit=read(ROOT/'fits'/model/'fit_receipt.json')
                costs.append(dict(dataset=ds,geometry=geometry,steps=steps,insertion_seconds=sum(x['seconds'] for x in fit['insertion'].values()),
                    anchor_mean_precompute_seconds=fit['anchor_mean_precompute_seconds']))
                controls=[('original256',f'{ds}-262144-N2-r2_{geometry}_t256-s42',3),('parent',parent_key(ds,262144),0)]
                if steps!=256:controls.append(('anchor_centred256',key(ds,geometry,256),3))
                for label,b,bz in controls:
                    c=comparison(ds,262144,'heldout-262144',model,3,b,bz);c.update(steps=steps,geometry=geometry,contrast=label)
                    c['common_tolerance_passed']=all(c['budgets'][budget]['ci95'][0]>=limit for budget,limit in margins.items());rows.append(c)
    choices=[]
    for steps in (16,64):
        cases=[c for c in rows if c['steps']==steps and c['contrast']=='original256'];assert len(cases)==4
        choices.append(dict(steps=steps,passed=all(c['common_tolerance_passed'] for c in cases)))
    passing=[x['steps'] for x in choices if x['passed']]
    write(ROOT/'reports/anchor-centred-readout-v1.json',dict(status='complete',comparisons=rows,costs=costs,choices=choices,
        selected_steps=min(passing) if passing else None,common_tolerances=margins,
        qualification='Qualitytolerances acrossbothdatasets/geometries;2Madmissionseparate;actualcostcomparisonsmustaccountforgraphreplay.',
        registration=bind(ROOT/'registrations/anchor-centred-insertion-v1.json'),completed_utc=now()))
    print('Anchor-centred selection',min(passing) if passing else None,flush=True)

if __name__=='__main__':run()
