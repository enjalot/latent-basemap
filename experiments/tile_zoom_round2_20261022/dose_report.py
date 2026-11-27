"""Choose one insertion schedule by the frozen paired quality tolerance."""
from .common import *
from .screen import key
from .compare import comparison
from .project import parent_key


def run():
    reg=read(ROOT/'registrations/experiment-v1.json');rows=[];parents=[];costs=[]
    margins={'B15':-.0025,'B250':-.005,'B2000':-.005}
    for ds in reg['datasets']:
        for geometry in ('parent','learned'):
            baseline=key(ds,geometry,256)
            for steps in (0,16,64,256):
                model=key(ds,geometry,steps);f=read(ROOT/'fits'/model/'fit_receipt.json')
                costs.append(dict(model=model,steps=steps,geometry=geometry,dataset=ds,
                    insertion_seconds=sum(v['seconds'] for v in f['insertion'].values()),
                    cache_preparation_seconds=f['cache_preparation_seconds']))
                parents.append(comparison(ds,262144,'heldout-262144',model,3,parent_key(ds,262144),0))
                if steps!=256:
                    c=comparison(ds,262144,'heldout-262144',model,3,baseline,3)
                    c['steps']=steps;c['geometry']=geometry
                    c['dose_tolerance_passed']=all(c['budgets'][b]['ci95'][0]>=m for b,m in margins.items())
                    rows.append(c)
    choices=[dict(steps=s,passes=all(v['dose_tolerance_passed'] for v in rows if v['steps']==s)) for s in (0,16,64)]
    passing=[c['steps'] for c in choices if c['passes']]
    selected=min(passing) if passing else 256
    out=ROOT/'reports/insertion-dose-readout-v1.json';assert not out.exists()
    write(out,dict(status='complete',selected_steps=selected,common_across_conditions_and_geometry=True,
        dose_tolerances=margins,choices=choices,parent_comparisons=parents,dose_comparisons=rows,
        costs=costs,registration=bind(ROOT/'registrations/experiment-v1.json'),completed_utc=now()))
    print('Selected common insertion steps',selected,flush=True)

if __name__=='__main__':run()
