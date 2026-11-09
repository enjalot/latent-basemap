"""Cost-only training forecasts from completed, fully retained probe fits."""
from pathlib import Path
import math
from .io import read,write,bind


def probe_cost(root,dataset,arm):
    root=Path(root);path=root/'models'/dataset/arm/'fit.json';fit=read(path)
    end=fit['updates'];start=end-8192;trace={v['updates']:v for v in fit['trace']}
    steady=(trace[end]['elapsed_seconds']-trace[start]['elapsed_seconds'])/8192
    receipts=[read(p) for p in (root/'receipts').glob('*.json')]
    receipt=next(r for r in receipts if r['exit_code']==0 and r['spec']['operation']=='fit' and r['spec']['dataset']==dataset and r['spec']['arm']==arm)
    overhead=max(0.,receipt['gpu_stage_seconds']-fit['optimizer_and_checkpoint_seconds'])+fit['calibration_seconds']
    return dict(dataset=dataset,arm=arm,fit=bind(path),steady_seconds_per_update=steady,fixed_seconds=overhead,observed_stage_seconds=receipt['gpu_stage_seconds'])


def main_horizon(root,profiles,stage_paid,consumer_reserve=1800,followup_reserve=5400):
    costs=[probe_cost(root,p['dataset'],p['arm']) for p in profiles]
    candidates=[]
    allowance=min(10800,27000-stage_paid-consumer_reserve-followup_reserve)
    rate=1.2*sum(c['steady_seconds_per_update'] for c in costs)
    fixed=1.2*sum(c['fixed_seconds'] for c in costs)
    maximum=max(0,math.floor((allowance-fixed)/rate)//32768*32768)
    for updates in range(65536,maximum+1,32768):
        forecast=1.2*sum(c['steady_seconds_per_update']*updates+c['fixed_seconds'] for c in costs)
        if forecast<=10800 and stage_paid+forecast+consumer_reserve+followup_reserve<=27000:
            candidates.append(dict(updates=updates,forecast_fit_stage_seconds=forecast))
    return dict(costs=costs,candidates=candidates,selected=candidates[-1] if candidates else None,stage_paid=stage_paid,consumer_reserve=consumer_reserve,followup_reserve=followup_reserve,scope='Cost-only common horizon,20% margin,3h main fit allowance,7.5h planning ceiling; scientific admission is external.')


def cost_report(root,roster,spec):
    """Persist the registered cost rule after every probe fit has completed."""
    root=Path(root)
    snapshot=read(root/'status.json')
    result=main_horizon(root,roster['cells'],snapshot['gpu_stage_seconds'])
    result['accounting_snapshot']=snapshot
    result['probe_roster']=bind(spec['roster'])
    write(root/'reports'/spec['round']/'cost-forecast.json',result)
