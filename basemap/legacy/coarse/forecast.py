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


def adaptive_horizons(root, profiles, stage_paid, fit_paid, target_fit_seconds,
                      planning_ceiling=27000, quantum=32768,
                      margin=1.2, per_fit_guard=120,
                      projection_bound=180, serving_bound=60):
    """Cost candidates for scientifically selected arms; never admits a fit."""
    costs = [probe_cost(root, p['dataset'], p['arm']) for p in profiles]
    if not costs or quantum <= 0 or margin < 1:
        raise ValueError('Need measured arms, a positive horizon quantum and margin >= 1')
    if not all(math.isfinite(c['steady_seconds_per_update']) and c['steady_seconds_per_update'] > 0
               and math.isfinite(c['fixed_seconds']) and c['fixed_seconds'] >= 0 for c in costs):
        raise ValueError('Probe costs must be finite and have a positive update rate')
    candidates = []
    updates = 2 * quantum
    while True:
        cells = []
        for cost in costs:
            expected = cost['steady_seconds_per_update'] * updates + cost['fixed_seconds']
            forecast = margin * expected
            cells.append(dict(dataset=cost['dataset'], probe_arm=cost['arm'],
                              expected_fit_stage_seconds=expected,
                              forecast_fit_stage_seconds=forecast,
                              fit_bound_seconds=math.ceil(forecast) + per_fit_guard))
        maximum = sum(c['fit_bound_seconds'] + projection_bound + serving_bound for c in cells)
        if stage_paid + maximum > planning_ceiling:
            break
        expected = sum(c['expected_fit_stage_seconds'] for c in cells)
        candidates.append(dict(updates=updates, cells=cells,
                               expected_fit_stage_seconds=expected,
                               maximum_new_gpu_stage_seconds=maximum,
                               projected_cumulative_fit_seconds=fit_paid + expected))
        updates += quantum
    reaching = [c for c in candidates
                if c['projected_cumulative_fit_seconds'] >= target_fit_seconds]
    selected = reaching[0] if reaching else (candidates[-1] if candidates else None)
    return dict(costs=costs, candidates=candidates, selected=selected,
                stage_paid=stage_paid, fit_paid=fit_paid,
                target_fit_seconds=target_fit_seconds,
                planning_ceiling=planning_ceiling, margin=margin,
                per_fit_guard=per_fit_guard, projection_bound=projection_bound,
                serving_bound=serving_bound,
                scope='Cost-only candidates for externally chosen scientifically useful arms. '
                      'The fitting target does not establish scientific value or authorize launch.')
