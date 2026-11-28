"""Record observed campaign progress without treating queued work as results."""
from .common import *
from .scheduler import alive
from collections import Counter


def main():
    records=[]
    for path in sorted((ROOT/'queue').glob('*.json')):
        name=path.stem;folder=ROOT/'jobs'/name
        rp=folder/'receipt.json';sp=folder/'state.json'
        d=read(rp) if rp.exists() else read(sp) if sp.exists() else {}
        status=d.get('status','waiting_dependencies')
        verified=None
        if status=='running':
            verified=bool(alive(d.get('controller',{})) and alive(d.get('child',{})))
            if not verified:status='requires_live_process_review'
        records.append(dict(id=name,status=status,verified_live=verified,
            reason=d.get('reason'),seconds=d.get('elapsed_seconds',0)))
    completed=[]
    for path in sorted((ROOT/'reports').glob('*.json')):
        if read(path).get('status') in ['passed','complete']:completed.append(bind(path))
    routes=[]
    for path in sorted((ROOT/'routing/composition').glob('*/scores.json')):
        d=read(path)
        if d['status']=='complete':
            routes.append(dict(case=path.parent.name,report=bind(path),
                arms={a:dict(gate_passed=v['gate_passed'],recall=v['means'],
                    mean_request_ratio=v['mean_request_ratio']) for a,v in d['arms'].items()}))
    controller=read(ROOT/'controller.json')
    exposures=[p for p in [ROOT/'data/fresh-primary-truth/exposure.json',
                          ROOT/'data/fresh-primary-inputs/exposure.json'] if p.exists()]
    value=dict(status='active',name='Scale, Explained',phase='controlled_experiments_running',
        goal_turn_classification='progress',campaign=bind(ROOT/'campaign.json'),
        controller_verified_live=alive(controller),counts=dict(Counter(v['status'] for v in records)),
        jobs=records,completed_analyses=completed,completed_routing_compositions=routes,
        fresh_primary_contract=bind(ROOT/'registrations/fresh-primary-confirmation-v1.json'),
        primary_vector_exposure_record_exists=bool(exposures),
        primary_vector_exposure_records=[bind(p) for p in exposures],
        reserve_numerical_access_authorized=False,
        retained_failed_attempts=[bind(p) for p in sorted((ROOT/'jobs').glob('*/receipt.json')) if read(p)['status']=='failed'],
        retained_scoring_corrections=[bind(p) for p in sorted({p for pattern in
            ['*correction.json','*recovery*.json','*schema*.json','*buffer*.json']
            for p in (ROOT/'registrations').glob(pattern)})],
        next_work=[
            'Complete the support/update factorial, common-horizon prefixes, four registered rank-sampling controls and all ten neural density readouts.',
            'Common-horizon hook/resume qualification passed. The2M prefix resumes the safely retained epoch10 checkpoint (297988 successful updates).',
            'All four density/search/router development cells passed. Coordinate-bound reference ownership and16-region density sensitivity also passed; complete full cost evidence.',
            'Both conditional reference fits and their query scores are complete; retain all six budgets and distinguish conditional initialization sensitivity from whole-pipeline seed replication.',
            'Fresh source qualification, all ten frozen predictions and primary confirmation passed. Native halving B15 gain is0.013411 with paired95% interval[0.011816,0.015088]; retain all broader-budget and tail results, with no reserve access.',
            'Retain the failed primary learned-router quality gate and improved-logloss/worse-Brier diagnostic; do not promote the favorable regularization sensitivity or tune on the reserve.',
            'Complete pinned UMAP window fits with qualified input capture, initial-state review and registered insertion/fitted-support scores. Use the registered event plan to execute common-schedule prefixes and completed-short-schedule controls.',
            'Local HTTP cost qualification and all six process runs passed. Mean warm native/density latency is0.551/0.553seconds; preserve startup/cache/local-transport scope and construction ancestry limits.',
            'The2D/3D halving comparison completed.3D gains B15 but fails the broader1% recall guard against both2Dcomparators; no larger3Dfit is admitted.',
            'Reconcile completed reports and retained source/resource audits before final synthesis. The Wikipedia shortfall is a frozen role-allocation gap; local text exists, and the inherited density-interval prose error is documented.'],
        updated_utc=now())
    write(ROOT/'status.json',value)
    print(json.dumps(dict(controller_verified_live=value['controller_verified_live'],counts=value['counts'],
        completed_routing_cases=[v['case'] for v in routes],fresh_vectors_opened=value['primary_vector_exposure_record_exists'])))


if __name__=='__main__':main()
