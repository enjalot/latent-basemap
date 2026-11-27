from .common import *
from .stage_benchmarks import job


def run():
    qual=ROOT/'reports/density-source-audit-qualification-v1.json'
    assert read(qual)['status']=='passed'
    paths=set(str(p) for p in (ROOT/'data/density').glob('*/*/complete.json'))
    for qp in (ROOT/'queue').glob('*.json'):
        item=read(qp)
        if (ROOT/'queue-cancelled'/(item['id']+'.json')).exists():continue
        spec=read(item['job']['path'])
        if MODULE+'.density_source' in spec['argv']:
            paths.update(spec['expected_outputs'])
    paths=sorted(paths)
    contract=ROOT/'registrations/density-metric-contract-v1.json'
    rp=ROOT/'registrations/density-source-boundary-audit-v1.json'
    immutable(rp,dict(status='registered',source_universes=paths,seed=20261024,
        selection='Up to24source-only anchors from each measured10000pool:4smallest,4largest,2closest to each registered epsilon,and8seeded random rows;deduplicate andsort bysource row. No map values or retrieval outcomes select anchors.',
        epsilons=read(contract)['sensitivity_eps'],absolute_tolerance=2e-6,
        method='CPU FP32 component subtraction,square andsum;full-universe top15 excluding the exact anchor row,then FP64 square roots andmean. No cosine shortlist. Report everyepsilon eligibility disagreement separately.',
        purpose='Audit cancellation/shortlist anddegeneracy-boundary behavior across allavailable training/reference scales without changing accepted density metric definitions.',
        qualification=bind(qual),metric_contract=bind(contract),core=bind(Path(__file__).with_name('density_source_audit.py')),
        source=bind(Path(__file__)),protected_roles_opened=False,registered_utc=now()))
    for path in paths:
        p=Path(path);dataset=p.parent.parent.name;tag=p.parent.name
        out=ROOT/'reports/density-source-audits'/dataset/(tag+'.json')
        job('density-source-boundary-audit-'+dataset+'-'+tag,[PYTHON,'-m',MODULE+'.density_source_audit',p],
            seconds=1800,threads=4,memory=6,disk=.01,outputs=[out],dependencies=[p,rp],priority=95,
            env={'CUDA_VISIBLE_DEVICES':''})
    print('DENSITY SOURCE BOUNDARY AUDITS QUEUED',len(paths),flush=True)


if __name__=='__main__':run()
