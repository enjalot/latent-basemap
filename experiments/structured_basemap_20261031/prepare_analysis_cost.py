"""Supersede only unexecuted score specs with a complete analysis-path wrapper."""
from .durable_common import *


def prepare():
    old=read(ROOT/'registrations/phase-a-cost-score-v1.json');sources={b['path']:b for b in old['sources']}
    for name in ['analysis_primitives.py','cost_analysis.py','prepare_analysis_cost.py']:
        b=bind(RUNTIME/name);sources[b['path']]=b
    reg=ROOT/'registrations/phase-a-cost-analysis-v1.json'
    immutable(reg,dict(status='registered_pending_independent_review',experiment_id='SB-A-cost-analysis-v1',created_utc=now(),sources=list(sources.values()),
        parent=bind(ROOT/'registrations/phase-a-cost-score-v1.json'),tranche=old['tranche'],
        added_measurements='After unchanged full4M calibration scorer: two full6656-query/6656family/12contrast/18feature/2000replicate synthetic paired bootstraps; independent16k fit/check affine geometry and exact neighbors; full16k coincident-panel stable-ID tie cost.',
        purpose='Complete mandatory comparison/geometry resource liveness before production admission; no developmental outcomes and no altered scientific recipe.',
        resources='Same two prospective score reservations,1900CPU seconds each,8GiBhost,.05GiBnewdisk,.004GiBretained, noGPU. No third tranche or extra reservation.',
        supersedes=[bind(ROOT/'specs'/f'A-cost-score-{ds}-v1.json') for ds in ['openalex','monet']]))
    for ds in ['openalex','monet']:
        previous=ROOT/'specs'/f'A-cost-score-{ds}-v1.json';s=read(previous)
        assert not (ROOT/'jobs'/s['id']/'state.json').exists() and not (ROOT/'queue/cpu'/(s['id']+'.json')).exists()
        s.update(id=f'A-cost-score-{ds}-v2',reservation_id=f'A-cost-score-{ds}-v1',sources=list(sources.values()),
            argv=[PYTHON,'-m',MODULE+'.cost_analysis','run',ds])
        s['outputs'].append(str(ROOT/'phase-a/cost-scores'/ds/'analysis-cost.json'))
        immutable(ROOT/'specs'/(s['id']+'.json'),s)
    immutable(ROOT/'audits/cost-score-v1-superseded-before-execution.json',dict(status='superseded_before_execution',numerical_attempts=0,
        original_specs=[bind(ROOT/'specs'/f'A-cost-score-{ds}-v1.json') for ds in ['openalex','monet']],
        new_specs=[bind(ROOT/'specs'/f'A-cost-score-{ds}-v2.json') for ds in ['openalex','monet']],registration=bind(reg),created_utc=now()))
    return reg


if __name__=='__main__':print(prepare())
