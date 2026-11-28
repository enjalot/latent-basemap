"""Freeze a cheap portfolio screen before its combined allocation is observed."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate


def run():
    oldp = ROOT/'registrations/round03-reference-best-basis-v1.json'; old = read(oldp)
    parent = read(old['parent']['path'])['name']
    evidence = [ROOT/'reports/round03-reference-best-basis-gate-v1.json',
                ROOT/'reports/round06-pagerank-gate-v1.json']
    assert all(read(p)['status'] == 'complete' for p in evidence)
    qp = ROOT/'reports/portfolio-probe-qualification-v1.json'
    rp = ROOT/'registrations/round07-source-portfolio-v1.json'
    out = ROOT/'reports/round07-source-portfolio-probe-v1.json'
    immutable(rp, dict(status='registered', round=7, parent=old['parent'], reference_count=1000000,
        statistics={family: bind(ROOT/'data'/folder/parent/'complete.json') for family, folder in
                    [('metis', 'adaptive-reference'), ('pagerank', 'adaptive-pagerank')]},
        arms=old['arms'], loss_quantum=old['loss_quantum'], names={arm: parent+'-portfolio-'+arm+'-d2' for arm in old['arms']},
        source_registration=bind(oldp), evidence=[bind(p) for p in evidence], qualification=str(qp), output=str(out),
        question='Does per-owner choice between balanced METIS and localized PageRank cuts improve the source loading frontier enough to justify independent-query evaluation?',
        procedure='Reuse both frozen proposal sets. Require bitwise agreement of all512 root rows,coordinates and source recall,plus identical source graph bindings. Combine all original options without pruning or retuning. Apply the same conservative loss quantization and multiple-choice allocator. Equal utility keeps the first METIS option deterministically.',
        proxy_admission=dict(minimum_additional_loading_reduction=.01, zero_loss_arm='diagnostic only',
            rule='At least1% less reference-weighted loading than the better single-family allocation at the identical nonzero loss budget.'),
        downstream_gate=old['selection'], downstream_query_policy=old['query_policy'],
        resource_policy='CPU-only probe at lower priority than canonical4M fits. No new proposal optimization or source graph. Only passing arms may add query-evaluation jobs;their GPU admission remains below canonical fits.',
        unusual_idea=dict(name='Algorithm portfolios across heterogeneous problem instances',
            source='https://www.cs.cornell.edu/gomes/pdf/1997_gomes_uai_algorithm.pdf',
            adaptation='Treat original owners as heterogeneous instances and choose among the two precomputed solver families under one loss budget. This adapts portfolio diversity to a constrained geometry objective;it does not assert the paper runtime result or query-quality dominance.'),
        interpretation='Result-driven public-development round motivated by the METIS/PageRank loading-versus-recall tradeoff. Selection uses reference-only source proxies;query outcomes never select individual owner variants.',
        core=bind(Path(__file__).with_name('portfolio_probe.py')), source=bind(Path(__file__)), registered_utc=now()))
    job('r07-portfolio-qualification',[PYTHON,'-m',MODULE+'.portfolio_probe','qualify'],seconds=120,threads=1,
        memory=2,disk=.01,outputs=[qp],dependencies=[rp],priority=85)
    job('r07-portfolio-probe',[PYTHON,'-m',MODULE+'.portfolio_probe','run',rp],fit=True,seconds=300,threads=1,
        memory=4,disk=.02,outputs=[out],dependencies=[qp,rp],priority=86)
    for name in ['r07-portfolio-qualification','r07-portfolio-probe']:
        validate(read(ROOT/'specs'/(name+'.job.json')),read(ROOT/'campaign.json'))
    print('Round7 reference-only portfolio probe registered',flush=True)


if __name__ == '__main__':
    run()
