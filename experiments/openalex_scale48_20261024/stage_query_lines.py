from .common import *
from .stage_benchmarks import job


def run():
    parent='reference1m-N2-fixed512-cold1000-fermi-u65536-s42';fit=ROOT/'fits'/parent/'fit.json'
    rp=ROOT/'registrations/round04-query-lines-v1.json';methods=['querylines8_s1','querylines8_s2']
    qualification=ROOT/'reports/query-lines-qualification-v1.json';assert read(qualification)['status']=='passed'
    immutable(rp,dict(status='registered',round=4,parent_name=parent,parent_fit=bind(fit),query_methods=methods,
        qualification=bind(qualification),workers=4,reference_count=1000000,query_count=4096,
        question='Does direct rank-region search improve independent insertion beyond577 barycentric proposals without changing reference coordinates?',
        procedure='Start from frozen geometric query placement. Sweep8 fixed line directions then8 half-angle-offset directions. Along each bounded line, sweep source-positive rank changes and propose at most32 best open intervals. Accept only strict improvements under exact within-owner source15 recovery. Retain checkpoints after each sweep.',
        trust='Same one-owner-median-map15-radius ball centered on independent micro_source10 placement and same immutable owner bounds. No query interaction;references fixed;request replay witnesses.',
        selection='Report both checkpoints;advance to4M only if paired global B15 lower>0 and B2000 lower>=-.005. Within-owner source proxy does not guarantee global improvement.',
        unusual_idea=dict(name='Order-k Voronoi rank-region search',
            adaptation='Squared-distance differences are affine along a line. Sweep positive-versus-reference bisector events to find high-overlap rank intervals. This bounded finite-direction proposal method is not construction of the full order-k diagram or a global optimum claim.',
            sources=['https://doi.org/10.1109/TC.1982.1676031','https://homepage.iis.sinica.edu.tw/~dtlee/dtlee/nscpublication.html']),
        evaluation='Same1M heldout references and4096 public dev queries;all6 global budgets,source excess,tile-restricted recall andcohort uncertainty. Density unchanged because all reference coordinates are identical.',
        protected_roles_opened=False,source=bind(Path(__file__)),registered_utc=now()))
    outputs=[ROOT/'placements'/parent/m/'dev_queries.00000000-4096.json' for m in methods]
    baseline=ROOT/'scores'/parent/'querygeometry_source15_r1/heldout-1000000/summary.json'
    job('r04-query-lines-1m',[PYTHON,'-m',MODULE+'.query_lines',rp],seconds=3600,threads=4,memory=8,disk=.02,
        outputs=outputs,dependencies=[qualification,baseline],priority=38)
    scores={}
    for method,placement in zip(methods,outputs):
        score=ROOT/'scores'/parent/method/'heldout-1000000/summary.json';scores[method]=score
        job('r04-query-lines-score-'+method,[PYTHON,'-m',MODULE+'.reference_query_extension_score',parent,method],
            gpu=True,seconds=180,threads=4,memory=8,disk=.03,outputs=[score],dependencies=[placement],priority=23)
        ex=ROOT/'reports/source-excess'/parent/(method+'.json')
        job('r04-query-lines-excess-'+method,[PYTHON,'-m',MODULE+'.source_excess',score,ex],
            seconds=300,threads=2,memory=8,disk=.01,outputs=[ex],dependencies=[score],priority=31)
        tile=ROOT/'tile-scores'/parent/method/'heldout-1000000/summary.json'
        job('r04-query-lines-tile-'+method,[PYTHON,'-m',MODULE+'.tile_retrieval',score],
            seconds=300,threads=4,memory=6,disk=.03,outputs=[tile],dependencies=[score],priority=32)
    cr=ROOT/'registrations/round04-query-lines-comparison-v1.json';out=ROOT/'reports/round04-query-lines-comparison-v1.json'
    immutable(cr,dict(control=str(baseline),candidates={k:str(v) for k,v in scores.items()},output=str(out),parent_registration=bind(rp)))
    job('r04-query-lines-comparison',[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,
        disk=.02,outputs=[out],dependencies=[baseline,*scores.values()],priority=30)


if __name__=='__main__':run()
