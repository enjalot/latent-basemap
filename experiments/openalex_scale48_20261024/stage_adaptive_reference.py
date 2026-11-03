from .common import *
from .stage_benchmarks import job
from .enqueue_reference import run as queries


def run():
    parent='reference1m-N2-fixed512-cold1000-fermi-u65536-s42';fp=ROOT/'fits'/parent/'fit.json';fit=read(fp)
    rp=ROOT/'registrations/round03-reference-best-basis-v1.json';arms={'b0000':0.,'b0005':.0005,'b0010':.001}
    names={arm:parent+'-bestbasis-'+arm+'-d2' for arm in arms}
    immutable(rp,dict(status='registered',created_utc=now(),round=3,parent=bind(fp),graph=fit['source_graph'],
        names=names,arms=arms,workers=4,seed=20261024,loss_quantum=1e-6,
        split_rule=dict(max_depth=2,minimum=256,retention=.90,tail=.50),
        query_methods=['micro_source10','queryfermi_source10','querygeometry_source15_r1'],
        question='Can reference-only multilevel windows lower actual query loading while preserving independent retrieval?',
        proposal='Recursive balanced source-METIS bisection within immutable512 originals; reference endpoints only. Every child needs90% mean parent-neighbor retention,50% bottom-decile mean and15 exact neighbors available in the retained prefix.',
        allocation='Enumerate every depth2 tree cut for each original owner. Measure original-parent source15 recall with leaf-only exact fractional-map15. Solve multiple-choice knapsack for greatest point-weighted loading reduction under positive loss budgets0/.05/.1percentage points, rounded conservatively to1e-6. No query coordinates or outcomes select a cut.',
        limitation='The budget is a reference-weighted conditional-source training proxy, not a guaranteed global query-recall bound. Actual global and tile-only recall,FFR,source coverage,loading tails and family bootstrap intervals are required.',
        query_policy='Freeze reference tree and map first. Vote child ownership from frozen parent source15; compute exact15 source anchors within selected child, then use the three previously frozen independent query predictors.',
        selection='Report full quality/loading frontier. Larger-scale advancement requires at least5% lower mean query loading, global B15 paired lower>=-.002, B2000 lower>=-.005, and tile-only source-coverage loss<=.02; exploratory public-dev gate.',
        unusual_idea=dict(name='Best-basis tree selection from wavelet packet compression',
            adaptation='Transfer the additive tree-cut search idea to source-neighbor distortion versus tile loading. Our coordinates are not wavelet bases, and the discrete loss-budget allocation is a new adaptation.',
            sources=['https://www.math.wustl.edu/~victor/papers/ebafbbs.pdf','https://bpb-us-e1.wpmucdn.com/sites.gatech.edu/dist/2/436/files/2011/04/coifman92en.pdf?bid=436']),
        protected_roles_opened=False))
    qual=ROOT/'reports/adaptive-reference-qualification-v1.json'
    job('r03-adaptive-reference-qualification',[PYTHON,'-m',MODULE+'.qualify_adaptive_reference'],
        seconds=180,threads=1,memory=3,disk=.01,outputs=[qual],priority=26)
    stats=ROOT/'data/adaptive-reference'/parent/'policies-complete.json'
    job('r03-reference-best-basis-proposals',[PYTHON,'-m',MODULE+'.adaptive_reference',rp],
        fit=True,seconds=2400,threads=4,memory=8,disk=.3,outputs=[stats],dependencies=[qual],priority=38)
    for arm,name in names.items():
        f=ROOT/'fits'/name/'fit.json'
        job('r03-reference-best-basis-finish-'+arm,[PYTHON,'-m',MODULE+'.adaptive_reference_finish',rp,arm],
            gpu=True,seconds=300,threads=4,memory=12,disk=.15,outputs=[f],dependencies=[stats],priority=28)
        queries(name,'r03-reference-best-basis-'+arm,'reference_score_v2')
        score=ROOT/'scores'/name/'querygeometry_source15_r1/heldout-1000000/summary.json'
        tile=ROOT/'tile-scores'/name/'querygeometry_source15_r1/heldout-1000000/summary.json'
        job('r03-reference-best-basis-tile-'+arm,[PYTHON,'-m',MODULE+'.tile_retrieval',score],
            seconds=300,threads=4,memory=6,disk=.04,outputs=[tile],dependencies=[score],priority=32)


if __name__=='__main__':run()
