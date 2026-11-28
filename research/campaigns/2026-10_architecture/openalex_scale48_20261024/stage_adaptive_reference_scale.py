"""Scale passing balanced hierarchy policies with matched source-graph capacity."""
from .common import *
from .stage_benchmarks import job
from .enqueue_reference import run as queries
from .scheduler_phase_v3 import validate
from .density_shape import output as shape_output
from .map_tissue import output as tissue_output


def run():
    evidence=ROOT/'reports/round03-reference-best-basis-gate-v1.json';result=read(evidence)
    passed=[r['arm'] for r in result['records'] if r['advance_gate']];assert passed
    prior=ROOT/'registrations/round03-reference-best-basis-v1.json';old=read(prior)
    graph=ROOT/'data/local-graphs/reference4m-only-long90-v1/complete.json';g=read(graph)
    assert g['status']=='complete' and g['all4m_parent_source15_replayed_bitwise'] and g['neighbors_excluding_self']==90
    parent='reference4m-N2-fixed512-cold1000-fermi-u65536-s42';fp=ROOT/'fits'/parent/'fit.json';fit=read(fp)
    assert g['partition']==fit['partition'] and fit['reference_count']==4000000
    rp=ROOT/'registrations/round03-reference-best-basis-4m-v1.json'
    names={arm:parent+'-bestbasis-'+arm+'-d2' for arm in passed};arms={arm:old['arms'][arm] for arm in passed}
    immutable(rp,dict(old,parent=bind(fp),graph=bind(graph),names=names,arms=arms,
        predecessor=bind(prior),advancement_evidence=bind(evidence),reference_count=4000000,
        proposal_capacity='Fresh90-neighbor reference-only lists;every original4Mparent source15replayedbitwise. Same width as the smaller-scale proposal graphs.',
        scaling_condition='4Mfitted references with fixed2Msource support and512original owners. Actual4Mtraining-support experiments remain separate.',
        source=bind(Path(__file__)),created_utc=now()))
    stats=ROOT/'data/adaptive-reference'/parent/'policies-complete.json'
    job('r03-reference-best-basis-4m-proposals',[PYTHON,'-m',MODULE+'.adaptive_reference',rp],fit=True,
        seconds=3600,threads=4,memory=12,disk=.5,outputs=[stats],dependencies=[graph],priority=38)
    method='querygeometry_source15_r1';panel='projection-4000000'
    control=ROOT/'scores'/parent/method/panel/'summary.json';scores={};tiledeps=[ROOT/'tile-scores'/parent/method/panel/'summary.json']
    for arm,name in names.items():
        prefix='r03-reference-best-basis-4m-'+arm;f=ROOT/'fits'/name/'fit.json'
        job(prefix+'-finish',[PYTHON,'-m',MODULE+'.adaptive_reference_finish',rp,arm],gpu=True,
            seconds=600,threads=4,memory=40,disk=.3,outputs=[f],dependencies=[stats],priority=28)
        queries(name,prefix,'reference_score_v2')
        score=ROOT/'scores'/name/method/panel/'summary.json';scores[arm]=str(score)
        tile=ROOT/'tile-scores'/name/method/panel/'summary.json';tiledeps.append(tile)
        job(prefix+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',score],seconds=600,threads=4,memory=12,disk=.04,
            outputs=[tile],dependencies=[score],priority=32)
        excess=ROOT/'reports/source-excess'/name/(method+'.json')
        job(prefix+'-excess',[PYTHON,'-m',MODULE+'.source_excess',score,excess],seconds=300,threads=2,memory=8,
            disk=.01,outputs=[excess],dependencies=[score],priority=31)
        source=ROOT/'data/density/openalex-denseon/proj_8m-prefix4000000/complete.json'
        dr=ROOT/'registrations/density'/(name+'.json');density=ROOT/'reports/density'/(name+'.json')
        job(prefix+'-density-admit',[PYTHON,'-m',MODULE+'.density_stage',f,source,dr,density],seconds=120,threads=1,
            memory=2,disk=.01,outputs=[dr],dependencies=[f,source],priority=33)
        job(prefix+'-density',[PYTHON,'-m',MODULE+'.density_map',dr],seconds=600,threads=4,memory=6,
            disk=.01,outputs=[density],dependencies=[dr],priority=34)
        pool=ROOT/'reports/density-anchor-policy'/(name+'.json')
        job(prefix+'-density-pool',[PYTHON,'-m',MODULE+'.density_pool_check',density,pool],seconds=120,threads=1,
            memory=2,disk=.01,outputs=[pool],dependencies=[density],priority=35)
        for label,module,out,mem in [('shape','density_shape',shape_output(density),8),('tissue','map_tissue',tissue_output(density),6)]:
            job(prefix+'-'+label,[PYTHON,'-m',MODULE+'.'+module,'run',density],seconds=600,threads=4,memory=mem,
                disk=.01,outputs=[out],dependencies=[density],priority=96 if label=='shape' else 97)
    cr=ROOT/'registrations/round03-reference-best-basis-4m-comparison-v1.json';comp=ROOT/'reports'/cr.name
    immutable(cr,dict(control=str(control),candidates=scores,output=str(comp),parent_registration=bind(rp)))
    job('r03-reference-best-basis-4m-comparison',[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,
        disk=.02,outputs=[comp],dependencies=[control,*scores.values()],priority=30)
    out=ROOT/'reports/round03-reference-best-basis-4m-gate-v1.json'
    job('r03-reference-best-basis-4m-gate',[PYTHON,'-m',MODULE+'.adaptive_reference_scale_readout'],seconds=300,threads=2,memory=6,
        disk=.02,outputs=[out],dependencies=[comp,*tiledeps],priority=30)
    for p in (ROOT/'queue').glob('r03-reference-best-basis-4m-*.json'):validate(read(read(p)['job']['path']),read(ROOT/'campaign.json'))
    print('Passing reference hierarchy policies advanced to4M',passed,flush=True)


if __name__=='__main__':run()
