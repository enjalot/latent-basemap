"""Result-driven unbalanced reference windows with matched METIS controls."""
from .common import *
from .stage_benchmarks import job
from .enqueue_reference import run as queries
from .scheduler_phase_v3 import validate
from .density_shape import output as shape_output
from .map_tissue import output as tissue_output


def run():
    evidence=ROOT/'reports/round03-reference-best-basis-gate-v1.json';result=read(evidence)
    assert result['status']=='complete'
    prior=ROOT/'registrations/round03-reference-best-basis-v1.json';old=read(prior)
    parent=read(old['parent']['path'])['name']
    qual=ROOT/'reports/adaptive-pagerank-qualification-v1.json';q=read(qual)
    assert q['status']=='passed'
    assert q['core']==bind(Path(__file__).with_name('adaptive_pagerank_core.py'))
    for binding in q['core_dependencies'].values():assert bind(binding['path'])==binding
    rp=ROOT/'registrations/round06-pagerank-best-basis-v1.json'
    names={arm:parent+'-pagerank-'+arm+'-d2' for arm in old['arms']}
    selection_summary=[dict(arm=r['arm'],leaves=r['leaves'],mean_loading_ratio=r['mean_loading_ratio'],
        B15_difference=r['global_comparison']['differences'][0],B15_ci95=r['global_comparison']['ci95'][0],
        coverage_difference=r['coverage_difference'],advance_gate=r['advance_gate']) for r in result['records']]
    immutable(rp,dict(status='registered',round=6,parent=old['parent'],graph=old['graph'],names=names,arms=old['arms'],
        workers=4,seed=old['seed'],loss_quantum=old['loss_quantum'],
        split_rule=dict(old['split_rule'],pagerank_seeds=4,pagerank_alphas=[.15,.03],prefixes_per_sweep=16),
        prior_evidence=bind(evidence),prior_registration=bind(prior),prior_summary=selection_summary,
        matched_metis_names=old['names'],qualification=bind(qual),
        question='Can source-connected unbalanced windows improve the retrieval/loading frontier of balanced METIS cuts at the same positive-loss budgets?',
        procedure='Four fixed graph-distance seeds,each at two restart probabilities. Sweep degree-normalized lazy PageRank;rank at most16 population-separated prefixes per seed/alpha by conductance,then loading benefit. Select the first passing the existing per-child retention/tail/minimum and exact-neighbor-prefix gates. Recurse depth2;reuse the unchanged best-basis allocator and isotropic packing.',
        query_policy=old['query_policy'],query_methods=old['query_methods'],selection=old['selection'],
        fixed_controls='Same parent,reference identities,source15 graph,minimum256,meanretention.90,tail.50,maximumdepth2,three positive-loss budgets andindependent query methods. No optimizer updates are added.',
        unusual_idea=dict(name='Localized PageRank sweeps from graph partitioning',
            source='https://fanchung.ucsd.edu/wp/localpartfull.pdf',
            adaptation='Use low-conductance unbalanced source neighborhoods as tile-cut proposals. The deterministic batched power solver is qualified against a dense linear system;we do not claim local-push runtime bounds or a global best cut.'),
        evaluation='Report all six budgets,loading tails,coverage,source-distance excess,density,collapse andfog;paired parent andmatched-budget METIS comparisons. Public-development frontier only.',
        protected_roles_opened=False,source=bind(Path(__file__)),registered_utc=now()))
    stats=ROOT/'data/adaptive-pagerank'/parent/'policies-complete.json'
    job('r06-pagerank-best-basis-proposals',[PYTHON,'-m',MODULE+'.adaptive_pagerank',rp],fit=True,
        seconds=3600,threads=4,memory=8,disk=.4,outputs=[stats],dependencies=[qual,evidence],priority=38)
    method='querygeometry_source15_r1';panel='heldout-1000000';control=ROOT/'scores'/parent/method/panel/'summary.json'
    parent_comp=ROOT/'reports/round06-pagerank-parent-comparison-v1.json';candidate_scores={}
    tiledeps=[ROOT/'tile-scores'/parent/method/panel/'summary.json']
    for arm,name in names.items():
        fit=ROOT/'fits'/name/'fit.json'
        job('r06-pagerank-finish-'+arm,[PYTHON,'-m',MODULE+'.adaptive_reference_finish',rp,arm],gpu=True,
            seconds=300,threads=4,memory=12,disk=.15,outputs=[fit],dependencies=[stats],priority=28)
        queries(name,'r06-pagerank-'+arm,'reference_score_v2')
        score=ROOT/'scores'/name/method/panel/'summary.json';candidate_scores[arm]=str(score)
        tile=ROOT/'tile-scores'/name/method/panel/'summary.json';tiledeps.append(tile)
        job('r06-pagerank-tile-'+arm,[PYTHON,'-m',MODULE+'.tile_retrieval',score],seconds=300,threads=4,memory=6,disk=.04,
            outputs=[tile],dependencies=[score],priority=32)
        excess=ROOT/'reports/source-excess'/name/(method+'.json')
        job('r06-pagerank-excess-'+arm,[PYTHON,'-m',MODULE+'.source_excess',score,excess],seconds=300,threads=2,memory=8,
            disk=.01,outputs=[excess],dependencies=[score],priority=31)
        source=ROOT/'data/density/openalex-denseon/ref_heldout-prefix1000000/complete.json'
        dr=ROOT/'registrations/density'/(name+'.json');density=ROOT/'reports/density'/(name+'.json')
        job('r06-pagerank-density-admit-'+arm,[PYTHON,'-m',MODULE+'.density_stage',fit,source,dr,density],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[dr],dependencies=[fit,source],priority=33)
        job('r06-pagerank-density-'+arm,[PYTHON,'-m',MODULE+'.density_map',dr],seconds=300,threads=4,memory=6,
            disk=.01,outputs=[density],dependencies=[dr],priority=34)
        pool=ROOT/'reports/density-anchor-policy'/(name+'.json')
        job('r06-pagerank-density-pool-'+arm,[PYTHON,'-m',MODULE+'.density_pool_check',density,pool],seconds=120,threads=1,
            memory=2,disk=.01,outputs=[pool],dependencies=[density],priority=35)
        for label,module,out,mem in [('shape','density_shape',shape_output(density),8),('tissue','map_tissue',tissue_output(density),6)]:
            job('r06-pagerank-'+label+'-'+arm,[PYTHON,'-m',MODULE+'.'+module,'run',density],seconds=600,threads=4,memory=mem,
                disk=.01,outputs=[out],dependencies=[density],priority=96 if label=='shape' else 97)
        metis=ROOT/'scores'/old['names'][arm]/method/panel/'summary.json'
        cr=ROOT/'registrations'/('round06-pagerank-vs-metis-'+arm+'-v1.json')
        out=ROOT/'reports'/('round06-pagerank-vs-metis-'+arm+'-v1.json')
        immutable(cr,dict(control=str(metis),candidates={arm:str(score)},output=str(out),parent_registration=bind(rp)))
        job('r06-pagerank-vs-metis-'+arm,[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,
            disk=.02,outputs=[out],dependencies=[score,metis],priority=30)
    cr=ROOT/'registrations/round06-pagerank-parent-comparison-v1.json'
    immutable(cr,dict(control=str(control),candidates=candidate_scores,output=str(parent_comp),parent_registration=bind(rp)))
    job('r06-pagerank-parent-comparison',[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,
        disk=.02,outputs=[parent_comp],dependencies=[control,*candidate_scores.values()],priority=30)
    out=ROOT/'reports/round06-pagerank-gate-v1.json'
    job('r06-pagerank-gate',[PYTHON,'-m',MODULE+'.adaptive_pagerank_readout'],seconds=300,threads=2,memory=6,disk=.02,
        outputs=[out],dependencies=[parent_comp,*tiledeps,*[ROOT/'reports'/('round06-pagerank-vs-metis-'+a+'-v1.json') for a in old['arms']]],priority=30)
    for p in (ROOT/'queue').glob('r06-*.json'):validate(read(read(p)['job']['path']),read(ROOT/'campaign.json'))
    print('Round6 registered from completed Round3evidence',selection_summary,flush=True)


if __name__=='__main__':run()
