"""Replicate the complete local4M recipe after canonical neural fits finish."""
from .common import *
from .stage_benchmarks import job
from .enqueue_reference import run as queries
from .scheduler_phase_v3 import validate
from .density_shape import output as shape_output
from .map_tissue import output as tissue_output
from .map_tissue_mass_v2 import output as mass_output
import numpy as np
import sys


REG = ROOT/'registrations/reference4m-local-seed-replication-v1.json'
METHOD = 'querygeometry_source15_r1'
PANEL = 'projection-4000000'


def score(name, method=METHOD):
    return ROOT/'scores'/name/method/PANEL/'summary.json'


def compare(tag, control, candidates):
    cr = ROOT/'registrations/reference-seed-comparisons'/(tag+'.json')
    out = ROOT/'reports/reference-seed-comparisons'/(tag+'.json')
    immutable(cr,dict(control=str(control),candidates={k:str(v) for k,v in candidates.items()},
                      output=str(out),parent_registration=bind(REG)))
    job('reference-seed-compare-'+tag,[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,
        threads=2,memory=6,disk=.02,outputs=[out],dependencies=[control,*candidates.values()],priority=88)
    return out


def diagnostics(name, method=METHOD):
    sp=score(name,method);prefix='reference-seed-diagnostic-'+name+'-'+method
    ex=ROOT/'reports/source-excess'/name/(method+'.json')
    tile=ROOT/'tile-scores'/name/method/PANEL/'summary.json'
    job(prefix+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,ex],seconds=300,threads=2,memory=8,disk=.01,
        outputs=[ex],dependencies=[sp],priority=88)
    job(prefix+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],seconds=600,threads=4,memory=12,disk=.03,
        outputs=[tile],dependencies=[sp],priority=88)
    return [sp,ex,tile]


def map_diagnostics(name):
    fit=ROOT/'fits'/name/'fit.json'
    source=ROOT/'data/density/openalex-denseon/proj_8m-prefix4000000/complete.json'
    dr=ROOT/'registrations/density'/(name+'.json');density=ROOT/'reports/density'/(name+'.json')
    prefix='reference-seed-density-'+name
    job(prefix+'-admit',[PYTHON,'-m',MODULE+'.density_stage',fit,source,dr,density],seconds=120,threads=1,memory=2,
        disk=.01,outputs=[dr],dependencies=[fit,source],priority=89)
    job(prefix,[PYTHON,'-m',MODULE+'.density_map',dr],seconds=600,threads=4,memory=6,disk=.01,
        outputs=[density],dependencies=[dr],priority=90)
    pool=ROOT/'reports/density-anchor-policy'/(name+'.json')
    job(prefix+'-pool',[PYTHON,'-m',MODULE+'.density_pool_check',density,pool],seconds=120,threads=1,memory=2,
        disk=.01,outputs=[pool],dependencies=[density],priority=91)
    for label,module,out,mem in [('shape','density_shape',shape_output(density),8),('tissue','map_tissue',tissue_output(density),6)]:
        job(prefix+'-'+label,[PYTHON,'-m',MODULE+'.'+module,'run',density],seconds=600,threads=4,memory=mem,
            disk=.01,outputs=[out],dependencies=[density],priority=96 if label=='shape' else 97)
    tissue=tissue_output(density);fixed=mass_output(tissue)
    jid='map-tissue-mass-'+hashlib.sha256(str(tissue).encode()).hexdigest()[:20]
    job(jid,[PYTHON,'-m',MODULE+'.map_tissue_mass_v2','run',tissue],seconds=300,threads=2,memory=4,disk=.01,
        outputs=[fixed],dependencies=[tissue,ROOT/'reports/map-tissue-mass-qualification-v2.json'],priority=98)
    return [density,pool,shape_output(density),fixed]


def admit(seed):
    seed=int(seed);reg=read(REG);assert seed in reg['new_seeds']
    name=reg['names'][str(seed)]['occupancy'];fp=ROOT/'fits'/name/'fit.json';fit=read(fp)
    assert fit['status']=='complete' and fit['seed']==seed and fit['reference_count']==4000000
    priorp=ROOT/'registrations/round04-query-lines-v1.json';prior=read(priorp)
    path=ROOT/'registrations'/f'reference-seed-query-lines-s{seed}-v1.json'
    immutable(path,dict(prior,parent_name=name,parent_fit=bind(fp),reference_count=4000000,
        replication_registration=bind(REG),seed=seed,
        evaluation='Unchanged two-checkpoint rule on a new local-optimization seed;both checkpoints always reported.',
        source=bind(Path(__file__)),registered_utc=now()))


def stage():
    original=ROOT/'registrations/round02-reference-only-4m-v1.json';cold=read(original)
    occp=ROOT/'registrations/round02-reference-occupancy-4m-v1.json';occ=read(occp)
    evidence=ROOT/'reports/round04-query-lines-8m-comparison-v1.json'
    assert all(r['selection_gate'] for r in read(evidence)['records'])
    datasets=[c['dataset'] for c in read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions']]
    barrier=[ROOT/'benchmarks'/d/'4m/N2/fit_receipt.json' for d in datasets if d!='openalex-denseon']
    barrier.append(ROOT/'benchmarks/openalex-denseon/4m/N3/fit_receipt.json')
    names={str(seed):dict(cold=f'reference4m-N2-fixed512-cold1000-s{seed}',
                         occupancy=f'reference4m-N2-fixed512-cold1000-fermi-u65536-s{seed}') for seed in [42,43,44]}
    immutable(REG,dict(status='registered',new_seeds=[43,44],control_seed=42,names=names,
        reference_count=4000000,reference_role='proj_8m',coarse_training_support=2000000,original_owners=512,
        original_cold_registration=bind(original),original_occupancy_registration=bind(occp),
        motivation=bind(evidence),start_barrier=list(map(str,barrier)),
        question='How sensitive are cold reference relayout,occupancy refinement andquery-line placement to the local optimizer seed at4M references?',
        fixed_inputs='Same corrected2M coarse map,owners,4M ordered reference prefix,source graph,1000cold updates,65536occupancy updates,batch256,trust rule and4096 public queries.',
        changed_inputs='Local t-SNE initialization seed andoccupancy sampling seed change together to43/44. All three seeds are retained;no winner seed selection.',
        interpretation='Local-recipe replication only;the coarse neural parent,owner partition anddatasets are not replicated. Per-seed paired query-family intervals remain pointwise. Three-seed means,standard deviations andranges are descriptive;queries are never treated as independent optimizer replications.',
        comparisons=['occupancy versus matched-seed cold','both query-line checkpoints versus matched-seed geometry',
                     'each new seed versus42 for cold,occupancy andtwo-sweep query placement'],
        diagnostics=['all six retrieval budgets','source-distance excess','tile coverage andloading','density-v3 andsensitivity','collisions andradius shape','mass-conserving fog andcollapse','stage costs'],
        resource_policy='New fits wait for all eight uncompleted canonical4M neural fits. CPU fits8threads16GiB,6000seconds each;GPUoccupancy4threads36GiB,1500seconds each. Existing global caps andnew-fit cutoff apply.',
        source=bind(Path(__file__)),registered_utc=now()))
    deps=[]
    for seed in [43,44]:
        pair=names[str(seed)];rp=ROOT/'registrations'/f'reference4m-cold-seed{seed}-v1.json'
        immutable(rp,dict(cold,arms=['cold1000'],names={'cold1000':pair['cold']},seed=seed,workers=8,
            replication_registration=bind(REG),created_utc=now()))
        fp=ROOT/'fits'/pair['cold']/'fit.json'
        jid=f'reference4m-cold-seed{seed}'
        job(jid,['/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python','-m',MODULE+'.reference_layout_checkpoint',rp,'cold1000'],
            fit=True,seconds=6000,threads=8,memory=16,disk=.3,outputs=[fp],dependencies=[REG,*barrier],priority=86)
        queries(pair['cold'],jid,'reference_score_v2')
        op=ROOT/'registrations'/f'reference4m-occupancy-seed{seed}-v1.json'
        immutable(op,dict(occ,name=pair['occupancy'],parent=str(fp),seed=seed,replication_registration=bind(REG),created_utc=now()))
        of=ROOT/'fits'/pair['occupancy']/'fit.json'
        job(f'reference4m-occupancy-seed{seed}',[PYTHON,'-m',MODULE+'.reference_occupancy',op],gpu=True,fit=True,
            seconds=1500,threads=4,memory=36,disk=.25,outputs=[of],dependencies=[fp],priority=87)
        queries(pair['occupancy'],f'reference4m-occ-seed{seed}','reference_score_v2')
        for name in pair.values():
            deps.extend(diagnostics(name));deps.extend(map_diagnostics(name))
        qr=ROOT/'registrations'/f'reference-seed-query-lines-s{seed}-v1.json';prefix=f'reference-seed-lines-{seed}'
        job(prefix+'-admit',[PYTHON,'-m',MODULE+'.stage_reference_replications','admit',seed],seconds=120,threads=1,memory=2,
            disk=.01,outputs=[qr],dependencies=[of],priority=88)
        methods=['querylines8_s1','querylines8_s2']
        outputs=[ROOT/'placements'/pair['occupancy']/m/'dev_queries.00000000-4096.json' for m in methods]
        job(prefix,[PYTHON,'-m',MODULE+'.query_lines',qr],seconds=300,threads=4,memory=12,disk=.02,
            outputs=outputs,dependencies=[qr,score(pair['occupancy'])],priority=88)
        for method,placement in zip(methods,outputs):
            sp=score(pair['occupancy'],method)
            job(prefix+'-'+method+'-score',[PYTHON,'-m',MODULE+'.reference_query_extension_score_v2',qr,pair['occupancy'],method],
                gpu=True,seconds=300,threads=4,memory=16,disk=.04,outputs=[sp],dependencies=[placement],priority=88)
            deps.extend(diagnostics(pair['occupancy'],method))
        deps.append(compare(f'occupancy-seed{seed}',score(pair['cold']),{'occupancy':score(pair['occupancy'])}))
        deps.append(compare(f'query-lines-seed{seed}',score(pair['occupancy']),{m:score(pair['occupancy'],m) for m in methods}))
    for arm,method in [('cold',METHOD),('occupancy',METHOD),('occupancy','querylines8_s2')]:
        deps.append(compare(arm+'-'+method+'-seed-variation',score(names['42'][arm],method),
                            {str(s):score(names[str(s)][arm],method) for s in [43,44]}))
    job('reference4m-seed-replication-readout',[PYTHON,'-m',MODULE+'.stage_reference_replications','readout'],
        seconds=180,threads=1,memory=3,disk=.02,outputs=[ROOT/'reports/reference4m-local-seed-replication-v1.json'],
        dependencies=deps,priority=99)
    # Enqueue helper creates its own immutable job specs; audit every new prefix.
    for p in (ROOT/'queue').glob('*.json'):
        item=read(p)
        if item['id'].startswith(('reference4m-cold-seed','reference4m-occ','reference-seed-','reference4m-seed-')):
            validate(read(item['job']['path']),read(ROOT/'campaign.json'))
    print('Two local4M seed replications queued behind eight canonical neural fits',flush=True)


def readout():
    reg=read(REG);records=[]
    for seed in [42,43,44]:
        for arm,method in [('cold',METHOD),('occupancy',METHOD),('occupancy','querylines8_s1'),('occupancy','querylines8_s2')]:
            name=reg['names'][str(seed)][arm];sp=score(name,method);s=read(sp)
            assert s['status']=='complete' and s['scalar_ranks_and_top15_passed']
            fp=ROOT/'fits'/name/'fit.json';fit=read(fp);assert fit['seed']==seed and not fit['query_interactions']
            records.append(dict(seed=seed,arm=arm,method=method,summary=bind(sp),fit=bind(fp),
                global_recall=s['global_recall'],fit_component_wall_seconds=fit['elapsed_seconds'],
                fit_component_worker_seconds=fit.get('worker_seconds'),fit_component_optimizer_seconds=fit.get('fit_seconds')))
    dispersion=[]
    for arm,method in [('cold',METHOD),('occupancy',METHOD),('occupancy','querylines8_s1'),('occupancy','querylines8_s2')]:
        values=np.array([r['global_recall'] for r in records if r['arm']==arm and r['method']==method])
        assert values.shape==(3,6)
        dispersion.append(dict(arm=arm,method=method,seeds=3,mean=values.mean(axis=0).tolist(),
            standard_deviation=values.std(axis=0,ddof=1).tolist(),minimum=values.min(axis=0).tolist(),maximum=values.max(axis=0).tolist()))
    comparisons=[bind(p) for p in sorted((ROOT/'reports/reference-seed-comparisons').glob('*.json'))]
    write(ROOT/'reports/reference4m-local-seed-replication-v1.json',dict(status='complete',registration=bind(REG),
        records=records,descriptive_local_seed_dispersion=dispersion,paired_public_comparisons=comparisons,
        interpretation=reg['interpretation'],source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    {'stage':stage,'admit':admit,'readout':readout}[sys.argv[1]](*sys.argv[2:])
