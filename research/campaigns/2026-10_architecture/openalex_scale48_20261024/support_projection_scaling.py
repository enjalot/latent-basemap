"""Matched actual-support transfer with a prospective nested8M score barrier."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
from .support_readout import diagnostics
from .density_shape import output as shape_output
from .map_tissue import output as tissue_output
from .map_tissue_mass_v2 import output as mass_output
from .reference_scaling import models, draws
from experiments.openalex_windows_20261024.scale_readout import load, array
from experiments.tile_zoom_round2_20261022.sources import catalog
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys


REG=ROOT/'registrations/support-projection-scaling-v1.json'
SELECTED=ROOT/'registrations/support-projection-selected-v1.json'
FRONTIER=ROOT/'reports/support-heldout-frontier-v1.json'
FORECAST=ROOT/'reports/support-projection-forecast-v1.json'
METHOD='world_bce256_f32'
COUNTS=[1000000,2000000,4000000,8000000]


def score(name,n):
    return ROOT/'scale-scores'/name/METHOD/f'projection-{n}'/'summary.json'


def select(records):
    frontier=[r for r in records if r['nondominated_quality']]
    # Observed18-cell screening identifies only this existing insertion method.
    # Fail closed if the independently produced final frontier differs.
    assert frontier and {r['method'] for r in frontier}=={METHOD}
    names=sorted({r['name'] for r in records if r['method']==METHOD})
    assert len(names)==6
    return names,[dict(name=r['name'],method=r['method']) for r in frontier]


def stage():
    original=ROOT/'registrations/support-insertion-v1.json'
    immutable(REG,dict(status='registered',screen_registration=bind(original),frontier_report=str(FRONTIER),
        selection='Promote every nondominatedB15/B250/B2000/negative-source-excess cell. Complete its matched2M512,4M512,4M1024 bycold/occupancy factorial;preserve frontier andmatched-control labels.',
        observed_screen_methods=[METHOD],reference_counts=COUNTS,reference_role='proj_8m',
        fixed='Each teacher andquery placement is frozen. Independently insert8M projection references once;evaluate ordered1M/2M/4M/8M prefixes without any refitting or query interaction.',
        forecast='Freeze linear-recall versus log2N andlog-recall power fits from1M/2M/4M before producing any8M score. Reuse2000 paired identity-family draws across scales;report unbounded andbounded predictions,errors andresiduals.',
        comparisons='At each reference scale:2M512 versus4M512 atfixed occupancy;4M512 versus4M1024 atfixed occupancy;occupancy versus matched cold. All six budgets,cohort tails andzero-recall rates.',
        diagnostics=['source-distance excess','tile coverage andloading','source-only density andepsilon sensitivity',
            'density-anchor order sensitivity','geometry andexact duplicate counts','mass-conserving fog andcollapse','placement andteacher costs'],
        interpretation='Reference scaling with actual2M/4M source support;distinct from refitting the reference corpus. Public-dev selection andpointwise uncertainty;no optimizer replication oruniversal power-law claim.',
        resources='Six8M placements at2400seconds each,12GiB,4threads;unchanged qualified insertion. GPUpriority76 followscanonical neural fits andtruth jobs. Existing campaign caps apply.',
        cores={name:bind(Path(__file__).with_name(name+'.py')) for name in ['support_insert','support_score','support_context','reference_scaling','support_comparison_v2']},
        source=bind(Path(__file__)),registered_utc=now()))
    job('support-projection-admission-v1',[PYTHON,'-m',MODULE+'.support_projection_scaling','admit'],
        seconds=180,threads=1,memory=3,disk=.02,outputs=[SELECTED],dependencies=[FRONTIER,REG],priority=29)
    validate(read(ROOT/'specs/support-projection-admission-v1.job.json'),read(ROOT/'campaign.json'))


def compare(tag,control,candidates):
    cr=ROOT/'registrations/support-projection-comparisons'/(tag+'.json')
    out=ROOT/'reports/support-projection-comparisons'/(tag+'.json')
    immutable(cr,dict(control=str(control),candidates={k:str(v) for k,v in candidates.items()},
        output=str(out),parent_registration=bind(SELECTED)))
    job('support-projection-compare-'+tag,[PYTHON,'-m',MODULE+'.support_comparison_v2',cr],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[out],dependencies=[control,*candidates.values()],priority=78)
    return out


def admit():
    r=read(REG);f=read(FRONTIER);assert f['status']=='complete'
    names,frontier=select(f['records'])
    for name in names:
        assert not any(score(name,n).exists() for n in COUNTS)
        assert not (ROOT/'placements'/name/METHOD/'proj_8m.00000000-8000000.json').exists()
    selection=dict(status='registered',names=names,method=METHOD,frontier=frontier,
        matched_controls=[name for name in names if name not in {c['name'] for c in frontier}],
        evidence=bind(FRONTIER),registration=bind(REG),source=bind(Path(__file__)),registered_utc=now())
    immutable(SELECTED,selection)
    dependencies=[];small=[];large=[]
    for name in names:
        fit=ROOT/'fits'/name/'fit.json';f=read(fit);assert f['training_rows'] in (2000000,4000000)
        placement=ROOT/'placements'/name/METHOD/'proj_8m.00000000-8000000.json'
        query=ROOT/'placements'/name/METHOD/'dev_queries.00000000-4096.json';assert query.exists()
        job('support-projection-insert-'+name,[PYTHON,'-m',MODULE+'.support_insert',name,METHOD,'proj_8m',0,8000000],
            gpu=True,seconds=2400,threads=4,memory=12,disk=.07,outputs=[placement],dependencies=[SELECTED,fit,query],priority=76)
        for n in COUNTS:
            panel=f'projection-{n}';sp=score(name,n);prefix=f'support-projection-{name}-{n}'
            deps=[placement,query,FORECAST] if n==8000000 else [placement,query]
            job(prefix+'-score',[PYTHON,'-m',MODULE+'.support_score',name,METHOD,panel],
                gpu=True,seconds=600,threads=4,memory=12,disk=.04,outputs=[sp],dependencies=deps,priority=77)
            (large if n==8000000 else small).append(sp)
            outputs=diagnostics(name,METHOD,panel,prefix);dependencies.extend(outputs)
            density=outputs[-1];pool=ROOT/'reports/density-anchor-policy/support-projection'/name/(panel+'.json')
            job(prefix+'-density-pool',[PYTHON,'-m',MODULE+'.density_pool_check',density,pool],seconds=120,
                threads=1,memory=2,disk=.01,outputs=[pool],dependencies=[density],priority=95)
            dependencies.append(pool)
            for label,module,out,mem in [('shape','density_shape',shape_output(density),8),('tissue','map_tissue',tissue_output(density),6)]:
                job(prefix+'-'+label,[PYTHON,'-m',MODULE+'.'+module,'run',density],seconds=600,threads=4,memory=mem,
                    disk=.01,outputs=[out],dependencies=[density],priority=96 if label=='shape' else 97)
                dependencies.append(out)
            tissue=tissue_output(density);fixed=mass_output(tissue)
            jid='map-tissue-mass-'+hashlib.sha256(str(tissue).encode()).hexdigest()[:20]
            job(jid,[PYTHON,'-m',MODULE+'.map_tissue_mass_v2','run',tissue],seconds=300,threads=2,memory=4,
                disk=.01,outputs=[fixed],dependencies=[tissue,ROOT/'reports/map-tissue-mass-qualification-v2.json'],priority=98)
            dependencies.append(fixed)
    for n in COUNTS:
        for occupancy in [False,True]:
            suffix='cold1000-fermi-u65536-s42' if occupancy else 'cold1000-s42'
            two=f'support2m-N2-metis512-s42-{suffix}'
            four=f'support4m-N2-metis512-s42-{suffix}'
            narrow=f'support4m-N2-metis1024-s42-{suffix}'
            assert all(name in names for name in [two,four,narrow])
            dependencies.append(compare(f'{n}-{suffix}-support-size',score(two,n),{'actual4m_support_fixed512tiles':score(four,n)}))
            dependencies.append(compare(f'{n}-{suffix}-tile-capacity',score(four,n),{'actual4m_support1024tiles':score(narrow,n)}))
        for m,k in [(2,512),(4,512),(4,1024)]:
            cold=f'support{m}m-N2-metis{k}-s42-cold1000-s42'
            occ=cold.replace('-cold1000-s42','-cold1000-fermi-u65536-s42')
            dependencies.append(compare(f'{n}-{m}m-{k}-occupancy',score(cold,n),{'occupancy':score(occ,n)}))
    job('support-projection-prospective-forecast',[PYTHON,'-m',MODULE+'.support_projection_scaling','forecast'],
        seconds=300,threads=2,memory=6,disk=.03,outputs=[FORECAST],dependencies=small,priority=27)
    checked=ROOT/'reports/support-projection-forecast-check-v1.json'
    job('support-projection-prospective-check',[PYTHON,'-m',MODULE+'.support_projection_scaling','check'],
        seconds=300,threads=2,memory=6,disk=.03,outputs=[checked],dependencies=[FORECAST,*large],priority=79)
    job('support-projection-readout',[PYTHON,'-m',MODULE+'.support_projection_scaling','readout'],
        seconds=300,threads=2,memory=6,disk=.04,outputs=[ROOT/'reports/support-projection-scaling-v1.json'],
        dependencies=[checked,*dependencies],priority=99)
    for p in (ROOT/'queue').glob('support-projection-*.json'):
        validate(read(read(p)['job']['path']),read(ROOT/'campaign.json'))
    print('Actual-support nested projection ladder admitted',len(names),'teachers',len(small)+len(large),'scores',flush=True)


def series(name,counts):
    values=[];bindings=[];common=None
    for n in counts:
        sp=score(name,n);s,a=load(sp)
        assert s['reference_count']==n and s['identity']['reference_panel']==f'projection-{n}'
        assert s['identity']['placement']==METHOD and s['global_eligibility']
        current={k:s['identity'][k] for k in ['fit','training_rows','query_ids_sha256']}
        current.update(query_coordinates=s['query_coordinates'],reference_coordinates=s['reference_coordinates'])
        if common is None:common=current
        assert current==common
        values.append(a['recall']);bindings.append(bind(sp))
    return np.stack(values),bindings,common


def forecast():
    reg=read(SELECTED);assert not any(score(name,8000000).exists() for name in reg['names'])
    groups=array(catalog()['openalex-denseon']['query_roles']['dev_queries']['groups']);records=[]
    for name in reg['names']:
        v,sources,common=series(name,COUNTS[:3]);means=v.mean(axis=1)
        sample=models(draws(v,groups))
        records.append(dict(name=name,counts=COUNTS[:3],sources=sources,common=common,means=means.tolist(),
            models={k:a.tolist() for k,a in models(means).items()},
            bootstrap_ci95={k:np.quantile(a,[.025,.975],axis=0).tolist() for k,a in sample.items()}))
    immutable(FORECAST,dict(status='complete',records=records,selection=bind(SELECTED),registration=bind(REG),
        eight_million_scores_existed_before_forecast=False,forecast_reference_count=8000000,
        interpretation=read(REG)['interpretation'],source=bind(Path(__file__)),completed_utc=now()))


def check():
    f=read(FORECAST);groups=array(catalog()['openalex-denseon']['query_roles']['dev_queries']['groups']);records=[]
    for p in f['records']:
        name=p['name'];v,sources,common=series(name,COUNTS);assert common==p['common']
        s=read(score(name,8000000));assert s['completed_utc']>f['completed_utc']
        means=v.mean(axis=1);bs=draws(v,groups);pred=models(bs[:,:3]);errors={}
        for kind in ['linear','power']:
            expected=np.asarray(p['models'][kind+'_prediction_bounded'])
            errors[kind]=dict(prediction=expected.tolist(),observed_minus_predicted=(means[3]-expected).tolist(),
                paired_bootstrap_ci95=np.quantile(bs[:,3]-pred[kind+'_prediction_bounded'],[.025,.975],axis=0).tolist())
        delta=v[3]-v[2]
        records.append(dict(name=name,scores=sources,means=means.tolist(),forecast_errors=errors,
            four_to_eight_million_change=delta.mean(axis=0).tolist(),
            four_to_eight_ci95=[bootstrap(delta[:,j],groups).tolist() for j in range(6)]))
    write(ROOT/'reports/support-projection-forecast-check-v1.json',dict(status='complete',forecast=bind(FORECAST),
        records=records,source=bind(Path(__file__)),completed_utc=now(),
        interpretation='8M is a prospective reference-scale check using the same public development queries. Training/support andtile capacity remain separate matched factors;not a protected query evaluation.'))


def readout():
    reg=read(SELECTED);records=[]
    for name in reg['names']:
        fit=read(ROOT/'fits'/name/'fit.json');partition=read(fit['partition']['path'])
        placement=ROOT/'placements'/name/METHOD/'proj_8m.00000000-8000000.json';p=read(placement)
        for n in COUNTS:
            panel=f'projection-{n}';sp=score(name,n);s,a=load(sp)
            density=ROOT/'reports/scale-density'/name/METHOD/(panel+'.json');d=read(density)
            tile=ROOT/'tile-scores'/name/METHOD/panel/'summary.json';t=read(tile)
            excess=ROOT/'reports/scale-source-excess'/name/METHOD/(panel+'.json');e=read(excess)
            assert t['global_score']==e['score']==bind(sp) and d['reference_count']==n
            records.append(dict(name=name,training_rows=fit['training_rows'],owners=partition['realized_leaves'],
                occupancy='fermi' in name,reference_count=n,score=bind(sp),global_recall=s['global_recall'],
                zero_fraction=(a['recall']==0).mean(axis=0).tolist(),quantiles=np.quantile(a['recall'],[.05,.5,.95],axis=0).tolist(),
                source_distance_excess=e['summary'],density=dict(report=bind(density),primary=d['density']['0.001']),
                tile=dict(report=bind(tile),recall=t['means'],coverage=t['source_neighbor_coverage'],loading=t['loaded_references']),
                tissue=bind(mass_output(tissue_output(density))),shape=bind(shape_output(density)),
                placement=dict(receipt=bind(placement),full8m_elapsed_seconds=p['elapsed_seconds'],prefix_count_is_not_separately_timed=True),
                local_fit_component_seconds=fit['elapsed_seconds'],coarse_training_cost_excluded_from_local_fit=True))
    write(ROOT/'reports/support-projection-scaling-v1.json',dict(status='complete',selection=bind(SELECTED),
        records=records,forecast_check=bind(ROOT/'reports/support-projection-forecast-check-v1.json'),
        comparisons=[bind(p) for p in sorted((ROOT/'reports/support-projection-comparisons').glob('*.json'))],
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    {'stage':stage,'admit':admit,'forecast':forecast,'check':check,'readout':readout}[sys.argv[1]]()
