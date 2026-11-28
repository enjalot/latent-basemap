"""Heldout support-scale frontier with separate retrieval,density and tile costs."""
from .common import *
from .stage_benchmarks import job
from experiments.openalex_windows_20261024.scale_readout import load
import numpy as np
import sys


def diagnostics(name,method,panel,tag):
    score=ROOT/'scale-scores'/name/method/panel/'summary.json'
    ex=ROOT/'reports/scale-source-excess'/name/method/(panel+'.json')
    tile=ROOT/'tile-scores'/name/method/panel/'summary.json'
    job(tag+'-source-excess',[PYTHON,'-m',MODULE+'.score_diagnostics','excess',score],
        seconds=300,threads=2,memory=6,disk=.01,outputs=[ex],dependencies=[score],priority=31)
    job(tag+'-tile-score',[PYTHON,'-m',MODULE+'.score_diagnostics','tile',score],
        seconds=600,threads=4,memory=8,disk=.04,outputs=[tile],dependencies=[score,ROOT/'reports/score-diagnostics-qualification-v2.json'],priority=32)
    outputs=[score,ex,tile]
    if not panel.startswith('mixed-'):
        role='ref_heldout' if panel.startswith('heldout-') else 'proj_8m';n=int(panel.split('-')[1])
        source=ROOT/'data/density/openalex-denseon'/f'{role}-prefix{n}/complete.json'
        dr=ROOT/'registrations/scale-density'/name/method/(panel+'.json');out=ROOT/'reports/scale-density'/name/method/(panel+'.json')
        job(tag+'-density-admission',[PYTHON,'-m',MODULE+'.score_diagnostics','density',score],
            seconds=180,threads=1,memory=3,disk=.01,outputs=[dr],dependencies=[score,source],priority=33)
        job(tag+'-density',[PYTHON,'-m',MODULE+'.density_map',dr],
            seconds=600,threads=4,memory=8,disk=.01,outputs=[out],dependencies=[dr],priority=34)
        outputs.append(out)
    return outputs


def stage():
    rp=ROOT/'registrations/support-insertion-v1.json';r=read(rp);deps=[]
    for name in r['teachers']:
        for method in r['methods']:deps.extend(diagnostics(name,method,'heldout-1000000','diagnostics-'+name+'-'+method))
    comparisons=[]
    def compare(tag,control,candidates):
        cr=ROOT/'registrations/support-comparisons'/(tag+'.json');out=ROOT/'reports/support-comparisons'/(tag+'.json')
        immutable(cr,dict(control=str(control),candidates={k:str(v) for k,v in candidates.items()},output=str(out),parent_registration=bind(rp)))
        job('support-compare-'+tag,[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,disk=.02,
            outputs=[out],dependencies=[control,*candidates.values()],priority=30)
        comparisons.append(str(out));deps.append(out)
    def score(name,method):return ROOT/'scale-scores'/name/method/'heldout-1000000/summary.json'
    control='support2m-N2-metis512-s42-cold1000-s42'
    for method in r['methods']:
        compare('support-size-'+method,score(control,method),{name:score(name,method) for name in r['teachers'] if name!=control})
    for name in r['teachers']:
        compare('insertion-'+name,score(name,'mean1'),{method:score(name,method) for method in r['methods'] if method!='mean1'})
        if 'fermi' not in name:
            occ=name.replace('-cold1000-s42','-cold1000-fermi-u65536-s42')
            for method in r['methods']:compare('occupancy-'+name+'-'+method,score(name,method),{'occupancy':score(occ,method)})
    rr=ROOT/'registrations/support-frontier-readout-v1.json'
    immutable(rr,dict(status='registered',parent_registration=bind(rp),comparisons=comparisons,
        frontier='Nondominated in three fixed-budget means and negative mean source-distance excess; no weighted composite. Density,tile coverage,loading,tails and compute remain separate columns.',
        uncertainty='Paired identity-family2000-draw intervals for each planned support,occupancy and insertion comparison. Exploratory public-dev,pointwise,not multiplicity-adjusted.',
        interpretation='Actual training/support2M512 vs4M512 isolates support size at fixed tile count;4M512 vs4M1024 changes tile capacity. Fixed-edge recipe cost and coordinate fitted support are reported explicitly.',
        source=bind(Path(__file__)),registered_utc=now()))
    job('support-heldout-frontier-readout',[PYTHON,'-m',MODULE+'.support_readout','readout'],seconds=180,threads=2,memory=6,disk=.03,
        outputs=[ROOT/'reports/support-heldout-frontier-v1.json'],dependencies=deps,priority=30)
    vr=read(ROOT/'registrations/voxel8m-followup-v1.json')
    for i,name in enumerate(vr['teachers']):
        for n in [4000000,8000000]:diagnostics(name,'world_bce256_f32',f'projection-{n}',f'voxel8m-diagnostics-{i}-{n}')
        diagnostics(name,'world_bce256_f32','mixed-10000000',f'voxel8m-diagnostics-{i}-mixed')


def readout():
    rp=ROOT/'registrations/support-insertion-v1.json';r=read(rp);records=[];qualities=[]
    for name in r['teachers']:
        fit=read(ROOT/'fits'/name/'fit.json');p=read(fit['partition']['path'])
        for method in r['methods']:
            panel='heldout-1000000';sp=ROOT/'scale-scores'/name/method/panel/'summary.json';s,a=load(sp)
            ex=ROOT/'reports/scale-source-excess'/name/method/(panel+'.json');e=read(ex)
            dp=ROOT/'reports/scale-density'/name/method/(panel+'.json');d=read(dp)
            tp=ROOT/'tile-scores'/name/method/panel/'summary.json';t=read(tp)
            assert e['score']==t['global_score']==bind(sp) and d['status']=='complete'
            rec=dict(name=name,method=method,training_rows=fit['training_rows'],owners=p['realized_leaves'],
                score=bind(sp),global_recall=s['global_recall'],zero_fraction=(a['recall']==0).mean(axis=0).tolist(),
                recall_quantiles=np.quantile(a['recall'],[.05,.5,.95],axis=0).tolist(),
                source_distance_excess=dict(report=bind(ex),summary=e['summary']),density=dict(report=bind(dp),primary=d['density']['0.001'],
                    zero_map_radius=d['zero_map_radius_count'],zero_map_with_positive_source=d['zero_map_radius_with_positive_source_count']),
                tile=dict(report=bind(tp),recall=t['means'],coverage=t['source_neighbor_coverage'],loading=t['loaded_references']),
                fit_cost=dict(elapsed_seconds=fit['elapsed_seconds'],worker_seconds=fit.get('worker_seconds'),
                    anchor_passes=fit.get('anchor_passes'),fit_seconds=fit.get('fit_seconds')))
            qualities.append([*s['global_recall'][:3],-e['summary']['mean']]);records.append(rec)
    quality=np.asarray(qualities)
    for i,rec in enumerate(records):
        dominated=np.all(quality>=quality[i]-1e-14,axis=1)&np.any(quality>quality[i]+1e-14,axis=1)
        rec['nondominated_quality']=not dominated.any()
        rec['dominated_by']=[dict(name=records[j]['name'],method=records[j]['method']) for j in np.flatnonzero(dominated)]
    write(ROOT/'reports/support-heldout-frontier-v1.json',dict(status='complete',records=records,registration=bind(ROOT/'registrations/support-frontier-readout-v1.json'),
        recipe_registration=bind(rp),source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':{'stage':stage,'readout':readout}[sys.argv[1]]()
