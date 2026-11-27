"""Completion-driven admission of predeclared dependent work; never quality selection."""
from .common import *
from .jobs import spec,enqueue
from . import fits,evaluate,density,analyze,archive,coverage
import math,sys
REG=ROOT/'registrations/admissions-v1.json'

def dependency(path):return dict(path=str(path),status='complete')

def checked_sources(reg):return [b['path'] for b in read(reg)['sources']]

def endpoints(c,jobid):
    name=c['id'];after=[dependency(ROOT/'jobs'/jobid/'receipt.json')]
    j=spec('20-archive-'+name,MODULE+'.archive',['archive',name],threads=2,memory=2,seconds=900,disk=.6,outputs=[ROOT/'archives'/f'{name}.json'],card='U0',experiment='UC-B2-archive-v1',registration=archive.REG,sources=[archive.__file__],category='preparation');j['disk_by_volume_gib']={'/data':.6};enqueue(j,after)
    j=spec('12-project-'+name,MODULE+'.evaluate',['project',name],threads=4,memory=16,seconds=600,gpu=True,disk=.08,outputs=[SECONDARY/'projections'/name/'complete.json'],card='U4' if c['dimension']==3 else 'U5' if c.get('selection') else 'U3',experiment='UC-B2-evaluation-v1',registration=evaluate.REG,sources=checked_sources(evaluate.REG));j['priority']=0;j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(j,after)
    for u in sorted(set([323102,c['stop_update']])):
        target=ROOT/'scores'/f'{name}-u{u}.json'
        enqueue(spec(f'16-score-{name}-u{u}',MODULE+'.evaluate',['score',name,u],threads=4,memory=8,seconds=1800,disk=.02,outputs=[target],card='U4' if c['dimension']==3 else 'U5' if c.get('selection') else 'U3',experiment='UC-B2-evaluation-v1',registration=evaluate.REG,sources=checked_sources(evaluate.REG)),[dependency(SECONDARY/'projections'/name/'complete.json'),dependency(ROOT/'reports/evaluation-qualification-v1.json')])
        enqueue(spec(f'19-contrast-{name}-u{u}',MODULE+'.analyze',['compare',name,u],threads=2,memory=4,seconds=600,disk=.01,outputs=[ROOT/'contrasts'/f'{name}-u{u}.json'],card='U4' if c['dimension']==3 else 'U5' if c.get('selection') else 'U3',experiment='UC-B2-analysis-v1',registration=analyze.REG,sources=checked_sources(analyze.REG)),[dependency(target)])
    enqueue(spec('19-geometry-'+name,MODULE+'.analyze',['geometry',name],threads=2,memory=4,seconds=1800,disk=.01,outputs=[ROOT/'reports'/f'geometry-{name}.json'],card='U1',experiment='UC-B2-analysis-v1',registration=analyze.REG,sources=checked_sources(analyze.REG)),[dependency(SECONDARY/'projections'/name/'complete.json')])
    if c['dimension']==3:
        ds=c['dataset'];seconds=9000 if ds=='monet' else 2000;disk=1.08 if ds=='monet' else .24
        j=spec('15-density-project-'+name,MODULE+'.density',['project',name],threads=8,memory=16,seconds=seconds,disk=disk,outputs=[SECONDARY/'density'/name/'complete.json'],card='U6',experiment='UC-B2-density-v1',registration=density.REG,sources=checked_sources(density.REG));j['disk_by_volume_gib']={'/data':disk};enqueue(j,after)
        enqueue(spec('16-density-pilot-'+name,MODULE+'.density',['pilot',name],threads=4,memory=8,seconds=900,disk=.005,outputs=[ROOT/'reports'/f'density-pilot-{name}.json'],card='U6',experiment='UC-B2-density-v1',registration=density.REG,sources=checked_sources(density.REG)),[dependency(SECONDARY/'density'/name/'complete.json'),dependency(ROOT/'reports/evaluation-qualification-v1.json')])
        enqueue(spec('17-density-admit-'+name,MODULE+'.admissions',['density_stages',name],threads=1,memory=1,seconds=120,disk=.005,outputs=[ROOT/'reports'/f'density-admission-{name}.json'],card='U6',experiment='UC-B2-admissions-v1',registration=REG,sources=[__file__],category='preparation'),[dependency(ROOT/'reports'/f'density-pilot-{name}.json')])

def density_stages(name):
    r=read(REG);checked(r['source']);p=ROOT/'reports'/f'density-pilot-{name}.json';pilot=read(p);assert pilot['status']=='complete'
    fit=read(SECONDARY/'fits'/name/'fit.json');ds=fit['cell']['dataset'];truth=read(PREV/'data'/ds/'density-truth-v1/complete.json');records=[]
    for key,v in truth['records'].items():
        refs=v['references'];policy=v['policy'];seconds=math.ceil(max(1,pilot['rank_and_dual_score_seconds'])*4*(refs/1e6)*math.log2(max(2,refs))/math.log2(1e6)*2.5+180)
        identity=f'{name}-{policy}-r{refs}';reg=ROOT/'registrations'/f'density-{identity}.json'
        immutable(reg,dict(status='registered',parent=bind(density.REG),calibration=bind(p),full_bound_seconds=seconds,threads=4,memory_gib=32 if refs>16000000 else 12,selection='All frozen reference tiers; time-only forecast. Ordinary live budget/deadline admission remains authoritative.',created_utc=now()))
        target=ROOT/'density-scores'/f'{identity}.json'
        enqueue(spec('18-density-'+identity,MODULE+'.density',['score',name,policy,refs],threads=4,memory=32 if refs>16000000 else 12,seconds=seconds,disk=.03,outputs=[target],card='U6',experiment='UC-B2-density-v1',registration=reg,sources=checked_sources(density.REG)),[dependency(ROOT/'reports/evaluation-qualification-v1.json')])
        enqueue(spec('19-density-contrast-'+identity,MODULE+'.analyze',['density_compare',name,policy,refs],threads=2,memory=4,seconds=600,disk=.01,outputs=[ROOT/'reports'/f'density-contrast-{identity}.json'],card='U6',experiment='UC-B2-analysis-v1',registration=analyze.REG,sources=checked_sources(analyze.REG)),[dependency(target)])
        records.append(dict(reference_policy=policy,references=refs,wall_bound_seconds=seconds,registration=bind(reg)))
    immutable(ROOT/'reports'/f'density-admission-{name}.json',dict(status='complete',pilot=bind(p),stages=records,completed_utc=now()))

def coverage_fit(ds):
    r=read(REG);checked(r['source']);selection=ROOT/'data'/ds/'coverage-selection-v1.json';sel=read(selection);folder=SECONDARY/'graphs'/f'{ds}-coverage-1000000';fr=read(folder/'fuzzy.json');gr=read(folder/'graph.json');assert fr['status']==gr['status']=='complete'
    assert gr['gate_passed'];name=f'{ds}-coverage1000000-w1024-d2-s42';baseline=PREV_SECONDARY/'fits'/f'{ds}-A1000000-w1024-d2-s42'/'fit.json'
    c=dict(id=name,dataset=ds,n=1000000,width=1024,dimension=2,parameter_count=3545346,stop_update=650874,selection=bind(selection),training_role_binding=gr['training_role'],fuzzy=bind(folder/'fuzzy.json'),baseline_fit=bind(baseline))
    reg=ROOT/'registrations'/f'coverage-fit-{ds}-v1.json';sources=read(fits.REG)['sources'];forecast=dict(fit_seconds_bound=4800,peak_new_disk_gib=.85,memory_gib=24)
    immutable(reg,dict(status='registered',experiment_id='UC-B2-U5-coverage1M-v1',campaign=bind(ROOT/'campaign.json'),parent=bind(coverage.REG),sources=sources,roles={ds:bind(PREV/'data'/ds/'roles.json')},cells=[c],source_graph_quality=bind(folder/'graph.json'),actual_selection=bind(selection),forecast=forecast,hypothesis='Fixed-size coverage selection improves previously poorly represented source regions while revealing any common-region tradeoff.',controls='Same small2D body, exact baseline initial weights,650874 successful-update schedule, quarter-support window and graph algorithm/qualification. Input selection changes graph targets and sampled neighborhoods as consequences.',scope='1M optimized rows selected using4M training-candidate source metadata, compared with retained random1M; not an information-matched1M contrast.',created_utc=now()))
    j=spec('11-fit-'+name,MODULE+'.fits',['run',name,str(reg)],threads=4,memory=24,seconds=4800,gpu=True,disk=.85,fit=True,outputs=[SECONDARY/'fits'/name/'fit.json'],card='U5',experiment='UC-B2-U5-coverage1M-v1',registration=reg,sources=[b['path'] for b in sources]);j['priority']=20;j['disk_by_volume_gib']={'/data':.85};j['env']={'NVIDIA_TF32_OVERRIDE':'0','CUBLAS_WORKSPACE_CONFIG':':4096:8'};enqueue(j)
    endpoints(c,j['id'])
    immutable(ROOT/'reports'/f'coverage-fit-admission-{ds}-v1.json',dict(status='complete',registration=bind(reg),live_scheduler_must_still_admit=True,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
