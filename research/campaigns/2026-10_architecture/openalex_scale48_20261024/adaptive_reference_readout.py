"""Evaluate the registered reference-only hierarchy gate on independent queries."""
from .common import *
from .stage_benchmarks import job
from experiments.benchmark_20261019.review_development_reports import bootstrap
from experiments.tile_zoom_round2_20261022.sources import catalog
from experiments.openalex_windows_20261024.scale_readout import array
import numpy as np
import sys


def stage():
    rp=ROOT/'registrations/round03-reference-best-basis-v1.json';r=read(rp)
    parent=read(r['parent']['path'])['name'];method='querygeometry_source15_r1';panel='heldout-1000000'
    control=ROOT/'scores'/parent/method/panel/'summary.json'
    candidates={arm:str(ROOT/'scores'/name/method/panel/'summary.json') for arm,name in r['names'].items()}
    comp=ROOT/'reports/round03-reference-best-basis-comparison-v1.json'
    cr=ROOT/'registrations/round03-reference-best-basis-comparison-v1.json'
    immutable(cr,dict(control=str(control),candidates=candidates,output=str(comp),parent_registration=bind(rp)))
    job('r03-reference-best-basis-comparison',[PYTHON,'-m',MODULE+'.reference_comparison',cr],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[comp],dependencies=[control,*candidates.values()],priority=30)
    source=ROOT/'data/density/openalex-denseon/ref_heldout-prefix1000000/complete.json'
    for arm,name in r['names'].items():
        fp=ROOT/'fits'/name/'fit.json';out=ROOT/'reports/source-excess'/name/(method+'.json')
        job('r03-reference-best-basis-excess-'+arm,[PYTHON,'-m',MODULE+'.source_excess',candidates[arm],out],
            seconds=300,threads=2,memory=8,disk=.01,outputs=[out],dependencies=[candidates[arm]],priority=31)
        dr=ROOT/'registrations/density'/f'{name}.json';density=ROOT/'reports/density'/f'{name}.json'
        job('r03-reference-best-basis-density-admit-'+arm,[PYTHON,'-m',MODULE+'.density_stage',fp,source,dr,density],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[dr],dependencies=[fp,source],priority=33)
        job('r03-reference-best-basis-density-'+arm,[PYTHON,'-m',MODULE+'.density_map',dr],
            seconds=300,threads=4,memory=6,disk=.01,outputs=[density],dependencies=[dr],priority=34)
    tiles=[ROOT/'tile-scores'/name/method/panel/'summary.json' for name in [parent,*r['names'].values()]]
    result=ROOT/'reports/round03-reference-best-basis-gate-v1.json'
    job('r03-reference-best-basis-gate',[PYTHON,'-m',MODULE+'.adaptive_reference_readout','readout'],
        seconds=180,threads=2,memory=5,disk=.02,outputs=[result],dependencies=[comp,*tiles],priority=30)


def readout():
    rp=ROOT/'registrations/round03-reference-best-basis-v1.json';r=read(rp)
    cp=ROOT/'reports/round03-reference-best-basis-comparison-v1.json';comp=read(cp)
    parent=read(r['parent']['path'])['name'];method='querygeometry_source15_r1';panel='heldout-1000000'
    path=lambda name:ROOT/'tile-scores'/name/method/panel/'summary.json'
    control=read(path(parent));cc=array(control['arrays']['coverage']);groups=array(catalog()['openalex-denseon']['query_roles']['dev_queries']['groups'])
    records=[]
    for row in comp['records']:
        arm=row['name'];name=r['names'][arm];tile=read(path(name));fit=read(ROOT/'fits'/name/'fit.json')
        assert tile['status']=='complete' and fit['query_rows_in_selection']==0
        for key in ['query_ids_sha256','reference_ids_set_sha256','truth']:assert tile['identity'][key]==control['identity'][key]
        coverage=array(tile['arrays']['coverage']);delta=coverage-cc
        ratio=tile['loaded_references']['mean']/control['loaded_references']['mean']
        checks=dict(mean_loading_reduction_at_least_5pct=bool(ratio<=.95),
            global_B15_paired_lower_at_least_minus_002=bool(row['ci95'][0][0]>=-.002),
            global_B2000_paired_lower_at_least_minus_005=bool(row['ci95'][2][0]>=-.005),
            mean_tile_coverage_loss_at_most_02=bool(delta.mean()>=-.02))
        records.append(dict(arm=arm,name=name,global_comparison=row,
            tile_score=bind(path(name)),tile_means=tile['means'],tile_zero_fraction=tile['zero_fraction'],
            loaded_references=tile['loaded_references'],mean_loading_ratio=ratio,
            coverage=tile['source_neighbor_coverage'],coverage_difference=float(delta.mean()),
            coverage_difference_ci95=bootstrap(delta,groups).tolist(),
            leaves=read(fit['partition']['path'])['realized_leaves'],reference_tree_decision=fit['decision'],
            gate_checks=checks,advance_gate=all(checks.values())))
    write(ROOT/'reports/round03-reference-best-basis-gate-v1.json',dict(status='complete',registration=bind(rp),
        paired_comparison=bind(cp),control_tile=bind(path(parent)),records=records,
        gate_note='Registered mean-loading/mean-coverage limits and paired pointwise global-recall lower bounds. Coverage interval is diagnostic; no post-hoc threshold change.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':{'stage':stage,'readout':readout}[sys.argv[1]]()
