"""Prospective paired contrasts for the matched actual-support transfer."""
from .common import *
from .support_reference_transfer import CASES,paths
from .support_reference_evaluation import names,ARMS,GEOMETRY,PRIMARY,REG as EXPERIMENT
from .stage_benchmarks import job
from .canonical_density_contrasts import paired
import numpy as np
import sys

REG=ROOT/'registrations/matched-support-reference-comparisons-v1.json'
ADMITTED=ROOT/'reports/matched-support-reference-comparisons-admitted-v1.json'
BASE=ROOT/'reports/support-reference-comparisons'


def score(name,panel,method):return ROOT/'scores'/name/method/panel/'summary.json'
def density(name):return ROOT/'reports/density'/(name+'.json')


def stage():
    retrieval=[];densities=[]
    def add(label,axis,control,candidates):
        retrieval.append(dict(index=len(retrieval),label=label,axis=axis,control=str(control),candidates={k:str(v) for k,v in candidates.items()}))
    def add_density(label,axis,control,candidate):
        densities.append(dict(index=len(densities),label=label,axis=axis,control=str(density(control)),candidate=str(density(candidate))))
    for support,count in CASES:
        c=paths(support,count);nn=names(c)
        for name in nn:
            add(name+': line search versus geometry','independent_query_rule',score(name,c['panel'],GEOMETRY),
                {m:score(name,c['panel'],m) for m in ['querylines8_s1',PRIMARY]})
        for method in [GEOMETRY,PRIMARY]:
            add(c['tag']+': occupancy '+method,'occupancy_refinement',score(c['cold'],c['panel'],method),
                {'occupancy':score(c['occupancy'],c['panel'],method)})
            for arm,name in zip(ARMS,nn[2:]):
                add(c['tag']+': portfolio '+arm+' '+method,'adaptive_window_policy',score(c['occupancy'],c['panel'],method),
                    {arm:score(name,c['panel'],method)})
        add_density(c['tag']+': occupancy','occupancy_refinement',c['cold'],c['occupancy'])
        for arm,name in zip(ARMS,nn[2:]):add_density(c['tag']+': portfolio '+arm,'adaptive_window_policy',c['occupancy'],name)
    for count in [1000000,4000000]:
        a,b=paths(2,count),paths(4,count)
        for policy,left,right in zip(['cold','occupancy',*ARMS],names(a),names(b)):
            for method in [GEOMETRY,PRIMARY]:
                add(f'{count}: support4M minus2M {policy} {method}','source_support_doubling',score(left,a['panel'],method),
                    {'support4m':score(right,b['panel'],method)})
            add_density(f'{count}: support4M minus2M {policy}','source_support_doubling',left,right)
    assert len(retrieval)==56 and len(densities)==20
    immutable(REG,dict(status='registered',experiment=bind(EXPERIMENT),source=bind(Path(__file__)),
        retrieval_comparisons=retrieval,density_comparisons=densities,
        interpretation='Two matched support sizes estimate a doubling contrast,not a scaling law.1Mheldout versus4Mprojectionare separate populations andnever used as anested slope. Allfivequerymethods andallsixglobalbudgetsremain inmap tables;paired primarycontrasts usegeometry andtwo-sweep placement,withbothsweepcheckpoints comparedtoowngeometry.',
        uncertainty='2000pointwise identity-family draws forretrieval;2000pairedIID-anchor draws with freshranks fordensity. Prior method selection,multiplecomparisons andoptimizerseed variation arenot covered.',
        density_mask='Same source-only epsilon.001 mask,first8000eligible source anchors. Allfour epsilon andanchor-policy diagnostics remain separate.',
        metrics=[bind(Path(__file__).with_name(m+'.py')) for m in ['reference_comparison','canonical_density_contrasts']],
        protected_roles_opened=False,registered_utc=now()))
    deps=[ROOT/'reports/support-reference-query-admissions'/(name+'.json') for s,n in CASES for name in names(paths(s,n))]
    job('matched-support-comparisons-admit',[PYTHON,'-m',MODULE+'.support_reference_comparisons','admit'],
        seconds=180,threads=1,memory=2,disk=.02,outputs=[ADMITTED],dependencies=[REG,*deps],priority=35)
    print('Registered56retrieval and20density contrasts before new support-transfer outcomes.',flush=True)


def admit():
    r=read(REG);assert r['source']==bind(Path(__file__))
    for c in r['retrieval_comparisons']:
        rp=ROOT/'registrations/support-reference-comparisons'/f"retrieval-{c['index']:02d}.json"
        out=BASE/f"retrieval-{c['index']:02d}.json"
        immutable(rp,dict(c,output=str(out),parent_registration=bind(REG)))
        job(f"matched-support-retrieval-contrast-{c['index']:02d}",[PYTHON,'-m',MODULE+'.reference_comparison',rp],
            seconds=600,threads=2,memory=4,disk=.02,outputs=[out],dependencies=[c['control'],*c['candidates'].values()],priority=95)
    for c in r['density_comparisons']:
        out=BASE/f"density-{c['index']:02d}.json"
        job(f"matched-support-density-contrast-{c['index']:02d}",[PYTHON,'-m',MODULE+'.support_reference_comparisons','density_pair',c['index']],
            seconds=600,threads=1,memory=3,disk=.01,outputs=[out],dependencies=[c['control'],c['candidate']],priority=95)
    immutable(ADMITTED,dict(status='complete',registration=bind(REG),source=bind(Path(__file__)),completed_utc=now()))


def density_pair(index):
    reg=read(REG);assert reg['source']==bind(Path(__file__))
    for b in reg['metrics']:assert bind(b['path'])==b
    c=reg['density_comparisons'][int(index)];a,b=[read(c[k]) for k in ['control','candidate']]
    assert a['status']==b['status']=='complete' and a['source_radii']==b['source_radii'] and a['reference_count']==b['reference_count']
    source=read(a['source_radii']['path']);assert bind(a['source_radii']['path'])==a['source_radii']
    def array(binding):assert bind(binding['path'])==binding;return np.load(binding['path'],mmap_mode='r')
    h=array(source['radii']);x=array(a['map_radii']);y=array(b['map_radii']);ids=array(source['ids'])
    assert h.shape==x.shape==y.shape==ids.shape
    for d in [a,b]:assert bind(d['registration']['path'])==d['registration'] and read(d['registration']['path'])['coordinates']==d['coordinates']
    chosen=np.flatnonzero(h>.001)[:8000];value=paired(h[chosen],x[chosen],y[chosen])
    for d,estimate in zip([a,b],value['estimates'][:2]):
        if estimate is not None:np.testing.assert_allclose(estimate,d['density']['0.001']['spearman'],rtol=0,atol=1e-14)
    immutable(BASE/f'density-{int(index):02d}.json',dict(status='complete',comparison=c,registration=bind(REG),
        control=bind(c['control']),candidate=bind(c['candidate']),source_radii=a['source_radii'],paired=value,
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':{'stage':stage,'admit':admit,'density_pair':density_pair}[sys.argv[1]](*sys.argv[2:])
