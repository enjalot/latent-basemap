"""Fixed roster of remaining4M and hierarchy geometry/purity contrasts."""
from .common import *
from .global_structure_core import family_summary
from .region_purity_contrasts import paired
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import numpy as np
import sys


REG=ROOT/'registrations/diagnostic-contrast-extension-v1.json'
KIND_DIR={'geometry':'global-structure-maps','purity':'region-purity-maps'}


def canonical(ds,method,n):
    return dict(dataset=ds,family='canonical_benchmark',model=method,training_support_rows=n,reference_panel='ref-heldout')


def local(n,suffix=''):
    name='reference'+('1m' if n==1000000 else '4m')+'-N2-fixed512-cold1000-fermi-u65536-s42'+suffix
    return dict(dataset='openalex-denseon',model=name,placement='querygeometry_source15_r1',reference_count=n)


def register():
    ds=sorted(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']);roster=[]
    def add(kind,label,a,b):
        assert a['dataset']==b['dataset']
        roster.append(dict(index=len(roster),kind=kind,label=label,dataset=a['dataset'],control=a,candidate=b))
    for dataset in ds:
        for method in ['N2','U2-d','U2-n60']:
            if (dataset,method)!=('openalex-denseon','N2'):
                add('canonical_training_size',method+' 4M minus 2M',canonical(dataset,method,2000000),canonical(dataset,method,4000000))
        for method in ['U2-d','U2-n60']:
            add('canonical_method',method+' minus N2 at4M',canonical(dataset,'N2',4000000),canonical(dataset,method,4000000))
    for candidate,control in [('N3','N2'),('U3-d','U2-d')]:
        add('canonical_training_size',candidate+' 4M minus 2M',canonical('openalex-denseon',candidate,2000000),canonical('openalex-denseon',candidate,4000000))
        add('canonical_dimension',candidate+' minus '+control+' at4M',canonical('openalex-denseon',control,4000000),canonical('openalex-denseon',candidate,4000000))
    for n in [1000000,4000000]:
        for budget in ['b0005','b0010']:
            metis=local(n,'-bestbasis-'+budget+'-d2');ppr=local(n,'-pagerank-'+budget+'-d2');portfolio=local(n,'-portfolio-'+budget+'-d2')
            add('adaptive_hierarchy','portfolio '+budget+' at'+str(n),local(n),portfolio)
            if n==4000000:add('adaptive_hierarchy','pagerank '+budget+' at'+str(n),local(n),ppr)
            add('adaptive_proposal_family','pagerank minus METIS '+budget+' at'+str(n),metis,ppr)
            add('adaptive_proposal_family','portfolio minus METIS '+budget+' at'+str(n),metis,portfolio)
            add('adaptive_proposal_family','portfolio minus pagerank '+budget+' at'+str(n),ppr,portfolio)
    assert len(roster)==61
    dependencies=[Path(__file__).with_name(name) for name in ['global_structure_core.py','region_purity_contrasts.py']]
    immutable(REG,dict(status='registered',roster=roster,producer=bind(Path(__file__)),metric_cores=[bind(p) for p in dependencies],
        existing_geometry_roster=bind(ROOT/'registrations/global-structure-contrasts-v1.json'),
        existing_purity_roster=bind(ROOT/'registrations/region-purity-contrasts-v1.json'),
        scope='Add all missing canonical2M-to4M support/method/dimension pairs and the completed fixed-hierarchy portfolio/PageRank comparisons. No outcome-based inclusion, new gate or composite.',
        uncertainty='Exploratory public-development paired pointwise identity-family intervals, conditional on fixed reference pairs or frozen codebooks and source panels. Not fit-seed, reference-sampling, dataset, codebook or adaptive-selection uncertainty.',
        protected_roles_opened=False,registered_utc=now()))
    print('EXTENSION ROSTER',len(roster),'pairs, geometry and region purity')


def sweep():
    reg=read(REG);assert reg['producer']==bind(Path(__file__))
    added=waiting=retained=0
    for kind,directory in KIND_DIR.items():
        maps=[(p,read(p)) for p in (ROOT/'registrations'/directory).glob('*.json')]
        for c in reg['roster']:
            target=ROOT/'registrations/diagnostic-contrast-extension'/f"{c['index']:03d}.{kind}.json"
            if target.exists():retained+=1;continue
            choices=[]
            for side in ['control','candidate']:
                hits=[(p,m) for p,m in maps if all(m.get(k)==v for k,v in c[side].items())]
                assert len(hits)<=1,(kind,c['label'],side,len(hits))
                if hits:choices.append(hits[0])
            if len(choices)!=2:waiting+=1;continue
            (ap,a),(bp,b)=choices
            for key in ['dataset','reference_count','reference_role','reference_ids_set_sha256','full_query_ids_sha256']:
                assert a[key]==b[key],(kind,key,c['label'])
            if kind=='geometry':assert a['source_views']['whole_reference']==b['source_views']['whole_reference']
            else:assert a['source_agreement']==b['source_agreement'] and a['registration']==b['registration']
            output=ROOT/'reports/diagnostic-contrast-extension'/f"{c['index']:03d}.{kind}.json"
            immutable(target,dict(status='registered',roster=bind(REG),comparison=c,metric=kind,
                control_registration=bind(ap),candidate_registration=bind(bp),control_report=a['output'],candidate_report=b['output'],
                output=str(output),source=bind(Path(__file__)),registered_utc=now()))
            identifier=f"diagnostic-contrast-extension-{c['index']:03d}-{kind}-v1"
            job(identifier,[PYTHON,'-m',MODULE+'.diagnostic_contrast_extension','run',target],seconds=120,threads=1,memory=3,disk=.003,
                outputs=[output],dependencies=[target,a['output'],b['output']],priority=95)
            validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'));added+=1
    print(json.dumps(dict(added=added,retained=retained,waiting_for_score_bound_map_registrations=waiting)))


def geometry(a,b):
    assert a['columns']==b['columns']
    av=next(v for v in a['views'] if v['view']=='whole_reference');bv=next(v for v in b['views'] if v['view']=='whole_reference')
    assert av['source']==bv['source'] and av['selected_query_ids_sha256']==bv['selected_query_ids_sha256']
    assert bind(av['source']['path'])==av['source'];s=read(av['source']['path'])
    bindings=[av['per_query'],bv['per_query'],s['arrays']['query_positions'],s['metadata']['groups']]
    for binding in bindings:assert bind(binding['path'])==binding
    x,y,positions,allgroups=[np.load(v['path']) for v in bindings];assert x.shape==y.shape==(256,len(a['columns']))
    result=family_summary(y-x,allgroups[positions])
    np.testing.assert_allclose(result['mean'],np.asarray(bv['family_summary']['mean'])-np.asarray(av['family_summary']['mean']),atol=2e-15,rtol=0,equal_nan=True)
    return dict(source=av['source'],columns=a['columns'],control_mean=av['family_summary']['mean'],
        candidate_mean=bv['family_summary']['mean'],paired_difference=result)


def purity(a,b,dataset):
    for key in ['source_agreement','source_panel','query_positions','query_ids_sha256','query_count','reference_count','vocabularies','budget_labels','requested_budgets']:
        assert a[key]==b[key],key
    md=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets'][dataset]
    bindings=[a['per_query_map_agreement'],b['per_query_map_agreement'],a['source_panel'],a['query_positions'],md['groups']]
    for binding in bindings:assert bind(binding['path'])==binding
    x,y,source,positions,allgroups=[np.load(v['path']) for v in bindings]
    assert x.shape==y.shape==source.shape==(128,len(a['budget_labels']),len(a['vocabularies']))
    result=paired(x,y,source,allgroups[positions])
    np.testing.assert_allclose(result['estimates'][0],np.asarray(b['map_mean_agreement'])-np.asarray(a['map_mean_agreement']),atol=2e-15,rtol=0)
    return dict(source_panel=a['source_panel'],query_positions=a['query_positions'],vocabularies=a['vocabularies'],budget_labels=a['budget_labels'],
        control_map_over_source=a['map_over_source'],candidate_map_over_source=b['map_over_source'],paired=result)


def run(path):
    r=read(path);reg=read(REG);assert r['roster']==bind(REG) and reg['producer']==bind(Path(__file__)) and r['source']==bind(Path(__file__))
    for binding in reg['metric_cores']:assert bind(binding['path'])==binding
    a,b=read(r['control_report']),read(r['candidate_report'])
    assert a['status']==b['status']=='complete' and a['registration']==r['control_registration'] and b['registration']==r['candidate_registration']
    result=geometry(a,b) if r['metric']=='geometry' else purity(a,b,r['comparison']['dataset'])
    immutable(r['output'],dict(status='complete',registration=bind(path),comparison=r['comparison'],metric=r['metric'],
        control=bind(r['control_report']),candidate=bind(r['candidate_report']),result=result,uncertainty=reg['uncertainty'],
        protected_roles_opened=False,source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':{'register':register,'sweep':sweep,'run':run}[sys.argv[1]](*sys.argv[2:])
