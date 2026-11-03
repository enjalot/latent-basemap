"""Reuse the fixed source-radius panels for every support/work control."""
from .common import *
from .jobs import enqueue,spec
from . import dose_score,common_horizon,rank_sampling
from experiments.openalex_scale48_20261024 import density_map
from experiments.metrics import density_v3
import sys
import numpy as np

REG=ROOT/'registrations/neural-control-density-v1.json'
BASE=ROOT/'scores/neural-density-v1'
REPORT=ROOT/'reports/neural-control-density-v1.json'


def register():
    cells=[]
    for c in read(dose_score.REG)['cells']:
        cells.append(dict(key=dose_score.name(c),support=c['support'],
            fit=c['fit_receipt']['path'] if c['reuse'] else c['fit_receipt_path']))
    for c in read(common_horizon.REG)['cells']:
        cells.append(dict(key=f"prefix{c['support']//1000000}m",support=c['support'],fit=c['fit_receipt_path']))
    for c in read(rank_sampling.REG)['cells']:
        cells.append(dict(key=c['key'],support=c['support'],fit=c['fit_receipt_path']))
    sources={}
    for role,n in [('train_2m',2000000),('train_4m',4000000),('ref_heldout',1000000)]:
        path=PRIOR/'data/density/openalex-denseon'/f'{role}-prefix{n}/complete.json'
        s=read(path);assert s['status']=='complete' and s['reference_count']==n and s['core']==bind(density_v3.__file__)
        sources[role]=bind(path)
    immutable(REG,dict(status='registered',source=bind(__file__),producer=bind(density_map.__file__),
        metric=bind(density_v3.__file__),sources=sources,cells=cells,
        training_registrations=[bind(dose_score.REG),bind(common_horizon.REG),bind(rank_sampling.REG)],
        metric_scope='Reuse identical source-only anchor pools, mean15-neighbor radii, epsilon eligibility and density-v3 arithmetic. Report common heldout1M and each fitted support separately; different training universes are not a paired sample-size contrast.',
        uncertainty='Descriptive density diagnostics and source-only epsilon sensitivity. Query recall confidence intervals do not apply to density correlation or training-seed variation.',
        stopping='Every registered neural cell, including historical diagonal controls; no density-based model selection.',registered_utc=now()))
    for c in cells:
        for role in ['train','ref_heldout']:
            name=c['key']+'-'+role
            enqueue(spec('neural-density-'+name+'-v1',MODULE+'.neural_density',['run',c['key'],role],
                threads=4,memory=6,seconds=600,disk=.01,outputs=[BASE/c['key']/(role+'.json')]),
                dependencies=[{**bind(REG),'status':'registered'},dict(path=c['fit'],status='complete')])
    enqueue(spec('neural-density-report-v1',MODULE+'.neural_density',['report'],threads=1,memory=2,
        seconds=180,disk=.01,outputs=[REPORT]),dependencies=[
            dict(path=str(BASE/c['key']/(role+'.json')),status='complete') for c in cells for role in ['train','ref_heldout']])
    print('Registered density diagnostics for ten neural control maps',flush=True)


def run(key,role):
    from experiments.benchmark_20261019.truth_roles import _role_arrays
    r=read(REG);assert r['source']==bind(__file__) and r['producer']==bind(density_map.__file__) and r['metric']==bind(density_v3.__file__)
    c=next(v for v in r['cells'] if v['key']==key);fit=read(c['fit']);assert fit['status']=='complete'
    assert role in ['train','ref_heldout'];source_role=f"train_{c['support']//1000000}m" if role=='train' else role
    sp=checked(r['sources'][source_role]);source=read(sp);manifest=checked(source['role_manifest'])
    rows,ids,rowpath,idpath=_role_arrays(manifest,read(manifest),source_role)
    contract=fit['binding']['source_store_identity'];value=fit['inference_roles'][role]
    assert contract['role_store_rows_file_sha256'][role]==sha(rowpath)
    assert contract['role_id_file_sha256'][role]==sha(idpath)
    assert sha(value['ids_path'])==value['ids_sha256'];np.testing.assert_array_equal(np.load(value['ids_path']),ids)
    b={k:value['coordinates'][k] for k in ['path','sha256']};xy=np.load(checked(b),mmap_mode='r')
    assert xy.shape==(len(ids),2) and len(ids)==source['reference_count']
    output=BASE/key/(role+'.json');admission=BASE/key/(role+'-admission.json')
    immutable(admission,dict(coordinates=b,source_radii=str(sp),source_radii_binding=bind(sp),output=str(output),
        fit=bind(c['fit']),registration=bind(REG),role=role,role_ids=bind(idpath),source_rows=bind(rowpath),
        exact_ordered_identity_verified=True,producer=bind(density_map.__file__)))
    density_map.run(str(admission))
    print('Neural density complete',key,role,flush=True)


def report():
    r=read(REG);records=[];values={}
    for cell in r['cells']:
        scores={}
        for role in ['train','ref_heldout']:
            path=BASE/cell['key']/(role+'.json');d=read(path);assert d['status']=='complete'
            scores[role]=dict(report=bind(path),primary=d['density']['0.001'],zero_radius_count=d['zero_map_radius_count'])
        records.append(dict(condition=cell['key'],support=cell['support'],fit=bind(cell['fit']),scores=scores))
        values[cell['key']]=scores['ref_heldout']['primary'].get('spearman')
    pairs={
        'factorial_support_low':('n4m-u323102','n2m-u323102'),
        'factorial_support_high':('n4m-u650874','n2m-u650874'),
        'factorial_work_2m':('n2m-u650874','n2m-u323102'),
        'factorial_work_4m':('n4m-u650874','n4m-u323102'),
        'schedule_stretch_2m':('prefix2m','n2m-u323102'),
        'schedule_stretch_4m':('prefix4m','n4m-u323102'),
        'continuation_2m':('n2m-u650874','prefix2m'),
        'continuation_4m':('n4m-u650874','prefix4m'),
        'support_fixed_sampler':('n4m-w500k-step','n2m-w500k-step'),
        'window_fixed_support':('n4m-w1000k-step','n4m-w500k-step'),
        'cadence_fixed_support':('n4m-w1000k-epoch','n4m-w1000k-step'),
    }
    contrasts={k:dict(candidate=a,control=b,heldout1m_spearman_change=values[a]-values[b] if values[a] is not None and values[b] is not None else None)
        for k,(a,b) in pairs.items()}
    immutable(REPORT,dict(status='complete',registration=bind(REG),cells=records,contrasts=contrasts,
        metric_scope=r['metric_scope'],uncertainty=r['uncertainty'],completed_utc=now()))
    print('Neural control density report complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
