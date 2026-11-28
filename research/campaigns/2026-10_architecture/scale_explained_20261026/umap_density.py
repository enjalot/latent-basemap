"""Fixed source-radius density readouts for UMAP window and work controls."""
from .common import *
from .jobs import enqueue,spec
from . import umap_evaluation,umap_work_evaluation
from experiments.openalex_scale48_20261024 import density_map
from experiments.metrics import density_v3
import sys
import numpy as np

REG=ROOT/'registrations/umap-control-density-v1.json'
BASE=ROOT/'scores/umap-density-v1'
REPORT=ROOT/'reports/umap-control-density-v1.json'


def register():
    conditions=read(umap_evaluation.REG)['conditions']+read(umap_work_evaluation.REG)['conditions'];sources={}
    for dataset in ['openalex-denseon','jina-fineweb-en']:
        sources[dataset]={}
        for role,n in [('train_2m',2000000),('train_4m',4000000),('ref_heldout',1000000)]:
            p=PRIOR/'data/density'/dataset/f'{role}-prefix{n}/complete.json';d=read(p)
            assert d['status']=='complete' and d['reference_count']==n and d['core']==bind(density_v3.__file__)
            sources[dataset][role]=bind(p)
    immutable(REG,dict(status='registered',source=bind(__file__),producer=bind(density_map.__file__),metric=bind(density_v3.__file__),
        conditions=conditions,sources=sources,evaluations=[bind(umap_evaluation.REG),bind(umap_work_evaluation.REG)],
        scope='Unchanged source-only anchor pools and density-v3 arithmetic, with all four epsilon masks. Common heldout1M is comparable across support sizes; fitted-support density uses different reference universes and is reported separately. Descriptive diagnostics, not independent evidence about seeds or calibrated correlation intervals.',registered_utc=now()))
    for c in conditions:
        for role in ['train','ref_heldout']:
            deps=[{**bind(REG),'status':'registered'},dict(path=c['fit'],status='complete')]
            if role=='ref_heldout':deps.append(dict(path=c['projection'],status='complete'))
            enqueue(spec('umap-density-'+c['id']+'-'+role,MODULE+'.umap_density',['run',c['id'],role],
                threads=4,memory=6,seconds=600,disk=.01,outputs=[BASE/c['id']/(role+'.json')]),dependencies=deps)
    enqueue(spec('umap-control-density-report-v1',MODULE+'.umap_density',['report'],threads=1,memory=2,
        seconds=180,disk=.01,outputs=[REPORT]),dependencies=[dict(path=str(BASE/c['id']/(role+'.json')),status='complete')
            for c in conditions for role in ['train','ref_heldout']])
    print('Registered fixed-panel density for twelve UMAP maps',flush=True)


def run(key,role):
    from experiments.benchmark_20261019.truth_roles import _role_arrays
    r=read(REG);assert r['source']==bind(__file__) and r['producer']==bind(density_map.__file__) and r['metric']==bind(density_v3.__file__)
    c=next(v for v in r['conditions'] if v['id']==key);fit=read(c['fit']);assert fit['status']=='complete'
    assert role in ['train','ref_heldout'];source_role=f"train_{c['support']//1000000}m" if role=='train' else role
    sp=checked(r['sources'][c['dataset']][source_role]);source=read(sp);mp=checked(source['role_manifest'])
    rows,ids,rowpath,idpath=_role_arrays(mp,read(mp),source_role);contract=fit['role_contract']
    assert contract['role_store_rows_file_sha256'][role]==sha(rowpath) and contract['role_id_file_sha256'][role]==sha(idpath)
    identity=fit['role_identity'][role];assert sha(identity['ids_path'])==identity['ordered_ids_sha256']
    np.testing.assert_array_equal(np.load(identity['ids_path']),ids)
    if role=='train':coordinate=fit['coordinates']['train']
    else:
        p=read(c['projection']);assert p['status']=='complete'
        assert p.get('fit_receipt_sha256')==sha(c['fit']) or p.get('fit')==bind(c['fit'])
        coordinate=p['projection_roles'][role]
    binding={k:coordinate[k] for k in ['path','sha256']};xy=np.load(checked(binding),mmap_mode='r')
    assert xy.shape==(source['reference_count'],2) and len(ids)==len(xy)
    admission=BASE/key/(role+'-admission.json');output=BASE/key/(role+'.json')
    immutable(admission,dict(coordinates=binding,source_radii=str(sp),source_radii_binding=bind(sp),output=str(output),
        registration=bind(REG),fit=bind(c['fit']),role=role,role_ids=bind(idpath),source_rows=bind(rowpath),
        exact_ordered_identity_verified=True))
    density_map.run(str(admission));print('UMAP density complete',key,role,flush=True)


def report():
    r=read(REG);records=[]
    for c in r['conditions']:
        scores={}
        for role in ['train','ref_heldout']:
            p=BASE/c['id']/(role+'.json');d=read(p);assert d['status']=='complete'
            scores[role]=dict(report=bind(p),primary=d['density']['0.001'],zero_radius_count=d['zero_map_radius_count'])
        records.append(dict(condition=c['id'],dataset=c['dataset'],support=c['support'],window=c['window'],
            treatment=c.get('treatment',c['kind']),fit=bind(c['fit']),scores=scores))
    immutable(REPORT,dict(status='complete',registration=bind(REG),cells=records,scope=r['scope'],completed_utc=now()))
    print('UMAP density readout complete',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
