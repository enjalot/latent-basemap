"""Common-source density diagnostics across the reviewed512K/2M/4M matrix."""
from .common import *
from .stage_benchmarks import job
import numpy as np
import csv
import sys


def admit(key,role):
    from experiments.benchmark_20261019.truth_roles import _role_arrays
    catalog=read(ROOT/'registrations/benchmark-density-catalog-v1.json')
    c=dict(next(v for v in catalog['conditions'] if v['key']==key))
    amendments=read(ROOT/'registrations/benchmark-density-projection-bindings-v1.json')
    if key in amendments['projections']:
        b=amendments['projections'][key];assert bind(b['path'])==b;c['projection']=b['path']
    fp=Path(c['fit']);fit=read(fp);review=read(c['review'])
    assert fit['status']=='complete' and review['status']=='passed' and not review['failures']
    assert review['fit_receipt']==bind(fp)
    alias='train' if role.startswith('train_') else role
    mp=Path(c['manifest']['path']);assert bind(mp)==c['manifest'];manifest=read(mp)
    rows,ids,rowpath,idpath=_role_arrays(mp,manifest,role)
    if c['method'].startswith('N'):
        rec=fit['inference_roles'][alias];b=rec['coordinates'];contract=fit['binding']['source_store_identity']
        assert sha(rec['ids_path'])==rec['ids_sha256'];np.testing.assert_array_equal(np.load(rec['ids_path']),ids)
        assert fit['binding']['train_rows']==c['training_rows']
    else:
        contract=fit['role_contract'];assert fit['training_size']==c['training_rows']
        ri=fit['role_identity'][alias];assert sha(ri['ids_path'])==ri['ordered_ids_sha256']
        np.testing.assert_array_equal(np.load(ri['ids_path']),ids)
        if alias=='train':b=fit['coordinates']['train']
        elif c['projection']:
            projection=read(c['projection']);assert projection['status']=='complete' and projection['fit_receipt_sha256']==sha(fp)
            assert projection['saved_train_coordinates']['unchanged_after_insertion']
            assert projection['insertion_batch_permutation_qualification']['passed']
            b=projection['projection_roles'][alias]
            assert b['projection']['fixed_reference_unchanged']
        else:
            b=fit.get('projection_roles',{}).get(alias,fit.get('coordinates',{}).get(alias))
            assert b is not None
            assert fit['insertion_batch_permutation_qualification']['passed']
    # A source-manifest extension is allowed only if both row and ID role files
    # match the original fit contract exactly. No outcome-dependent remapping.
    assert contract['role_store_rows_file_sha256'][alias]==sha(rowpath)
    assert contract['role_id_file_sha256'][alias]==sha(idpath)
    cb=bind(b['path']);assert cb['sha256']==b['sha256']
    xy=np.load(b['path'],mmap_mode='r');assert len(xy)==len(ids) and xy.shape[1] in (2,3)
    sp=ROOT/'data/density'/c['dataset']/f'{role}-prefix{len(ids)}/complete.json';source=read(sp)
    assert source['status']=='complete' and source['role_manifest']==c['manifest']
    out=ROOT/'reports/benchmark-density'/key/(role+'.json')
    rp=ROOT/'registrations/benchmark-density'/key/(role+'.json')
    immutable(rp,dict(coordinates=cb,source_radii=str(sp),source_radii_binding=bind(sp),output=str(out),
        fit=bind(fp),fit_review=bind(c['review']),projection=bind(c['projection']) if c['projection'] and role=='ref_heldout' else None,
        role=role,role_ids=bind(idpath),source_rows=bind(rowpath),role_manifest=c['manifest'],
        role_files_identical_to_fit_contract=True,source_manifest_extension=contract['role_manifest_sha256']!=sha(mp),
        catalog=bind(ROOT/'registrations/benchmark-density-catalog-v1.json'),registered_utc=now()))


def stage():
    costpath=BENCH/'reports/resource-cost-table-v9/2m-2d-final-v1/candidate-v9.csv'
    costs=list(csv.DictReader(costpath.open()));initial=read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions']
    manifests={c['dataset']:c['role_manifest'] for c in initial};conditions=[]
    for r in costs:
        m=int(r['training_rows']);ds=r['dataset'];method=r['method']
        if m not in (524288,2000000) or r['fit_review_status']!='passed':continue
        if method not in ('N2','U2-d','U2-n60') and not (ds=='openalex-denseon' and m==2000000 and method in ('N3','U3-d')):continue
        fp=r['fit_receipt_path'];review=r['fit_review_path'];projection=r['projection_receipt_path']
        if ds=='openalex-denseon' and method.startswith('N'):
            fp=str(RANK/'correction'/f'oa-{m}-{method}-common-v3/fit_receipt.json')
            review=str(RANK/'reports'/f'oa-{m}-{method}-common-v3-review.json');projection=''
        assert Path(fp).exists() and Path(review).exists()
        conditions.append(dict(key=f'{ds}-{m}-{method}',dataset=ds,method=method,training_rows=m,
            fit=fp,review=review,projection=projection,manifest=manifests[ds],inherited=True))
    for ds in manifests:
        for method in ['N2','U2-d','U2-n60']+(['N3'] if ds=='openalex-denseon' else []):
            root=ROOT/'benchmarks'/ds/'4m'
            fp=root/method/('fit_receipt.json' if method.startswith('N') else 'receipt.json');review=root/method/'review.json'
            if ds=='openalex-denseon' and method=='N2':
                fp=RANK/'correction/oa-4000000-N2-common-v3/fit_receipt.json';review=RANK/'reports/oa-4000000-N2-common-v3-review.json'
            conditions.append(dict(key=f'{ds}-4000000-{method}',dataset=ds,method=method,training_rows=4000000,
                fit=str(fp),review=str(review),projection=str(root/method/'projection/receipt.json') if method.startswith('U') else '',
                manifest=manifests[ds],inherited=False))
    catalog=ROOT/'registrations/benchmark-density-catalog-v1.json'
    immutable(catalog,dict(status='registered',conditions=conditions,inherited_cost_catalog=bind(costpath),created_utc=now(),
        source_universes='Own training population and common heldout1M; identical source-only anchor pools shared across every model at each universe.',
        metric=bind(ROOT/'registrations/density-metric-contract-v1.json'),
        correction='All OpenAlex neural512K/2M/4M conditions use corrected common-v3 receipts, replacing obsolete cost-catalog coordinates.',
        interpretation='Spearman primary diagnostic, winsorized logPearson secondary;source-only epsilon sensitivity,zero map radii,leave-one-out influence,random-draw-order and full-pool sensitivity. No density-only selection gate.',
        protected_roles_opened=False))
    universes=set()
    for c in conditions:
        m=c['training_rows'];train={524288:'train_512k',2000000:'train_2m',4000000:'train_4m'}[m]
        for role,n in [(train,m),('ref_heldout',1000000)]:
            ds,key=c['dataset'],c['key'];source=ROOT/'data/density'/ds/f'{role}-prefix{n}/complete.json'
            if (ds,role,n) not in universes and not source.exists():
                job(f'density-matrix-source-{ds}-{role}',[PYTHON,'-m',MODULE+'.density_source',ds,role,n],
                    seconds=2400,threads=8,memory=16,disk=.01,outputs=[source],dependencies=[catalog],priority=91)
            universes.add((ds,role,n))
            rp=ROOT/'registrations/benchmark-density'/key/(role+'.json');out=ROOT/'reports/benchmark-density'/key/(role+'.json')
            deps=[source,c['fit'],c['review']]
            if role=='ref_heldout' and c['projection']:deps.append(c['projection'])
            job(f'density-matrix-admit-{key}-{role}',[PYTHON,'-m',MODULE+'.benchmark_density','admit',key,role],
                seconds=180,threads=1,memory=4,disk=.01,outputs=[rp],dependencies=deps,priority=92)
            job(f'density-matrix-map-{key}-{role}',[PYTHON,'-m',MODULE+'.density_map',rp],
                seconds=600,threads=4,memory=6,disk=.01,outputs=[out],dependencies=[rp],priority=93)
            po=ROOT/'reports/density-anchor-policy/benchmark'/key/(role+'.json')
            job(f'density-matrix-pool-{key}-{role}',[PYTHON,'-m',MODULE+'.density_pool_check',out,po],
                seconds=120,threads=1,memory=2,disk=.01,outputs=[po],dependencies=[out],priority=94)
    print('DENSITY MATRIX',len(conditions),'conditions',len(universes),'source universes',flush=True)


if __name__=='__main__':
    if len(sys.argv)>1:admit(*sys.argv[2:])
    else:stage()
