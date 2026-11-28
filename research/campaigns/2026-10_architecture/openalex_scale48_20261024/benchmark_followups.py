"""Bound reviewed public benchmark follow-up stages; no test-role access."""
from .common import *
from .stage_benchmarks import job
import csv
import sys


def search_ready(dataset):
    root=ROOT/'benchmarks'/dataset/'4m';sp=root/'specs/source_search.template.json';s=read(sp)
    for key in ['graph_receipt_path','gather_receipt_path']:
        assert read(s[key])['status']=='complete';s[key.replace('_path','_sha256')]=sha(s[key])
    assert s['query_roles']==['dev_queries','ref_heldout','projection']
    s['gpu_memory_cap_bytes']=28*1024**3
    from experiments.benchmark_20261019.projection_search import audit_manifest
    a=audit_manifest(s)
    out=root/'specs/source_search.ready.json';immutable(out,s)
    write(out.with_suffix('.admission.json'),dict(status='passed',spec=bind(out),role_audit=a,
        protected_roles_opened=False,source=bind(Path(__file__)),completed_utc=now()))


def projection_ready(dataset,method):
    import numpy as np
    from experiments.benchmark_20261019.run import _array_digest
    root=ROOT/'benchmarks'/dataset/'4m';fp=root/method/'receipt.json';fit=read(fp)
    review=read(root/method/'review.json');assert review['status']=='passed' and not review['failures']
    assert review['fit_receipt']==bind(fp)
    search=root/'source-search/search_receipt.json';sr=read(search);assert sr['status']=='complete'
    fc=read(fit['config_path'])
    train=fit['coordinates']['train'];assert bind(train['path'])=={k:train[k] for k in ['path','sha256']}
    projections={}
    for role in ['dev_queries','ref_heldout','projection']:
        projections[role]=dict(nearest_indices=str(search.parent/f'{role}.nearest_indices.npy'),
            cosine_similarities=str(search.parent/f'{role}.cosine_similarities.npy'),
            search_receipt_path=str(search),search_receipt_sha256=sha(search))
    out=root/'specs'/f'{method}.projection.json'
    immutable(out,dict(dataset=fc['dataset'],method=method,fit_receipt_path=str(fp),fit_receipt_sha256=sha(fp),
        fit_spec_file_sha256=sha(fit['config_path']),train_coordinate_content_sha256=_array_digest(np.load(train['path'],mmap_mode='r')),
        projections=projections,projection_batch_size=128,projection_threads=4,output_dir=str(root/method/'projection')))


def stage():
    import numpy as np
    costs=list(csv.DictReader((BENCH/'reports/resource-cost-table-v9/2m-2d-final-v1/candidate-v9.csv').open()))
    catalog=read(ROOT/'reports/benchmark-matrix-initial-v1.json')['conditions']
    entries=[]
    for c in catalog:
        if not c['full_4m_panel_feasible']:continue
        ds=c['dataset'];root=ROOT/'benchmarks'/ds/'4m'
        old=next(r for r in costs if r['dataset']==ds and r['training_rows']=='2000000' and r['method']=='U2-d')
        old_review=read(old['fit_review_path']);role=old_review['role_audit'];freeze=old_review['frozen_recipe']
        for b in [role,freeze]:assert bind(b['path'])==b
        assert read(role['path'])['status']=='passed'
        s=read(root/'specs/source_search.template.json')
        ready=root/'specs/source_search.ready.json'
        job('bench4m-'+ds+'-search-admission',[PYTHON,'-m',MODULE+'.benchmark_followups','search',ds],
            seconds=300,threads=2,memory=8,disk=.01,outputs=[ready],dependencies=[s['graph_receipt_path'],s['gather_receipt_path']],priority=35)
        # DINO full needs a separately qualified memory-bounded search adapter.
        if ds!='monet-dino-full':
            job('bench4m-'+ds+'-source-search',['/data/latent-basemap/cuml-env/bin/python',REPO/'experiments/benchmark_20261019/projection_search.py',ready],
                gpu=True,seconds=5400,threads=4,memory=40,disk=1.2,outputs=[root/'source-search/search_receipt.json'],dependencies=[ready],priority=50)
        for method in ['N2','U2-d','U2-n60']:
            review=root/method/'review.json'
            if method=='N2' and ds=='openalex-denseon':continue
            fit=root/method/('fit_receipt.json' if method=='N2' else 'receipt.json')
            receipt=ROOT/'jobs'/('bench4m-'+ds+'-'+method)/'receipt.json'
            if method=='N2':
                args=[PYTHON,'-m','experiments.benchmark_20261019.review_parametric_fit','--fit',fit,
                    '--role-audit',role['path'],'--job',receipt,'--graph',root/'graph/graph_receipt.json','--output',review]
            else:
                args=[PYTHON,'-m','experiments.benchmark_20261019.review_umap_fit','--fit',fit,
                    '--role-audit',role['path'],'--job',receipt,'--freeze',freeze['path'],'--output',review]
            job('bench4m-'+ds+'-'+method+'-review',args,seconds=600,threads=2,memory=12,disk=.02,
                outputs=[review],dependencies=[fit,receipt],priority=20)
            if method.startswith('U'):
                sp=root/'specs'/f'{method}.projection.json'
                job('bench4m-'+ds+'-'+method+'-projection-admission',[PYTHON,'-m',MODULE+'.benchmark_followups','projection',ds,method],
                    seconds=180,threads=2,memory=4,disk=.01,outputs=[sp],dependencies=[review,root/'source-search/search_receipt.json'],priority=25)
                job('bench4m-'+ds+'-'+method+'-projection',['/data/latent-basemap/umap06dev-env/bin/python',REPO/'experiments/benchmark_20261019/projection_only.py',sp],
                    seconds=9000 if method=='U2-d' else 24000,threads=4,memory=12,disk=.12,outputs=[root/method/'projection/receipt.json'],dependencies=[sp],priority=65)
        if ds!='openalex-denseon':
            for qrole in ['dev_queries','train_512k']:
                target=ROOT/'truth'/ds/qrole
                args=[PYTHON,'-m','experiments.benchmark_20261019.truth_roles','--manifest',c['role_manifest']['path'],
                    '--out',target,'--query-batch','128','--reference-tile','262144','--resident-reference-bytes',str(4*1024**3),
                    '--stage-reference-bytes',str(40*1024**3),'--staging-chunk-rows','8192','--audit-queries','4',
                    '--global-audit-queries','4','--query-role',qrole]
                if qrole!='dev_queries':args+=['--query-prefix-rows','4096']
                for panel in ['ref-train-4m','ref-heldout','3x-train-4m']:args+=['--reference-panel',panel]
                job('bench4m-'+ds+'-truth-'+qrole,args,gpu=True,seconds=5400,threads=4,memory=64 if ds=='monet-dino-full' else 44,
                    disk=.05,outputs=[target/ds/'density_truth_receipt.json'],priority=75)
        entries.append(dict(dataset=ds,role_audit=role,frozen_recipe=freeze,source_search_adapter_pending=ds=='monet-dino-full'))
    write(ROOT/'reports/benchmark-followup-queue-v1.json',dict(status='complete',entries=entries,source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    {'stage':stage,'search':search_ready,'projection':projection_ready}[sys.argv[1]](*sys.argv[2:])
