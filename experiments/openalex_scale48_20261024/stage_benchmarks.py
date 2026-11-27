"""Rebase the original4M benchmark recipes into this campaign without changing roles."""
from .common import *
from .queue import enqueue
import copy
import sys


def rebase(value, old, new):
    if isinstance(value, str):
        return str(new)+value[len(str(old)):] if value==str(old) or value.startswith(str(old)+'/') else value
    if isinstance(value, list):return [rebase(v,old,new) for v in value]
    if isinstance(value, dict):return {k:rebase(v,old,new) for k,v in value.items()}
    return value


def job(identifier, argv, *, gpu=False, fit=False, seconds=600, threads=4, memory=12, disk=.1, outputs=(), dependencies=(), priority=50, env=None):
    p=ROOT/'specs'/f'{identifier}.job.json'
    immutable(p,dict(id=identifier,argv=list(map(str,argv)),gpu=gpu,is_fit=fit,seconds=seconds,
        threads=threads,memory_gib=memory,disk_gib=disk,expected_outputs=list(map(str,outputs)),env=env or {}))
    enqueue(p,dependencies=dependencies,priority=priority)


def run():
    from experiments.benchmark_20261019.methods import recipe
    audit=read(ROOT/'reports/benchmark-matrix-initial-v1.json')
    base_job=read(BENCH/'jobs/openalex-rowwise-u3-d-2m-fit-v3/spec.json')
    base_contract=read(base_job['argv'][3])
    wrapper=REPO/'experiments/benchmark_20261019/run_umap_scipy_ilp64_v3.py'
    for p,digest in base_contract['code_dependencies'].items():assert sha(p)==digest
    cells=[]
    for c in audit['conditions']:
        ds=c['dataset']
        if not c['full_4m_panel_feasible']:
            cells.append(dict(dataset=ds,status='original_full_panel_blocked',reason='Registered8M projection role unavailable; no role replacement.'))
            continue
        old=Path(c['template_directory']).parent
        root=ROOT/'benchmarks'/ds/'4m';sd=root/'specs';sd.mkdir(parents=True,exist_ok=True)
        specs={kind:rebase(read(old/'specs'/f'{kind}.json'),old,root) for kind in ['gather','graph','fuzzy','N2','U2-d','U2-n60','source_search']}
        if ds=='openalex-denseon':
            inherited=BENCH/'matrix-templates-v9/openalex-denseon-rowwise-v2/4m'
            for kind in ['U2-d','U2-n60','source_search']:
                specs[kind]=rebase(specs[kind],root/'materialized',inherited/'materialized')
                specs[kind]=rebase(specs[kind],root/'graph',inherited/'graph')
            graph_receipt=inherited/'graph/graph_receipt.json'
            gather_receipt=inherited/'materialized/gather_receipt.json'
        else:
            gp=sd/'gather.json';immutable(gp,specs['gather'])
            source=specs['gather']['inputs']['source_vector_store_manifest']
            import numpy as np
            gib=(4000000*source['shape'][1]*np.dtype(source['dtype']).itemsize)/(1024**3)
            gather_receipt=Path(specs['gather']['receipt_path'])
            job('bench4m-'+ds+'-gather',[PYTHON,REPO/'experiments/benchmark_20261019/gather_role.py',gp],
                seconds=1800,threads=2,memory=16,disk=gib+.05,outputs=[gather_receipt],priority=60)
            gp=sd/'graph.json';immutable(gp,specs['graph'])
            graph_receipt=root/'graph/graph_receipt.json'
            job('bench4m-'+ds+'-graph',['/data/latent-basemap/cuml-env/bin/python',REPO/'experiments/benchmark_20261019/graph.py',gp],
                gpu=True,seconds=2400,memory=80 if ds=='monet-dino-full' else 48,disk=.6,
                outputs=[graph_receipt],dependencies=[gather_receipt],priority=40)
            fp=sd/'fuzzy.json';immutable(fp,specs['fuzzy'])
            fuzzy=root/'fuzzy/fuzzy_receipt.json'
            job('bench4m-'+ds+'-fuzzy',['/data/latent-basemap/umap06dev-env/bin/python',REPO/'experiments/benchmark_20261019/fuzzy_edges.py',fp],
                seconds=1200,memory=28,disk=1.5,outputs=[fuzzy],dependencies=[graph_receipt],priority=40)
            npth=sd/'N2.template.json';immutable(npth,specs['N2'])
            ready=sd/'N2.ready.json'
            job('bench4m-'+ds+'-neural-admission',[PYTHON,'-m',MODULE+'.stage_neural',npth,ready],
                seconds=300,threads=2,memory=8,disk=.01,outputs=[ready],dependencies=[fuzzy],priority=20)
            # Same champion recipe as the corrected baselines. The admission
            # stage binds the measured fuzzy edge count to the update horizon.
            job('bench4m-'+ds+'-N2',[PYTHON,REPO/'experiments/benchmark_20261019/parametric_fit.py',ready],
                gpu=True,fit=True,seconds=16000,memory=56 if ds=='monet-dino-full' else 28,disk=1.5,
                outputs=[root/'N2/complete.json'],dependencies=[ready],priority=70)
        for method in ['U2-d','U2-n60']:
            fit=specs[method];fit['verbose']=True
            sp=sd/f'{method}.json';immutable(sp,fit)
            contract=copy.deepcopy(base_contract)
            contract.update(schema='umap-scipy-ilp64-runtime-contract-v3',fit_spec_path=str(sp),fit_spec_sha256=sha(sp),
                effective_recipe=recipe(method,dimension=2,seed=42,n_epochs=fit.get('n_epochs')),
                runtime_receipt_path=str(root/method/'runtime-receipt.json'),wrapper_path=str(wrapper),wrapper_sha256=sha(wrapper))
            for field in ['expected_eigsh_call','spectral_call_note','spectral_intercept_receipt_path','spectral_intercept_receipt_sha256','recipe_binding']:
                contract.pop(field,None)
            # Runtime receipt must sit outside the fresh fit directory.
            contract['runtime_receipt_path']=str(root/'runtime'/f'{method}-receipt.json')
            cp=sd/f'{method}.runtime.json';immutable(cp,contract)
            job('bench4m-'+ds+'-'+method,[base_job['argv'][0],wrapper,'--contract',cp,sp],
                fit=True,seconds=7200 if method=='U2-d' else 15000,memory=72 if ds=='monet-dino-full' else 48,
                disk=1.2,outputs=[Path(fit['output_dir'])/'receipt.json',Path(contract['runtime_receipt_path'])],
                dependencies=[graph_receipt,gather_receipt],priority=60 if method=='U2-d' else 80,env=base_job['env'])
        for kind in ['source_search']:
            immutable(sd/f'{kind}.template.json',specs[kind])
        cells.append(dict(dataset=ds,status='queued',root=str(root),templates={k:bind(sd/f'{k}.json') for k in ['U2-d','U2-n60']},
            inherited_neural=ds=='openalex-denseon',original_template_directory=str(old/'specs')))
    write(ROOT/'reports/benchmark-fit-queue-v1.json',dict(status='complete',cells=cells,
        source=bind(Path(__file__)),sealed_test_opened=False,completed_utc=now()))


if __name__=='__main__':run()
