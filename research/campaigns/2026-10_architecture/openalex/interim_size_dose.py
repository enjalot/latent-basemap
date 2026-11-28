"""Descriptive, separately stored monitoring of completed12M dose milestones.

No thresholds, model choices or changes to the registered final90-contrast
family are made from this interim view. The active trainer is never modified.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
from datetime import datetime,timezone
import numpy as np

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
OUT=C/'matched-size-dose-interim-v1';CODE=C/'matched-size-dose-interim-code-v1'
MAIN_CODE=C/'matched-size-dose-code-v1'
sys.path.insert(0,str(MAIN_CODE))
import size_dose_common as main
from common import sha256,write_json

ENDPOINTS=[(2,2,100000),(12,2,100000),(2,2,200000),(12,2,200000),(2,3,100000),(12,3,100000)]

def prepare():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if OUT.exists() or CODE.exists():raise FileExistsError('Preserve interim attempt')
    plan=main.qualify(False);main.admitted(True)
    paths=[main.STUDY/n for n in ['contract.json','execution.json','window.json','cuda-qualification.json','fit-admission.json']]
    for size,d,dose in ENDPOINTS:
        folder,coords=main.endpoint_paths(size,d,dose)
        assert (folder/'complete.json').exists() and coords.exists()
        paths += [folder/'complete.json',folder/'checkpoint.pt',folder/'model.pt',coords,
            folder.parent/'contract.json',coords.parent/'complete.json']
        if size==2:paths.append(folder/'evaluation.f32.npy')
        else:paths.append(folder/'evaluation.f32.npy')
    inputs={str(p):sha256(p) for p in paths}
    ast.parse(Path(__file__).read_text());OUT.mkdir();CODE.mkdir();shutil.copyfile(__file__,CODE/'interim_size_dose.py')
    write_json(CODE/'manifest.json',{'interim_size_dose.py':sha256(CODE/'interim_size_dose.py')})
    write_json(OUT/'contract.json',{'status':'fixed_before_interim_scoring','created_utc':main.now(),
        'endpoints':[list(x) for x in ENDPOINTS],'metrics':main.METRICS,'main_contract_sha256':sha256(main.STUDY/'contract.json'),
        'main_manifest_sha256':sha256(MAIN_CODE/'manifest.json'),'input_sha256':inputs,
        'purpose':'Descriptive milestone monitoring only; no intervals, screening or adaptive change to90-contrast final comparison.',
        'cpu_threads':4,'program_window_seconds':900,'host_rss_limit_gib':6,
        'additional_storage_plan_gib':0,'storage_allocation':'Within existing6GiB matched-size study reservation; small metrics and plots only; no coordinate/checkpoint copies.',
        'final_test_queries_used':False})
    write_json(OUT/'execution.json',{'contract_sha256':sha256(OUT/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')})
    print(json.dumps({'contract_sha256':sha256(OUT/'contract.json'),'manifest_sha256':sha256(CODE/'manifest.json')}))

def run():
    from threadpoolctl import threadpool_limits
    import torch
    import score_size_dose as score_main
    from campaign_native_local_cap import score,BUDGETS
    from campaign_density_score import truth_arrays
    from audit_native_init_result import verify_metrics
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if (OUT/'window.json').exists():raise FileExistsError('Preserve interim execution')
    plan=main.read(OUT/'contract.json');execution=main.read(OUT/'execution.json')
    main.checked(OUT/'contract.json',execution['contract_sha256']);main.checked(CODE/'manifest.json',execution['manifest_sha256'])
    for n,h in main.read(CODE/'manifest.json').items():main.checked(CODE/n,h)
    assert plan['endpoints']==[list(x) for x in ENDPOINTS]
    started=time.monotonic();deadline=min(time.time()+plan['program_window_seconds'],1792283127)
    check=lambda:main.guard(deadline,plan['host_rss_limit_gib'])
    write_json(OUT/'window.json',{'started_utc':main.now(),'deadline_timestamp':deadline,'worker':main.identity(os.getpid()),
        'contract_sha256':sha256(OUT/'contract.json')})
    with threadpool_limits(limits=4):
        torch.set_num_threads(4)
        main_plan=main.qualify(True,deadline);main.admitted(True)
        main.checked(main.STUDY/'contract.json',plan['main_contract_sha256']);main.checked(MAIN_CODE/'manifest.json',plan['main_manifest_sha256'])
        for p,h in plan['input_sha256'].items():check();main.checked(p,h)
        _,rows=main.row_roles();metadata=main.read(main.ROOT/'validation/query-metadata.json')
        np.testing.assert_array_equal([r['store_row'] for r in metadata],rows[2000000:])
        np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
        truths={'original250k':truth_arrays(main.ROOT/'validation/source-truth'),
            'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
        source=np.load(main.SOURCE,mmap_mode='r');means={};audits={};bindings={}
        for size,d,dose in ENDPOINTS:
            check();name=main.key(size,d,dose);fit,path=main.endpoint_paths(size,d,dose)
            point=score_main.verify_endpoint(size,d,dose,main_plan)
            state=score_main.audit_state(size,d,dose,point,rows,source)
            folder=OUT/'scores'/name;folder.mkdir(parents=True,exist_ok=False)
            binding={'coordinate_sha256':sha256(path),'fit_receipt_sha256':sha256(fit/'complete.json'),'interim_contract_sha256':sha256(OUT/'contract.json')}
            values,record=score(point,folder,binding,metadata,truths,check)
            write_json(folder/'complete.json',{'status':'complete','binding':binding,'score_sha256':{p:sha256(folder/p/'score.json') for p in BUDGETS},'final_test_queries_used':False})
            replay,_,witness=verify_metrics(folder,point,metadata,truths,check)
            np.testing.assert_array_equal(replay,values)
            means[name]=values.mean(axis=0).tolist();audits[name]={'state':state,'metric_witnesses':witness};bindings[name]=binding
            write_json(OUT/'progress.json',{'status':'scoring','pid':os.getpid(),'completed_endpoints':list(means),'updated_utc':main.now()})
        differences=[]
        for d,dose in [(2,100000),(2,200000),(3,100000)]:
            delta=np.array(means[main.key(12,d,dose)])-means[main.key(2,d,dose)]
            differences.append({'dimension':d,'updates':dose,'12m_minus2m':delta.tolist(),'descriptive_only':True})
        write_json(OUT/'summary.json',{'status':'complete_descriptive_interim','completed_utc':main.now(),
            'contract_sha256':sha256(OUT/'contract.json'),'metrics':main.METRICS,'means':means,
            'differences':differences,'bindings':bindings,'no_confidence_intervals_or_screening':True,
            'registered_final90_contrast_study_unchanged':True,'final_test_queries_used':False})
        assert not torch.cuda.is_initialized()
        write_json(OUT/'result-audit.json',{'status':'passed','summary_sha256':sha256(OUT/'summary.json'),
            'endpoint_audits':audits,'all_states_counts_exports_inference_and_metrics_verified':True,
            'seconds':time.monotonic()-started,'worker_sha256':sha256(Path(__file__)),
            'max_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/2**30,'final_test_queries_used':False})
        fig,axes=plt.subplots(2,2,figsize=(10,7))
        for row,d in enumerate([2,3]):
            for col,index in enumerate([0,4]):
                ax=axes[row,col]
                for size,color in [(2,'#347aa5'),(12,'#d98224')]:
                    doses=[100000,200000] if d==2 else [100000]
                    ax.plot(np.array(doses)/1000,[100*means[main.key(size,d,dose)][index] for dose in doses],marker='o',label=f'{size}M training rows',color=color)
                ax.set_title(f'{d}D · '+('250K' if col==0 else '2M')+' references');ax.set_ylim(0,16)
                ax.set_xticks([100,200]);ax.set_xlim(90,210);ax.set_xlabel('Successful updates (thousands)');ax.set_ylabel('B15 recall (%)');ax.grid(alpha=.2);ax.legend(fontsize=9)
        fig.suptitle('Matched-dose interim: completed checkpoints only')
        fig.text(.5,.015,'Descriptive development means · Final 300K / 90-contrast analysis remains pending',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.04,1,.95));figures=OUT/'figures-v1';figures.mkdir()
        for ext in ['png','svg']:fig.savefig(figures/f'interim-tight.{ext}',dpi=180)
        plt.close(fig)
        write_json(figures/'complete.json',{'status':'complete','summary_sha256':sha256(OUT/'summary.json'),
            'files':{p.name:sha256(p) for p in figures.iterdir()},'manual_visual_review_pending':True,'final_test_queries_used':False})
        write_json(OUT/'terminal.json',{'status':'complete_and_audited','completed_utc':main.now(),
            'summary_sha256':sha256(OUT/'summary.json'),'audit_sha256':sha256(OUT/'result-audit.json'),
            'seconds':time.monotonic()-started,'GPU_used':False,'final_test_queries_used':False})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args()
    if args.command=='prepare':prepare()
    else:
        try:run()
        except BaseException as error:
            if (OUT/'window.json').exists() and not (OUT/'terminal.json').exists():
                write_json(OUT/'terminal.json',{'status':'incomplete','error':repr(error),'completed_utc':main.now(),'final_test_queries_used':False})
            raise
