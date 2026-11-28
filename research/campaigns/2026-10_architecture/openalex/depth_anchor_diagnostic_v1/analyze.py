"""Descriptive actual-anchor/unseen diagnostic for every fixed final deeper head."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits

C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
ROOT=C.parent.parent
STUDY=C/'depth-anchor-diagnostic-v1'
CODE=C/'depth-anchor-diagnostic-code-v1'
NCE=C/'identity-depth-training-v2'
TRAIN=C/'training-generalization-v1'
PRIOR=C/'tsne-anchor-diagnostic-v1'
sys.path.insert(0,str(C/'priority-code-v1'))
sys.path.insert(0,str(C/'training-generalization-code-v1'))
from common import sha256,write_json
from score_validation import map_recall
from training_generalization_checks import map_witnesses,qualifications

BUDGETS=[15,30,50,100,250,500,1000,2000,16000]


def read(p):return json.loads(Path(p).read_text())
def now():return datetime.now(timezone.utc).isoformat()


def guard():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and time.time()<1792283067
    available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    assert available>=16*2**30 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*2**30
    assert shutil.disk_usage(C).free>=150*2**30


def live(launch):
    p=Path(f'/proc/{launch["pid"]}/stat')
    if not p.exists():return False
    fields=p.read_text().rsplit(')',1)[1].split()
    return fields[19]==str(launch['start_ticks']) and fields[0]!='Z'


def qualify():
    plan,ex=read(STUDY/'contract.json'),read(STUDY/'execution.json')
    assert sha256(STUDY/'contract.json')==ex['contract_sha256']
    for folder,value in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        p=Path(folder);assert sha256(p/'manifest.json')==value
        for name,digest in read(p/'manifest.json').items():assert sha256(p/name)==digest
    for p,value in plan['input_sha256'].items():guard();assert sha256(p)==value
    assert plan['cases']==read(NCE/'contract.json')['cases'] and plan['budgets']==BUDGETS
    return plan


def run():
    started=time.monotonic();plan=qualify()
    fixture=qualifications()
    selected=np.load(TRAIN/'training_query_indices.u32.npy')
    dev=np.load(TRAIN/'development_query_indices.u32.npy')
    ids=np.load(ROOT/'training/uniform-2000000/graph/store_rows.u32.npy')
    refs=np.load(TRAIN/'reference_store_rows.u32.npy')
    qids=np.load(TRAIN/'query_store_rows.u32.npy')
    mask=np.ones(2000000,bool);mask[selected]=False
    assert len(selected)==len(dev)==512 and mask.sum()==1999488
    assert np.all(ids>=260000) and len(np.unique(ids))==len(ids)
    np.testing.assert_array_equal(ids[mask],refs)
    np.testing.assert_array_equal(ids[selected],qids[:512])
    np.testing.assert_array_equal(250000+dev,qids[512:])
    np.testing.assert_array_equal(np.load(C/'density-2m-v1/query_store_rows.u32.npy')[dev],qids[512:])
    assert np.intersect1d(refs,qids).size==0 and np.all(qids[512:]<255000)
    offsets=np.load(TRAIN/'offsets.u64.npy');truth=np.load(TRAIN/'truth_indices.u32.npy');mass=np.load(TRAIN/'truth_mass.f64.npy')
    assert len(offsets)==1025 and offsets[-1]==len(truth)==len(mass) and truth.max()<len(refs)
    for a,b in zip(offsets[:-1],offsets[1:]):np.testing.assert_allclose(mass[int(a):int(b)].sum(),15,atol=1e-12,rtol=0)
    old=read(PRIOR/'summary.json')['records'];controls={}
    for d in [2,3]:
        for kind in ['native','refined']:
            key=f'{kind}-{d}d';values=np.load(PRIOR/f'scores/{key}-recall.f64.npy')
            assert values.shape==(1024,9) and sha256(PRIOR/f'scores/{key}-recall.f64.npy')==old[key]['recall_sha256']
            np.testing.assert_array_equal(values[:512].mean(0),old[key]['training_recall'])
            np.testing.assert_array_equal(values[512:].mean(0),old[key]['unseen_recall'])
            controls[key]=values
    (STUDY/'scores').mkdir(exist_ok=False)
    completed={};active_seconds=0.
    while len(completed)<4:
        guard();assert active_seconds<1800
        for case in plan['cases']:
            key,d=case['name'],case['dimension']
            folder=NCE/'fits'/key/'u100000'
            audit=NCE/'scores'/key/'u100000/complete.json'
            if key in completed or not (folder/'complete.json').exists() or not audit.exists():continue
            guard();tick=time.monotonic()
            receipt=read(folder/'complete.json');state=read(audit)['checkpoint_audit']
            assert state['status']=='passed' and state['receipt_sha256']==sha256(folder/'complete.json')
            assert receipt['binding']['contract_sha256']==sha256(NCE/'contract.json')
            assert receipt['case']==case and receipt['milestone']==100000
            for name in ['training-raw.f32.npy','evaluation-raw.f32.npy']:
                assert sha256(folder/name)==receipt['files'][name]
            anchors=np.load(folder/'training-raw.f32.npy')
            unseen=np.array(np.load(folder/'evaluation-raw.f32.npy',mmap_mode='r')[2000000+dev])
            assert anchors.shape==(2000000,d) and unseen.shape==(512,d)
            assert np.isfinite(anchors).all() and np.isfinite(unseen).all()
            query=np.concatenate([anchors[selected],unseen]);reference=anchors[mask]
            values,ties=map_recall(reference,query,offsets,truth,mass,15,BUDGETS)
            witnesses=map_witnesses(reference,query,offsets,truth,mass,values,BUDGETS)
            assert values.shape==(1024,9) and np.isfinite(values).all()
            smaller_key=f'{d}d-{case['kernel']}-high'
            smaller_study=C/'nce-anchor-diagnostic-v1'
            smaller_path=smaller_study/f'scores/{smaller_key}-recall.f64.npy'
            smaller_record=read(smaller_study/'summary.json')['records'][smaller_key]
            assert sha256(smaller_path)==smaller_record['recall_sha256']
            smaller=np.load(smaller_path);assert smaller.shape==values.shape
            output=STUDY/f'scores/{key}-recall.f64.npy';np.save(output,values)
            means={};difference={}
            for group,section in [('training',slice(0,512)),('unseen',slice(512,1024))]:
                means[group]=values[section].mean(0).tolist()
                # Explicit column reductions independently check vectorized means.
                np.testing.assert_allclose(means[group],[sum(float(v) for v in values[section,j])/512 for j in range(9)],atol=1e-14,rtol=0)
                difference[group]={kind:(values[section]-controls[f'{kind}-{d}d'][section]).mean(0).tolist() for kind in ['native','refined']}
                difference[group]['matchedSmaller']=(values[section]-smaller[section]).mean(0).tolist()
            active_seconds+=time.monotonic()-tick
            completed[key]={'status':'complete','utc':now(),'case':case,'budgets':BUDGETS,'mean':means,'difference':difference,
                'recall_sha256':sha256(output),'boundary_ties':ties,'independent_all_reference_sort_witnesses':witnesses,
                'fit_receipt_sha256':sha256(folder/'complete.json'),'checkpoint_audit_sha256':sha256(audit),
                'matched_smaller_recall_sha256':sha256(smaller_path),'matched_smaller_mean':smaller_record['mean'],
                'raw_training_coordinates_no_alignment_or_cap':True,'unseen_coordinates_direct_raw_head':True,
                'analysis_seconds':time.monotonic()-tick,'final_test_queries_used':False}
            write_json(STUDY/f'scores/{key}.json',completed[key])
            write_json(STUDY/'progress.json',{'status':'waiting_for_remaining_immutable_endpoints','utc':now(),
                'completed_cases':list(completed),'total_cases':4,'active_analysis_seconds':active_seconds})
            del anchors,unseen,reference,query,values
        if (NCE/'fit-error.json').exists():raise RuntimeError('Depth source fit incomplete; completed diagnostics retained')
        if len(completed)<4:time.sleep(5)
    write_json(STUDY/'summary.json',{'status':'complete','utc':now(),'contract_sha256':sha256(STUDY/'contract.json'),
        'records':completed,'control_records':{k:old[k] for k in controls},'fractional_tie_qualification':fixture,
        'reference_and_query_roles_replayed':True,'all_control_means_replayed_exactly':True,
        'seconds_including_wait':time.monotonic()-started,'active_analysis_seconds':active_seconds,
        'interpretation':plan['interpretation'],'limitations':plan['limitations'],
        'no_parameter_selection':True,'final_test_queries_used':False})
    write_json(STUDY/'result-audit.json',{'status':'passed','utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
        'all4_case_input_bindings_and_roles_and_reductions_and_distance_witnesses_passed':True,
        'maximum_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'final_test_queries_used':False})


if __name__=='__main__':
    def interrupt(*unused):raise InterruptedError('Own depth anchor diagnostic interrupted')
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:
        with threadpool_limits(limits=4):run()
        write_json(STUDY/'terminal.json',{'status':'complete','utc':now(),'summary_sha256':sha256(STUDY/'summary.json'),
            'audit_sha256':sha256(STUDY/'result-audit.json'),'final_test_queries_used':False})
    except BaseException:
        write_json(STUDY/'terminal.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
            'partial_outputs_retained':True,'final_test_queries_used':False})
        raise
