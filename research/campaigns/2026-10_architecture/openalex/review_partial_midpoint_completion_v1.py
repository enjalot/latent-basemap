"""Independent post-exit audit of two midpoint states and54 contrasts."""
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path('/data/openalex-denseon/20261012T073823Z')
C=ROOT/'research/fidelity-20261017'
S=C/'partial-midpoint-v1'
P=C/'affine-partial-tsne-v1'
PARENTS={2:C/'partial-dose-extension-v1',3:P}
STARTS={2:100,3:10}
CODE=C/'partial-midpoint-code-v1'
BUDGETS={'original250k':[15,30,50,100,250,500,1000,2000],'density2m':[15,250,2000,16000]}

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def exited(launch):
    p=Path(f'/proc/{launch["pid"]}/stat')
    if not p.exists():return True
    f=p.read_text().rsplit(')',1)[1].split()
    return f[19]!=str(launch['start_ticks']) or f[0]=='Z'
def guard():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and time.time()<1792283067
    assert shutil.disk_usage(C).free>=150*2**30
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=8*2**30


def load_scores(folder,metadata,coordinate_hash,fit_hash=None):
    columns=[];records={}
    for panel,budgets in BUDGETS.items():
        guard();target=folder/panel;record=read(target/'score.json')
        assert record['status']=='complete' and not record['final_test_queries_used']
        assert record['queries']==5000 and record['budgets']==budgets
        assert record['references']==(250000 if panel=='original250k' else 2000000)
        assert record['binding']['coordinate_sha256']==coordinate_hash
        if fit_hash is not None:assert record['binding']['fit_receipt_sha256']==fit_hash
        recall,cont=np.load(target/'recall.f64.npy'),np.load(target/'continuity.f64.npy')
        assert recall.shape==(5000,len(budgets)) and cont.shape==(5000,)
        assert np.isfinite(recall).all() and np.isfinite(cont).all()
        assert sha(target/'recall.f64.npy')==record['recall_sha256']
        assert sha(target/'continuity.f64.npy')==record['continuity_sha256']
        np.testing.assert_allclose(recall.mean(0),record['recall'],atol=2e-14,rtol=0)
        np.testing.assert_allclose(cont.mean(),record['continuity'],atol=2e-14,rtol=0)
        for field in ['field','decade','type']:
            labels=[v[field] or 'unknown' for v in metadata]
            groups=[[i for i,label in enumerate(labels) if label==g] for g in sorted(set(labels))]
            groups=[g for g in groups if len(g)>=20]
            np.testing.assert_allclose(np.mean([recall[g].mean(0) for g in groups],axis=0),
                record['cohort_macro'][field],atol=2e-14,rtol=0)
            np.testing.assert_allclose(np.mean([cont[g].mean() for g in groups]),
                record['continuity_cohort_macro'][field],atol=2e-14,rtol=0)
        for k in ([15,250,2000] if panel=='original250k' else budgets):columns.append(recall[:,budgets.index(k)])
        columns.append(cont);records[panel]=record
    return np.stack(columns,axis=1),records

def run():
    started=time.monotonic();guard()
    out=S/'post-completion-review-v1.json';assert not out.exists()
    summary,audit,terminal=read(S/'summary.json'),read(S/'result-audit.json'),read(S/'production-terminal.json')
    assert summary['status']==terminal['status']=='complete' and audit['status']=='passed'
    assert audit['summary_sha256']==sha(S/'summary.json') and terminal['all_started_workers_reaped']
    assert exited(read(S/'production-controller-launch.json'))
    for j in terminal['workers']:assert exited(j) and j['returncode']==0
    plan=read(S/'contract.json');ex=read(S/'execution.json')
    assert summary['contract_sha256']==ex['contract_sha256']==sha(S/'contract.json')
    assert summary['family_size']==54 and summary['bootstrap_draws']==100000 and summary['bootstrap_seed']==2026101845
    for folder,h in {str(CODE):ex['manifest_sha256'],**plan['dependencies']}.items():
        p=Path(folder);assert sha(p/'manifest.json')==h
        for fn,digest in read(p/'manifest.json').items():assert sha(p/fn)==digest
    for p,h in plan['input_sha256'].items():guard();assert sha(p)==h
    metadata=read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([v['store_row'] for v in metadata],np.arange(250000,255000))
    values,records={},{}
    for d in [2,3]:
        for control in ['direct300K','support4M','priorPartial']:
            path=(C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy' if control=='direct300K' else C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy')
            folder=(C/f'native-local-cap-v1/control-{d}d' if control=='direct300K' else C/f'support4m-refinement-v2/scores/{d}d/affine')
            if control=='priorPartial':
                path=PARENTS[d]/f'maps/{d}d-i{STARTS[d]:05d}/coordinates.f32.npy';folder=PARENTS[d]/f'scores/{d}d-i{STARTS[d]:05d}'
            name=f'{d}d-{control}';values[name],records[name]=load_scores(folder,metadata,sha(path))
            np.testing.assert_allclose(values[name].mean(0),summary['parent_means'][name],atol=2e-14,rtol=0)
        for steps in ([125] if d==2 else [15]):
            name=f'{d}d-i{steps:05d}';folder=S/'maps'/name;p=folder/'coordinates.f32.npy';receipt=read(folder/'complete.json')
            assert sha(p)==receipt['coordinate_sha256']
            state=S/'fits'/f'{d}d'/f'i{steps:05d}.npz'
            assert sha(state)==receipt['partial_state_sha256']
            with np.load(state,allow_pickle=False) as saved:
                assert int(saved['steps'])==steps
                for k in ['coordinates','gains','update']:assert saved[k].shape==(2005000,d) and np.isfinite(saved[k]).all()
            assert receipt['all_row_export_replayed'] and receipt['maximum_native_relative_displacement']<=5
            assert receipt==summary['geometry'][name]
            values[name],records[name]=load_scores(S/'scores'/name,metadata,sha(p))
            for panel in BUDGETS:
                assert records[name][panel]['binding']['map_receipt_sha256']==sha(folder/'complete.json')
            np.testing.assert_allclose(values[name].mean(0),summary['means'][name],atol=2e-14,rtol=0)
    expected=np.concatenate([values[f'{d}d-i{s:05d}']-values[f'{d}d-{control}']
        for d in [2,3] for s in ([125] if d==2 else [15]) for control in ['direct300K','support4M','priorPartial']],axis=1)
    np.testing.assert_array_equal(expected,np.load(S/'paired-query-differences.f64.npy'))
    assert sha(S/'paired-query-differences.f64.npy')==summary['paired_sha256']
    boot=np.load(S/'bootstrap-differences.f64.npy');assert boot.shape==(100000,54)
    assert sha(S/'bootstrap-differences.f64.npy')==summary['bootstrap_sha256']
    ci=np.quantile(boot,[.025/54,1-.025/54],axis=0).T
    assert len(summary['comparisons'])==2
    for i,row in enumerate(summary['comparisons']):
        d=row['dimension'];s=row['updates'];name=f'{d}d-i{s:05d}'
        assert row['key']==name and (d,s)==[(2,125),(3,15)][i]
        checks=[]
        for j,control in enumerate(['direct300K','support4M','priorPartial']):
            sl=slice((i*3+j)*9,(i*3+j+1)*9);mean=expected[:,sl].mean(0);rec=row['controls'][control]
            np.testing.assert_allclose(mean,rec['difference'],atol=2e-14,rtol=0)
            np.testing.assert_allclose(ci[sl],rec['family95_intervals'],atol=2e-14,rtol=0)
            a,b=records[name],records[f'{d}d-{control}']
            macro=min(float(np.min(np.asarray(a[p][cat][f])-b[p][cat][f]))
                for p in BUDGETS for cat in ['cohort_macro','continuity_cohort_macro'] for f in ['field','decade','type'])
            assert macro==rec['minimum_recall_and_continuity_cohort_macro_difference']
            threshold=.01 if control=='direct300K' else .005
            tight=bool(np.all(mean[[0,4]]>=threshold) and np.all(ci[sl][[0,4],0]>0))
            retention=bool(np.all(mean[[1,2,3,5,6,7,8]]>=-.005) and macro>=-.01)
            assert tight==rec['tight_gain_passed'] and retention==rec['retention_passed']
            assert (tight and retention)==rec['screen_passed']
            checks.append(tight and retention)
        assert row['passes_all_three_controls_and_geometry']==all(checks)
    selected={}
    for d in [2,3]:
        passing=[r for r in summary['comparisons'] if r['dimension']==d and r['passes_all_three_controls_and_geometry']]
        # Post-family exploratory choice: strongest dense tight recall among passing fixed endpoints.
        row=max(passing,key=lambda r:summary['means'][r['key']][4]) if passing else None
        selected[str(d)]={'key':row['key'],'coordinates':str(S/'maps'/row['key']/'coordinates.f32.npy'),
            'coordinate_sha256':sha(S/'maps'/row['key']/'coordinates.f32.npy'),
            'mean':summary['means'][row['key']]} if row else {
                'key':f'{d}d-i{STARTS[d]:05d}','coordinates':str(PARENTS[d]/f'maps/{d}d-i{STARTS[d]:05d}/coordinates.f32.npy'),
                'coordinate_sha256':sha(PARENTS[d]/f'maps/{d}d-i{STARTS[d]:05d}/coordinates.f32.npy'),
                'mean':summary['parent_means'][f'{d}d-priorPartial'],'retained_prior':True}
    result={'status':'passed','utc':now(),'summary_sha256':sha(S/'summary.json'),'result_audit_sha256':sha(S/'result-audit.json'),
        'terminal_sha256':sha(S/'production-terminal.json'),'all_processes_actually_exited':True,
        'all2_saved_states_and_map_hashes_checked':True,'all54_contrast_columns_means_and_saved_intervals_reconstructed':True,
        'all6_control_and2_final_screens_independently_recomputed':True,
        'bootstrap_scope':'Frozen scorer explicitly replayed all100K draws; this independent check verifies saved quantiles against all reconstructed per-query contrasts.',
        'selected_exploratory_development_maps':selected,'selection_rule':'Highest dense B15 among passing registered endpoints in each dimension; adaptive development selection, no untouched confirmation.',
        'seconds':time.monotonic()-started,'source_sha256':sha(Path(__file__)),'final_test_queries_used':False}
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'review':str(out),'seconds':result['seconds'],'selected':{k:v['key'] if v else None for k,v in selected.items()}}))

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
