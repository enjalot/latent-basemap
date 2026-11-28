"""Post-exit review of fixed fresh-query replication and its preserved recoveries."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,time
import numpy as np
C=Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S=C/'fresh-query-replication-v4';CODE=C/'fresh-query-replication-code-v4'
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def exited(row):
    p=Path(f'/proc/{row["pid"]}/stat')
    if not p.exists():return True
    v=p.read_text().rsplit(')',1)[1].split();return v[0]=='Z' or v[19]!=str(row['start_ticks'])
def run():
    started=time.monotonic();plan=read(S/'contract.json');execution=read(S/'execution.json')
    assert sha(S/'contract.json')==execution['contract_sha256']
    for folder,h in {str(CODE):execution['manifest_sha256'],**plan['dependencies']}.items():
        p=Path(folder);assert sha(p/'manifest.json')==h
        for n,digest in read(p/'manifest.json').items():assert sha(p/n)==digest
    for p,h in plan['input_sha256'].items():assert sha(Path(p))==h,p
    for phase in ['source','production']:
        t=read(S/f'{phase}-terminal.json');assert t['status']=='complete' and t['all_workers_reaped']
        assert exited(read(S/f'{phase}-launch.json'))
        for row in t['workers']:assert row['returncode']==0 and exited(row)
    summary=read(S/'summary.json');audit=read(S/'result-audit.json')
    assert summary['status']=='complete' and audit['status']=='passed'
    assert audit['summary_sha256']==sha(S/'summary.json')
    assert read(S/'production-terminal.json')['summary_sha256']==sha(S/'summary.json')
    ids=np.load(S/'query_store_rows.u32.npy');assert len(np.unique(ids))==5000 and ids.min()>=260000
    np.testing.assert_array_equal(ids,np.load(C/'fresh-query-replication-v1/query_store_rows.u32.npy'))
    assert not np.intersect1d(ids,np.load(C/'density-2m-v1/reference_store_rows.u32.npy')).size
    metadata=read(S/'query-metadata.json');np.testing.assert_array_equal([r['store_row'] for r in metadata],ids)
    for p in read(S/'data-preparation.json')['exclusion_paths']:assert not np.intersect1d(ids,np.load(p,mmap_mode='r')).size
    neighbors=read(S/'neighbors-complete.json');assert neighbors['status']=='passed'
    for n,h in neighbors['files'].items():assert sha(S/n)==h
    found=np.load(S/'calibration-found.u32.npy');truth=np.load(S/'calibration-truth.u32.npy')
    recall=np.array([np.isin(a,b).sum()/30 for a,b in zip(found,truth)])
    assert recall.mean()>=.995 and np.quantile(recall,.1)>=1
    assert float(recall.mean())==neighbors['calibration_mean']
    assert float(np.quantile(recall,.1))==neighbors['calibration_p10']
    values={};cohorts={};maximum={}
    for name,binding in summary['maps'].items():
        d=int(name[0]);kind=name[3:];p=S/'maps'/name/'coordinates.f32.npy';assert sha(p)==binding['coordinate_sha256']
        points=np.load(p,mmap_mode='r');assert points.shape==(2005000,d) and np.isfinite(points).all()
        if kind=='native':parent=C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy'
        elif kind=='affine':parent=C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy'
        elif kind=='selected':parent=Path(plan['intent']['selected_maps'][str(d)]['coordinates'])
        else:assert kind=='provider' and d==2;parent=C/'density-2m-v1/maps/provider/coordinates.f32.npy'
        assert sha(parent)==binding['source_reference_map_sha256']
        np.testing.assert_array_equal(points[:2000000],np.load(parent,mmap_mode='r')[:2000000])
        if kind!='provider':
            q=np.load(S/f'{kind}-{d}d.f32.npy');np.testing.assert_array_equal(points[2000000:],q)
            if kind!='native':
                direct=np.load(S/f'native-{d}d.f32.npy')
                maximum[name]=float(np.linalg.norm(q.astype(np.float64)-direct,axis=1).max());assert maximum[name]<=5
        else:
            atlas=np.load(C.parent.parent/'supplied-atlas/coordinates.f32.npy',mmap_mode='r')
            np.testing.assert_array_equal(points[2000000:],atlas[np.load(S/'query_source_rows.u32.npy')])
        assembled=[];macro_values=[]
        for panel,n in [('original250k',250000),('density2m',2000000)]:
            f=S/'scores'/name/panel;r=read(f/'score.json')
            assert r['queries']==5000 and r['references']==n and not r['final_test_queries_used']
            assert sha(f/'recall.f64.npy')==r['recall_sha256'] and sha(f/'continuity.f64.npy')==r['continuity_sha256']
            a=np.load(f/'recall.f64.npy');b=np.load(f/'continuity.f64.npy')
            np.testing.assert_allclose(a.mean(0),r['recall'],atol=2e-14,rtol=0)
            np.testing.assert_allclose(b.mean(),r['continuity'],atol=2e-14,rtol=0)
            for field in ['field','decade','type']:
                label=np.array([v[field] or 'unknown' for v in metadata])
                groups=[np.flatnonzero(label==v) for v in sorted(set(label)) if np.sum(label==v)>=20]
                am=np.mean([a[g].mean(0) for g in groups],axis=0);bm=np.mean([b[g].mean() for g in groups])
                np.testing.assert_allclose(am,r['cohort_macro'][field],atol=2e-14,rtol=0)
                np.testing.assert_allclose(bm,r['continuity_cohort_macro'][field],atol=2e-14,rtol=0)
                macro_values.extend(am.tolist()+[float(bm)])
            columns=[r['budgets'].index(k) for k in ([15,250,2000] if n==250000 else [15,250,2000,16000])]
            assembled.extend([a[:,i] for i in columns]+[b])
        a=np.stack(assembled,axis=1);assert a.shape==(5000,9)
        np.testing.assert_array_equal(a,np.load(S/'scores'/name/'metrics.f64.npy'))
        np.testing.assert_allclose(a.mean(0),summary['means'][name],atol=2e-14,rtol=0)
        values[name]=a;cohorts[name]=np.array(macro_values)
    difference=np.concatenate([values[r['selected']]-values[r['control']] for r in summary['contrasts']],axis=1)
    np.testing.assert_array_equal(difference,np.load(S/'paired-query-differences.f64.npy'))
    assert difference.shape==(5000,45) and sha(S/'paired-query-differences.f64.npy')==summary['paired_sha256']
    boot=np.load(S/'bootstrap.f64.npy');assert boot.shape==(100000,45)
    assert sha(S/'bootstrap.f64.npy')==summary['bootstrap_sha256']
    bounds=np.quantile(boot,[.025/45,1-.025/45],axis=0).T
    screens={}
    for i,r in enumerate(summary['contrasts']):
        delta=difference[:,i*9:i*9+9].mean(0);interval=bounds[i*9:i*9+9]
        np.testing.assert_allclose(delta,r['difference'],atol=2e-14,rtol=0)
        np.testing.assert_array_equal(interval,r['family95_intervals'])
        cohort=float(np.min(cohorts[r['selected']]-cohorts[r['control']]))
        np.testing.assert_allclose(cohort,r['minimum_cohort_macro_difference'],atol=2e-14,rtol=0)
        if not r['external']:
            threshold=.01 if r['control'].endswith('-native') else .005
            gain=bool(np.all(delta[[0,4]]>=threshold) and np.all(interval[[0,4],0]>0))
            retain=bool(np.all(delta[[1,2,3,5,6,7,8]]>=-.005) and cohort>=-.01)
            assert gain==r['tight_gain_passed'] and retain==r['retention_passed']
            assert (gain and retain)==r['replication_screen_passed']
            screens[r['selected']+'-minus-'+r['control']]=gain and retain
    for d in [2,3]:assert summary['replication_passes'][str(d)]==all(v for k,v in screens.items() if k.startswith(f'{d}d-'))
    assert audit['all100K_bootstrap_draws_replayed'] and not summary['selection_changed']
    result={'status':'passed','utc':datetime.now(timezone.utc).isoformat(),
        'summary_sha256':sha(S/'summary.json'),'all_input_and_frozen_source_hashes_checked':True,
        'all_source_and_production_processes_actually_exited':True,
        'same5000_queries_all_training_research_reference_roles_disjoint':True,
        'all7_reference_maps_query_exports_9metrics_and_cohorts_reconstructed':True,
        'all45_contrast_columns_and_saved_intervals_reconstructed':True,
        'all4_control_screens_reconstructed':screens,'replication_passes':summary['replication_passes'],
        'source_calibration_mean':float(recall.mean()),'maximum_native_relative_movement':maximum,
        'bootstrap_scope':'Frozen scorer explicitly replayed all100K draws; post-review reconstructs all columns and saved quantiles, without an additional redundant bootstrap run.',
        'seconds':time.monotonic()-started,'source_sha256':sha(Path(__file__)),
        'final_test_queries_used':False,'selection_changed':False}
    with (S/'post-completion-review-v1.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
if __name__=='__main__':run()
