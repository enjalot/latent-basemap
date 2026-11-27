"""Fixed prospective comparisons; no selection or parameter changes from fresh scores."""
import sys
from replication_common import *
from threadpoolctl import threadpool_limits
from score_helpers import score,verify_metrics,explicit_bootstrap,paired_bootstrap,BUDGETS

def macro(a,b):
    return min(float(np.min(np.asarray(a[p][kind][field])-b[p][kind][field]))
        for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro'] for field in ['field','decade','type'])

def run():
    started=time.monotonic();plan=qualify(True);assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    for filename in ['native-complete.json','placement-qualification.json','neighbors-complete.json','placement-complete.json','truth-complete.json']:
        assert read(S/filename)['status']=='passed'
    for d in [2,3]:
        assert sha(S/f'native-{d}d.f32.npy')==read(S/'native-complete.json')['dimensions'][str(d)]['coordinate_sha256']
        for n,h in read(S/'placement-complete.json')['dimensions'][str(d)]['files'].items():assert sha(S/n)==h
    metadata=read(S/'query-metadata.json');ids=np.load(S/'query_store_rows.u32.npy')
    np.testing.assert_array_equal([v['store_row'] for v in metadata],ids)
    truths={};records={};values={};witnesses={};maps={}
    for panel in BUDGETS:
        folder=S/'truth'/panel;r=read(folder/'complete.json')
        for n,h in r['files'].items():assert sha(folder/n)==h
        truths[panel]=tuple(np.load(folder/n) for n in ['offsets.u64.npy','reference_indices.u32.npy','mass.f64.npy'])
    for d,kind in [(d,k) for d in [2,3] for k in ['native','affine','selected']]+[(2,'provider')]:
        guard();name=f'{d}d-{kind}';folder=S/'maps'/name;folder.mkdir(parents=True)
        path=folder/'coordinates.f32.npy';source=parent_map(d,kind)
        assert sha(source)==plan['input_sha256'][str(source)]
        points=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(2005000,d))
        points[:2000000]=np.load(source,mmap_mode='r')[:2000000]
        if kind=='provider':
            atlas=ROOT/'supplied-atlas/coordinates.f32.npy';assert sha(atlas)==plan['input_sha256'][str(atlas)]
            points[2000000:]=np.load(atlas,mmap_mode='r')[np.load(S/'query_source_rows.u32.npy')]
        else:points[2000000:]=np.load(S/f'{kind}-{d}d.f32.npy')
        points.flush();assert np.isfinite(points).all()
        binding={'contract_sha256':sha(S/'contract.json'),'coordinate_sha256':sha(path),'source_reference_map_sha256':sha(source),
            'query_ids_sha256':sha(S/'query_store_rows.u32.npy'),'dimension':d,'kind':kind,'fresh_query_replication':True}
        write(folder/'complete.json',{'status':'complete',**binding,'final_test_queries_used':False});maps[name]=binding
        target=S/'scores'/name;target.mkdir(parents=True)
        write(S/'score-progress.json',{'utc':now(),'case':name,'status':'scoring'})
        actual,_=score(points,target,binding,metadata,truths,guard)
        replay,records[name],witnesses[name]=verify_metrics(target,points,metadata,truths,guard)
        np.testing.assert_array_equal(actual,replay);values[name]=actual
        np.save(target/'metrics.f64.npy',actual)
        write(target/'complete.json',{'status':'passed','utc':now(),'mean':actual.mean(0).tolist(),'metrics_sha256':sha(target/'metrics.f64.npy'),'final_test_queries_used':False})
    contrasts=[];differences=[]
    for d in [2,3]:
        for control in ['native','affine']:
            a,b=f'{d}d-selected',f'{d}d-{control}';contrasts.append({'selected':a,'control':b,'external':False});differences.append(values[a]-values[b])
    contrasts.append({'selected':'2d-selected','control':'2d-provider','external':True});differences.append(values['2d-selected']-values['2d-provider'])
    delta=np.concatenate(differences,axis=1);assert delta.shape==(5000,45)
    write(S/'score-progress.json',{'utc':now(),'status':'family_analysis'})
    boot=paired_bootstrap(delta,100000,2026101847,guard)
    independent=np.stack([values[r['selected']][:,j]-values[r['control']][:,j] for r in contrasts for j in range(9)],axis=1)
    np.testing.assert_array_equal(delta,independent)
    replay=explicit_bootstrap(independent,100000,2026101847,guard)
    np.testing.assert_allclose(boot,replay,atol=5e-14,rtol=0)
    bounds=np.quantile(boot,[.025/45,1-.025/45],axis=0).T
    for i,row in enumerate(contrasts):
        mean=differences[i].mean(0);interval=bounds[i*9:i*9+9]
        cohort=macro(records[row['selected']],records[row['control']])
        row.update(difference=mean.tolist(),family95_intervals=interval.tolist(),minimum_cohort_macro_difference=cohort)
        if not row['external']:
            threshold=.01 if row['control'].endswith('-native') else .005
            row['tight_gain_passed']=bool(np.all(mean[[0,4]]>=threshold) and np.all(interval[[0,4],0]>0))
            row['retention_passed']=bool(np.all(mean[[1,2,3,5,6,7,8]]>=-.005) and cohort>=-.01)
            row['replication_screen_passed']=row['tight_gain_passed'] and row['retention_passed']
    np.save(S/'paired-query-differences.f64.npy',delta);np.save(S/'bootstrap.f64.npy',boot)
    summary={'status':'complete','utc':now(),'contract_sha256':sha(S/'contract.json'),'metrics':METRICS,
        'means':{k:v.mean(0).tolist() for k,v in values.items()},'contrasts':contrasts,
        'replication_passes':{str(d):all(r['replication_screen_passed'] for r in contrasts if not r['external'] and r['selected']==f'{d}d-selected') for d in [2,3]},
        'bootstrap_family_size':45,'bootstrap_draws':100000,'bootstrap_seed':2026101847,
        'bootstrap_sha256':sha(S/'bootstrap.f64.npy'),'paired_sha256':sha(S/'paired-query-differences.f64.npy'),
        'maps':maps,'seconds':time.monotonic()-started,'selection_changed':False,
        'scope':'Fresh query identities from the qualified unused pool tail; fixed reference populations. Provider fitting membership unknown. No new tuning or model selection.',
        'final_test_queries_used':False}
    write(S/'summary.json',summary)
    write(S/'result-audit.json',{'status':'passed','utc':now(),'summary_sha256':sha(S/'summary.json'),
        'all_metrics_and_cohorts_reconstructed':True,'metric_witnesses':witnesses,
        'all100K_bootstrap_draws_replayed':True,'maximum_bootstrap_difference':float(np.max(abs(boot-replay))),
        'final_test_queries_used':False})

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
