"""Same baseline numerical replay with independently resolved legacy ID labels."""
from .baseline_catalog import *
from .baseline_catalog import _load_truth_panel
from .legacy_identity import query_identity

def validate(key):
    from scipy.stats import rankdata
    catalog=ROOT/'registrations/public-baseline-heldout-catalog-v1.json';c=next(x for x in read(catalog)['conditions'] if x['key']==key)
    sp=Path(c['score']['path']);assert bind(sp)==c['score'];s=read(sp);a,bindings=load_arrays(sp,s)
    md=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets'][c['dataset']]
    m=read(md['manifest']['path']);qi=np.asarray(np.load(md['query_ids']['path']),np.int64)
    rp=Path(m['role_id_arrays']['ref_heldout']);rp=rp if rp.is_absolute() else Path(md['manifest']['path']).parent/rp
    assert sha(rp)==m['role_id_sha256']['ref_heldout'];ri=np.asarray(np.load(rp),np.int64)
    q=np.load(c['coordinate_bindings']['dev_queries']['path'],mmap_mode='r');r=np.load(c['coordinate_bindings']['ref_heldout']['path'],mmap_mode='r')
    assert q.shape[0]==len(qi)==4096 and r.shape[0]==len(ri)==1000000 and q.shape[1]==r.shape[1]
    for binding in c['coordinate_bindings'].values():
        assert bind(binding['path']) == binding
    identity_encoding = None
    if c['score_schema']=='legacy':
        ident=s['identity'];u=ident['config']['user'];assert u['query_role']=='dev_queries'
        sr=s['source_role_identity'];oldmp=Path(sr['manifest_path']);assert sha(oldmp)==sr['manifest_sha256']
        oldm=read(oldmp);assert oldm['source']==m['source']
        for role in ['dev_queries','ref_heldout']:
            assert oldm['role_id_sha256'][role]==m['role_id_sha256'][role]
            assert oldm['role_array_sha256'][role]==m['role_array_sha256'][role]
        identity_encoding = query_identity(s, qi)
        assert ident['map_rank_identity']['reference_ids_set_sha256']==array_sha256(np.sort(ri))
        tp=Path(s['truth_dir'])/'truth.json';assert ident['truth_artifact_sha256'][str(tp)]==sha(tp)
    else:
        assert s['status']=='complete' and s['identity']['query_ids_sha256']==array_sha256(qi)
        assert s['identity']['reference_ids_set_sha256']==array_sha256(np.sort(ri));tp=Path(s['identity']['truth']['path'])
        assert bind(tp)==s['identity']['truth']
    tm,truth=_load_truth_panel(tp.parent)
    assert tm['query_ids_sha256']==array_sha256(qi) and tm['reference_ids_set_sha256']==array_sha256(np.sort(ri))
    for name in ['ids','offsets','weights']:np.testing.assert_array_equal(a['truth_'+name],truth[name])
    assert (a['coverage']==1).all() and (a['full_reference_count_after_self_exclusion']==1000000).all()
    np.testing.assert_array_equal(a['requested_budget'],np.broadcast_to([15,250,2000,100,1000,10000],(4096,6)))
    np.testing.assert_array_equal(a['actual_budget'],a['requested_budget'])
    replay=recall_at(a,a['requested_budget']);np.testing.assert_allclose(a['recall'],replay,rtol=0,atol=2e-15)
    expected=[s['score']['budgets'][label]['mean_recall'] for label in a['budget_labels']]
    np.testing.assert_allclose(replay.mean(axis=0),expected,rtol=0,atol=1e-14)
    order=np.argsort(ri,kind='stable');witnesses=[]
    for row in np.linspace(0,4095,6,dtype=int):
        distance=metrics._map_distance(q[row],r);first,last=truth['offsets'][row:row+2]
        positions=order[np.searchsorted(ri[order],truth['ids'][first:last])]
        for ix,pos in enumerate(positions):
            assert int((distance<distance[pos]).sum())==a['rank_strictly_closer'][first+ix]
            assert int((distance==distance[pos]).sum())==a['rank_tie_count'][first+ix]
        cutoff=np.partition(distance,14)[14];take=np.flatnonzero(distance<=cutoff);take=take[np.lexsort((ri[take],distance[take]))][:15]
        np.testing.assert_array_equal(ri[take],a['map_top15_reference_ids'][row]);witnesses.append(int(row))
    groups=np.load(md['groups']['path']);cohorts=[]
    for field,b in md['cohorts'].items():
        assert bind(b['path'])==b;labels=np.load(b['path'])
        for label in np.unique(labels):
            mask=labels==label;families=len(np.unique(groups[mask]));cohorts.append(dict(field=field,label=str(label),families=families,supported=families>=30,**describe(replay,mask)))
    # Query15th-source-neighbor distance is a source-only difficulty stratum,
    # distinct from the mean15-neighbor radii used by density-v3.
    ranks=(rankdata(truth['cutoff'],method='average')-.5)/len(qi);bins=np.minimum((ranks*5).astype(int),4)
    strata=[dict(quintile=i,source_cutoff_min=float(truth['cutoff'][bins==i].min()),source_cutoff_max=float(truth['cutoff'][bins==i].max()),
        **describe(replay,bins==i)) for i in range(5) if (bins==i).any()]
    result=dict(status='passed',failures=[],key=key,dataset=c['dataset'],method=c['method'],training_rows=c['training_rows'],
        score=bind(sp),fit=bind(c['fit']),fit_review=bind(c['review']),coordinates=c['coordinate_bindings'],arrays=bindings,
        source_truth=bind(tp),role_manifest=md['manifest'],metadata=bind(ROOT/'registrations/public-dev-metadata-v1.json'),
        query_identity=array_sha256(qi),reference_identity=array_sha256(np.sort(ri)),budget_labels=a['budget_labels'].tolist(),
        retrieval=describe(replay),cohorts=cohorts,query_source15_distance_quintiles=strata,
        source_excess=metrics._distance_excess_summary(a['top15_source_distance_excess']),
        full_reference_scalar_witnesses=witnesses,all_six_budget_arithmetic_replayed=True,
        fit_and_both_coordinate_hashes_match_reviewed_catalog=True,protected_roles_opened=False,
        legacy_query_identity_encoding=identity_encoding,
        identity_adapter=bind(Path(__file__).with_name('legacy_identity.py')),
        identity_adapter_qualification=bind(ROOT/'reports/legacy-query-identity-qualification-v2.json'),
        source=bind(Path(__file__)),completed_utc=now())
    write(ROOT/'reports/baseline-validated'/(key+'.json'),result)
    print('BASELINE VALIDATED',key,result['retrieval']['means'],flush=True)



if __name__ == '__main__':
    key = sys.argv[1]
    rp = ROOT/'registrations/baseline-legacy-identity-v3.json'
    reg = read(rp)
    assert key in reg['keys']
    assert bind(Path(__file__)) == reg['validator']
    qual = read(reg['qualification']['path'])
    assert qual['status'] == 'passed' and qual['source'] == bind(Path(__file__).with_name('legacy_identity.py'))
    validate(key)
