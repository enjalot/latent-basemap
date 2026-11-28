"""Score the fixed50-step affine transfer and independently replay decisions."""
import pickle
from threadpoolctl import threadpool_limits
from affine_transfer_common import *
from affine_displacement import affine_displacement, scalar_lstsq
from campaign_native_local_cap import score, BUDGETS
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics, explicit_bootstrap
from campaign_density_score import truth_arrays


def macro_difference(left, right):
    return min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
               for p in BUDGETS for kind in ['cohort_macro', 'continuity_cohort_macro']
               for field in ['field', 'decade', 'type'])


def run():
    started = time.monotonic(); plan = qualify(); w = window()
    check = lambda: guard(w['deadline_timestamp'], 8)
    assert read(STUDY/'math-qualification.json')['status'] == 'passed'
    if any((STUDY/n).exists() for n in ['maps', 'summary.json', 'result-audit.json']):
        raise FileExistsError('Preserve affine-transfer attempt')
    receipt = read(SNAPSHOT/'complete.json'); binding = read(PRIOR/'fit/contract.json')
    assert receipt['completed_updates'] == 50 and receipt['binding'] == binding
    checked(SNAPSHOT/'state.pkl', receipt['checkpoint_sha256'])
    checked(SNAPSHOT/'anchors.f64.npy', receipt['coordinate_sha256'])
    checked(PRIOR/'full-restart-qualification.json', receipt['qualification_sha256'])
    with (SNAPSHOT/'state.pkl').open('rb') as f:
        state = pickle.load(f)
    assert state['completed_updates'] == 50 and state['binding'] == binding
    np.testing.assert_array_equal(state['coordinates'], np.load(SNAPSHOT/'anchors.f64.npy'))
    assert all(np.isfinite(x).all() for x in state['optimizer'].values())
    del state
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT/'validation/source-truth'),
              'density2m': truth_arrays(C/'density-2m-v1/source-truth', nested=True)}
    base = np.load(DIRECT); native, movements = geometry()
    nearest = np.load(SEARCH/'nearest.u32.npy', mmap_mode='r')
    similarity = np.load(SEARCH/'cosine.f32.npy', mmap_mode='r')
    controls = ['direct', 'translation']; names = [name(r) for r in RIDGES]
    values, records, witnesses = {}, {}, {}
    for control, folder, coords in [('direct', C/'native-local-cap-v1/control-2d', base),
            ('translation', PRIOR/'scores/i00050-uncapped', np.load(TRANSLATION))]:
        values[control], records[control], witnesses[control] = verify_metrics(folder, coords, metadata, truths, check)
    for ridge in RIDGES:
        check(); case = name(ridge); folder = STUDY/'maps'/case
        folder.mkdir(parents=True, exist_ok=False)
        points = np.lib.format.open_memmap(folder/'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=base.shape)
        norms = np.empty((len(base), 3), dtype=np.float64); zero_geometry_rows = 0
        map_started = time.monotonic()
        for begin in range(0, len(base), 8192):
            check(); end = min(begin+8192, len(base))
            points[begin:end], diagnostics = affine_displacement(base[begin:end], native, movements,
                nearest[begin:end], similarity[begin:end], ridge)
            zero_geometry_rows += diagnostics['zero_geometry_rows']
            for column, field in enumerate(['linear_norm', 'translation_norm', 'displacement_norm']):
                norms[begin:end, column] = diagnostics[field]
        points.flush()
        write_json(folder/'complete.json', {'status':'complete', 'ridge':ridge,
            'contract_sha256':sha256(STUDY/'contract.json'), 'snapshot_receipt_sha256':sha256(SNAPSHOT/'complete.json'),
            'coordinate_sha256':sha256(folder/'coordinates.f32.npy'),
            'zero_geometry_rows':zero_geometry_rows, 'norm_fields':['linear','translation','total_displacement'],
            'norm_mean':norms.mean(axis=0).tolist(),
            'norm_quantiles_50_90_99_999_max':np.quantile(norms,[.5,.9,.99,.999,1],axis=0).tolist(),
            'mapping_seconds':time.monotonic()-map_started, 'final_test_queries_used':False})
        del norms
        output = STUDY/'scores'/case; output.mkdir(parents=True, exist_ok=False)
        values[case], records[case] = score(points, output,
            {'map_receipt_sha256':sha256(folder/'complete.json'),
             'coordinate_sha256':sha256(folder/'coordinates.f32.npy')}, metadata, truths, check)
        write_json(output/'complete.json', {'status':'complete', 'coordinate_sha256':sha256(folder/'coordinates.f32.npy'),
            'score_sha256':{p:sha256(output/p/'score.json') for p in BUDGETS}, 'final_test_queries_used':False})
        write_json(STUDY/'score-progress.json', {'status':'scoring','complete_cases':list(values),'updated_utc':now()})
    delta = np.concatenate([values[n]-values[c] for n in names for c in controls], axis=1)
    assert delta.shape == (5000, 36)
    bootstrap = paired_bootstrap(delta, plan['bootstrap_resamples'], plan['bootstrap_seed'], check)
    ci = np.quantile(bootstrap, [.025/36, 1-.025/36], axis=0).T
    comparisons = []
    for j, case in enumerate(names):
        candidate = {'name':case, 'controls':{}}
        for k, control in enumerate(controls):
            offset = 9*(2*j+k); mean = delta[:, offset:offset+9].mean(axis=0)
            worst = macro_difference(records[case], records[control])
            threshold = .01 if control == 'direct' else .005
            keep = min(mean[[1,2,3,5,6,7,8]]) >= -.005 and worst >= -.01
            gain = min(mean[[0,4]]) >= threshold and min(ci[offset+np.array([0,4]),0]) > 0
            candidate['controls'][control] = {'difference':mean.tolist(),
                'family95_intervals':ci[offset:offset+9].tolist(), 'tight_gain_requirement':threshold,
                'minimum_cohort_macro_difference':worst, 'retention_passed':bool(keep),
                'screen_passed':bool(keep and gain)}
        candidate['passes_both_controls'] = all(row['screen_passed'] for row in candidate['controls'].values())
        comparisons.append(candidate)
    np.save(STUDY/'paired-query-differences.f64.npy', delta)
    np.save(STUDY/'bootstrap-differences.f64.npy', bootstrap)
    write_json(STUDY/'summary.json', {'status':'complete','completed_utc':now(),
        'contract_sha256':sha256(STUDY/'contract.json'), 'metrics':METRICS, 'family_size':36,
        'bootstrap_resamples':plan['bootstrap_resamples'], 'bootstrap_seed':plan['bootstrap_seed'],
        'means':{n:v.mean(axis=0).tolist() for n,v in values.items()}, 'candidates':comparisons,
        'paired_query_sha256':sha256(STUDY/'paired-query-differences.f64.npy'),
        'bootstrap_sha256':sha256(STUDY/'bootstrap-differences.f64.npy'),
        'seconds_before_audit':time.monotonic()-started, 'no_automatic_further_extension':True,
        'final_test_queries_used':False})
    # Persisted output, augmented-design scalar solutions, independent coefficient
    # construction and explicit-index resampling audit the vectorized pipeline.
    audited = {k:values[k] for k in controls}; audited_records = {k:records[k] for k in controls}
    row_indices = np.array([0,1,271,249999,250000,1000000,1999999,2000000,2000271,2004999])
    audits = {}
    for ridge in RIDGES:
        case = name(ridge); folder = STUDY/'maps'/case; receipt = read(folder/'complete.json')
        checked(folder/'coordinates.f32.npy',receipt['coordinate_sha256'])
        points = np.load(folder/'coordinates.f32.npy')
        scalar = scalar_lstsq(base[row_indices],native,movements,nearest[row_indices],similarity[row_indices],ridge)
        np.testing.assert_allclose(points[row_indices],scalar,atol=2e-6,rtol=1e-6)
        audited[case],audited_records[case],metric_witnesses = verify_metrics(STUDY/'scores'/case,points,metadata,truths,check)
        np.testing.assert_array_equal(audited[case],values[case])
        audits[case] = {'scalar_lstsq_max_absolute_error':float(abs(points[row_indices]-scalar).max()),
                       'witness_rows':row_indices.tolist(),'metric_witnesses':metric_witnesses}
    coefficients = np.array([[-1,0,1,0],[0,-1,1,0],[-1,0,0,1],[0,-1,0,1]],dtype=np.int64)
    independent = np.einsum('ck,kqm->qcm',coefficients,np.stack([audited[n] for n in controls+names])).reshape(5000,36)
    np.testing.assert_array_equal(independent,delta)
    replay = explicit_bootstrap(independent,plan['bootstrap_resamples'],plan['bootstrap_seed'],check)
    np.testing.assert_allclose(replay,bootstrap,atol=5e-14,rtol=0)
    replay_ci = np.quantile(replay,[.025/36,1-.025/36],axis=0).T
    np.testing.assert_allclose(replay_ci,ci,atol=5e-14,rtol=0)
    for j,candidate in enumerate(comparisons):
        flags = []
        for k,control in enumerate(controls):
            offset=9*(2*j+k); row=candidate['controls'][control]
            mean=independent[:,offset:offset+9].mean(axis=0)
            left,right=audited_records[candidate['name']],audited_records[control]
            worst=min(float(np.min(np.asarray(left[p][kind][field])-right[p][kind][field]))
                for p in BUDGETS for kind in ['cohort_macro','continuity_cohort_macro']
                for field in ['field','decade','type'])
            np.testing.assert_allclose(worst,row['minimum_cohort_macro_difference'],atol=1e-14,rtol=0)
            keep=all(mean[m]>=-.005 for m in [1,2,3,5,6,7,8]) and worst>=-.01
            gain=all(mean[m]>=(.01 if control=='direct' else .005) and replay_ci[offset+m,0]>0 for m in [0,4])
            assert row['retention_passed']==keep and row['screen_passed']==(keep and gain)
            flags.append(bool(keep and gain))
        assert candidate['passes_both_controls']==all(flags)
    write_json(STUDY/'result-audit.json',{'status':'passed','completed_utc':now(),
        'summary_sha256':sha256(STUDY/'summary.json'),'candidate_audits':audits,
        'all36_contrasts_and4_control_screens_replayed':True,
        'bootstrap_max_absolute_difference':float(abs(replay-bootstrap).max()),
        'seconds_total':time.monotonic()-started,'worker_sha256':sha256(Path(__file__)),
        'final_test_queries_used':False})


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
