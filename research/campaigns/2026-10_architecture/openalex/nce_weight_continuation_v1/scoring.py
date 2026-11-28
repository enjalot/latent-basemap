"""Fixed family, immutable milestone evaluation and independently replayed paired bootstrap."""
import sys
from common import *
from checkpoint_audit import audit_milestone
sys.path.insert(0,str(C/'priority-code-v1'))
sys.path.insert(0,str(C/'native-local-cap-code-v1'))
sys.path.insert(0,str(C/'native-init-tsne-audit-code-v1'))
from campaign_native_local_cap import score, BUDGETS
from campaign_density_score import truth_arrays
from audit_native_init_result import verify_metrics, explicit_bootstrap
from local_cap_geometry import paired_bootstrap
from projection import similarity, transform, totalcap, scalar_cap


def control_paths(d, kind, kernel=None):
    if kind == 'matchedParent100K':
        assert kernel in ['native','student']
        name=f'{d}d-{kernel}-high'
        return (C/f'nce-kernel-noise-training-v1/fits/{name}/u100000/coordinates.f32.npy',
                C/f'nce-kernel-noise-training-v1/scores/{name}/u100000/bounded')
    if kind == 'direct300K':
        return (C/f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy',
                C/f'native-local-cap-v1/control-{d}d')
    assert kind == 'support4M'
    return (C/f'support4m-refinement-v2/maps/{d}d/affine/coordinates.f32.npy',
            C/f'support4m-refinement-v2/scores/{d}d/affine')


def cohort_difference(left,right):
    values = []
    for panel in BUDGETS:
        for category in ['cohort_macro','continuity_cohort_macro']:
            for field in ['field','decade','type']:
                values.extend(np.atleast_1d(np.asarray(left[panel][category][field])-
                                           np.asarray(right[panel][category][field])).tolist())
    return float(min(values))


def evidence():
    metadata = read(ROOT/'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata],np.arange(250000,255000))
    np.testing.assert_array_equal([r['row'] for r in metadata],np.load(C/'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k':truth_arrays(ROOT/'validation/source-truth'),
              'density2m':truth_arrays(C/'density-2m-v1/source-truth',nested=True)}
    return metadata,truths


def verify_projection(folder,case):
    rec = read(folder/'complete.json')
    assert rec['binding'] == binding(case) and rec['completed_additional'] == rec['milestone']
    for name,value in rec['files'].items():
        assert sha256(folder/name) == value
    d = case['dimension']
    raw_training = np.load(folder/'training-raw.f32.npy')
    assert raw_training.shape == (N,d) and np.isfinite(raw_training).all()
    native = np.load(C/f'training-generalization-v1/native-{d}d-training.f32.npy')
    fit = similarity(raw_training,native)
    saved = read(folder/'alignment.json')
    for field in ['rotation','scale','translation','source_centered_sum_squares']:
        np.testing.assert_allclose(fit[field],saved[field],atol=2e-10,rtol=2e-10)
    assert fit['degenerate_fallback'] == saved['degenerate_fallback']
    # Independent blockwise cross-moment fit; avoids sharing the centered matrix reduction.
    x,y = raw_training.astype(np.float64),native.astype(np.float64)
    sx,sy = x.sum(0),y.sum(0)
    cov = np.zeros((d,d)); xx = 0.
    for begin in range(0,len(x),32768):
        guard()
        a,b = x[begin:begin+32768],y[begin:begin+32768]
        cov += a.T@b
        xx += float(np.sum(a*a))
    cov -= np.outer(sx,sy)/N
    var = xx-float(sx@sx)/N
    if not saved['degenerate_fallback']:
        u,s,vt = np.linalg.svd(cov)
        np.testing.assert_allclose(saved['rotation'],u@vt,atol=2e-9,rtol=2e-9)
        np.testing.assert_allclose(saved['scale'],s.sum()/var,atol=2e-9,rtol=2e-9)
    raw = np.load(folder/'evaluation-raw.f32.npy')
    direct = np.load(control_paths(d,'direct300K')[0])
    capped = np.load(folder/'coordinates.f32.npy')
    assert raw.shape == capped.shape == (2005000,d) and np.isfinite(raw).all()
    expected,active = totalcap(direct,transform(raw,saved))
    np.testing.assert_array_equal(capped,expected)
    movement = np.linalg.norm(capped.astype(np.float64)-direct,axis=1)
    assert np.all(movement <= 5) and int(active.sum()) == rec['capped_rows']
    assert float(movement.max()) == rec['maximum_movement']
    rows = [0,1,271,250000,1999999,2000000,2004999]
    np.testing.assert_array_equal(capped[rows],scalar_cap(direct[rows],transform(raw[rows],saved)))
    return {'status':'passed','alignment_independent_cross_moments_passed':True,
            'entire_cap_replayed_exactly':True,'all_movement_at_most5':True,
            'milestone_receipt_sha256':sha256(folder/'complete.json')}


def score_one(case,milestone,metadata,truths):
    folder = STUDY/'fits'/case['name']/f'u{milestone:06d}'
    target = STUDY/'scores'/case['name']/f'u{milestone:06d}'
    if (target/'complete.json').exists():
        return
    target.mkdir(parents=True,exist_ok=False)
    checkpoint = audit_milestone(folder,case)
    audit = verify_projection(folder,case)
    kinds = ['bounded','raw'] if milestone == 200000 else ['bounded']
    records = {}
    for kind in kinds:
        guard()
        path = folder/('coordinates.f32.npy' if kind == 'bounded' else 'evaluation-raw.f32.npy')
        points = np.load(path)
        out = target/kind
        out.mkdir()
        bound = {'contract_sha256':sha256(STUDY/'contract.json'),'case':case,'milestone':milestone,
                 'coordinate_sha256':sha256(path),'projection':kind,
                 'fit_receipt_sha256':sha256(folder/'complete.json')}
        values,scores = score(points,out,bound,metadata,truths,guard)
        verified,again,witnesses = verify_metrics(out,points,metadata,truths,guard)
        np.testing.assert_array_equal(values,verified)
        np.save(out/'metrics.f64.npy',values)
        records[kind] = {'mean':values.mean(0).tolist(),
                         'metrics_sha256':sha256(out/'metrics.f64.npy'),
                         'score_sha256':{p:sha256(out/p/'score.json') for p in BUDGETS},
                         'independent_metric_reductions_and_witnesses':witnesses}
    write_json(target/'complete.json',{'status':'complete','utc':now(),'case':case,
        'milestone':milestone,'projection_audit':audit,'checkpoint_audit':checkpoint,'results':records,
        'primary_endpoint':milestone==200000,'raw_is_descriptive_only':True,'final_test_queries_used':False})


def final_analysis(metadata,truths):
    from continuation_analysis import analyze_family
    return analyze_family(metadata,truths,control_paths,cohort_difference,verify_metrics,paired_bootstrap,explicit_bootstrap)


def run():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    qualify()
    metadata,truths = evidence()
    while True:
        guard()
        pending = []
        for case in cases():
            for milestone in [150000,200000]:
                fit = STUDY/'fits'/case['name']/f'u{milestone:06d}'/'complete.json'
                result = STUDY/'scores'/case['name']/f'u{milestone:06d}'/'complete.json'
                if fit.exists() and not result.exists():
                    write_json(STUDY/'score-progress.json',{'status':'scoring','utc':now(),'case':case['name'],'milestone':milestone})
                    score_one(case,milestone,metadata,truths)
                if not result.exists():
                    pending.append([case['name'],milestone])
        if not pending:
            break
        if (STUDY/'fit-error.json').exists():
            raise RuntimeError('GPU fit incomplete; completed scores retained')
        time.sleep(5)
    write_json(STUDY/'score-progress.json',{'status':'family_analysis','utc':now()})
    final_analysis(metadata,truths)


if __name__ == '__main__':
    import signal
    import traceback
    from threadpoolctl import threadpool_limits
    def interrupt(*unused):
        raise InterruptedError('Own NCE scoring interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    signal.signal(signal.SIGINT,interrupt)
    try:
        with threadpool_limits(limits=4):
            run()
    except BaseException:
        write_json(STUDY/'score-error.json',{'status':'incomplete','utc':now(),'traceback':traceback.format_exc(),
            'partial_outputs_retained':True,'final_test_queries_used':False})
        raise
