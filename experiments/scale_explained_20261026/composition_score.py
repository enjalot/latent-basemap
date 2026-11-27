"""Global and original-owner retrieval after density plus selective search."""
from .common import *
from .jobs import spec, enqueue
from . import map_score as score
import numpy as np
import sys
import time

REG = ROOT/'registrations/density-halving-scoring-v2.json'
PLACE_REG = ROOT/'registrations/density-halving-composition-v1.json'


def register():
    from experiments.openalex_scale48_20261024.global_structure_core import family_summary
    cases = []
    for c in read(PLACE_REG)['cases']:
        fit = read(checked(c['fit'])); native = read(checked(c['native_fit']))
        panel = fit['panel']; assert panel == native['panel']
        name = Path(c['fit']['path']).parent.name
        native_name = Path(c['native_fit']['path']).parent.name
        cases.append(dict(**c, placement_path=str(ROOT/'placements/density-halving'/c['key']/'receipt.json'),
            density_four_start_score=bind(PRIOR/'scores'/name/'querymultistart_ff4_s2'/panel/'summary.json'),
            native_halving_score=bind(PRIOR/'scores'/native_name/'queryrace_halving8to4'/panel/'summary.json')))
    immutable(REG, dict(status='registered', source=bind(__file__), scorer=bind(score.__file__),
        placement_registration=bind(PLACE_REG), cases=cases,ranker=bind(score.ranker.__file__),
        amendment='v1 safely rejected native FP64 maps because the reused canonical backend only admitted FP32 artifacts. v2 preserves native FP64 and requires explicit FP64 qualification before scoring. Failed costs and v1 code/registrations retained.',
        groups=read(PRIOR/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'],
        bootstrap_core=bind(sys.modules[family_summary.__module__].__file__),
        gates='All six pointwise paired identity-family95% lower bounds >= -0.002 versus native halving. Exploratory development comparison; no selection or multiplicity correction.',
        controls='Replay density-four-start global recall and ranks with the qualified CPU scorer before evaluating composition; six exhaustive scalar witnesses for every scored map.',
        scope='Global retrieval and original-owner restricted retrieval. Full routed composition follows a rebuilt coordinate-dependent fine-cell index.'))
    enqueue(spec('fp64-box-rank-qualification-v1',MODULE+'.rank_f64',[],threads=2,memory=3,seconds=300,disk=.01,
        outputs=[score.ranker.QUAL]))
    for c in cases:
        enqueue(spec('composition-score-'+c['key']+'-v2', MODULE+'.composition_score', ['run', c['key']],
            threads=2, memory=8, seconds=1200, disk=.1,
            outputs=[ROOT/'scores/composition'/c['key']/'summary.json']),
            dependencies=[dict(path=c['placement_path'],status='complete'),{**bind(REG),'status':'registered'},
                          dict(path=str(score.ranker.QUAL),status='passed')])
    enqueue(spec('composition-score-report-v2', MODULE+'.composition_score', ['report'],
        threads=1,memory=2,seconds=300,disk=.01,outputs=[ROOT/'reports/density-halving-retrieval-v1.json']),
        dependencies=[dict(path=str(ROOT/'scores/composition'/c['key']/'summary.json'),status='complete') for c in cases])


def run(key):
    from experiments.benchmark_20261019.density_curve_score_v4 import _load_truth_panel
    from experiments.openalex_scale48_20261024.public_source import Source
    from experiments.openalex_scale48_20261024.global_structure_core import family_summary
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    start = time.monotonic(); reg = read(REG)
    assert reg['source'] == bind(__file__) and reg['scorer'] == bind(score.__file__)
    assert reg['ranker']==bind(score.ranker.__file__)
    c = next(v for v in reg['cases'] if v['key'] == key)
    place = read(c['placement_path']); fit = read(checked(c['fit'])); p = read(checked(fit['partition']))
    assert place['status'] == 'complete' and place['fit'] == c['fit']
    base = read(checked(c['density_four_start_score'])); native = read(checked(c['native_halving_score']))
    assert base['identity']['truth'] == native['identity']['truth']
    tp = base['identity']['truth']; checked(tp)
    metadata, arrays = _load_truth_panel(Path(tp['path']).parent); truth = {**metadata, **arrays}
    r = score.load(fit['coordinates']); q = score.load(place['coordinates'])
    ids = score.load(p['ids']); owner = score.load(p['owner']); n = c['references']
    ri, qi = ids[:n], ids[n:]
    geo = Rectangles(p)
    np.testing.assert_array_equal(geo.route(r)[0][:,1],owner[:n])
    np.testing.assert_array_equal(geo.route(q)[0][:,1],owner[n:])
    control = read(checked(c['controls']['density_four_start']))
    replay, _ = score.global_score(score.load(control['coordinates']), r, qi, ri, truth, base['identity'])
    replayed = ['recall','rank_strictly_closer','rank_tie_count','map_top15_reference_ids','actual_budget']
    for field in replayed:
        np.testing.assert_array_equal(replay[field], score.load(base['arrays'][field]))
    del replay
    identity = dict(base['identity'], placement='queryrace_halving8to4', placement_receipt=bind(c['placement_path']))
    value, proof = score.global_score(q, r, qi, ri, truth, identity)
    source = Source('openalex-denseon')
    rows, source_ids, _, _ = source.arrays(fit['reference_role'])
    np.testing.assert_array_equal(source_ids[:n],ri)
    np.testing.assert_array_equal(source.arrays('dev_queries')[1],qi)
    excess, read_receipt = score.metrics._top15_source_excess(source.store, rows[:n],
        source.vectors('dev_queries',np.arange(len(q))),value,arrays['cutoff'],metadata['metric'])
    source.close(); value['top15_source_distance_excess'] = excess
    folder = ROOT/'scores/composition'/key
    global_record = score.save(folder/'global', value)
    groups = score.load(reg['groups'])
    contrasts = {name:family_summary(value['recall']-score.load(previous['arrays']['recall']),groups)
        for name,previous in [('density_four_start',base),('native_halving',native)]}
    gate = all(v >= -.002 for v in contrasts['native_halving']['ci95'][0])
    restricted = score.view_score(q,r,qi,ri,truth,owner[:n],owner[n:,None])
    owner_record = score.save(folder/'owner',restricted)
    immutable(folder/'summary.json',dict(status='complete',registration=bind(REG),case=c,
        identity=identity,global_score=global_record,owner_score=owner_record,
        contrasts=contrasts,global_retrieval_gate_passed=gate,control_arrays_replayed=replayed,
        qualification=proof,source_distance_excess=score.metrics._distance_excess_summary(excess),
        source_read_receipt=read_receipt,zero_ownership_violations=True,
        inherited_reference_density_unchanged=fit['coordinates'],
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print(key,'B15',global_record['means'][0],'gate',gate,flush=True)


def report():
    reg=read(REG);cases=[]
    for c in reg['cases']:
        path=ROOT/'scores/composition'/c['key']/'summary.json'; d=read(path)
        assert d['status']=='complete'
        cases.append(dict(key=c['key'],score=bind(path),global_recall=d['global_score']['means'],
            owner_recall=d['owner_score']['means'],contrasts=d['contrasts'],
            global_retrieval_gate_passed=d['global_retrieval_gate_passed']))
    immutable(ROOT/'reports/density-halving-retrieval-v1.json',dict(status='complete',registration=bind(REG),
        cases=cases,all_global_gates_passed=all(c['global_retrieval_gate_passed'] for c in cases),
        limitation='Development retrieval only. Routing, reference-density owner uncertainty, fresh confirmation and end-to-end costs remain separate required evidence.',completed_utc=now()))


if __name__=='__main__': globals()[sys.argv[1]](*sys.argv[2:])
