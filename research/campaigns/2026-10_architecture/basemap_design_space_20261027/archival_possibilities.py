"""Three bounded archival assessments; never opens protected outcome arrays."""
from .common import *
from .jobs import enqueue,spec
import csv
import math
import sys
import time

REG=ROOT/'registrations/archival-possibilities-v1.json'
OUT=ROOT/'reports/archival-possibilities-v1.json'


def register():
    evidence=REPO/'docs/evidence/native3-reciprocity'
    immutable(REG,dict(status='registered',experiment_id='BDS-X3D-XRRF-XPREC-archive-v1',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        inputs=dict(rrf=bind(SCALE48/'reports/query-window-fusion-delivery-latest.json'),
            dimension=bind(PRIOR/'reports/dimensional-halving-comparison-v1.json'),
            reciprocity={name:bind(evidence/(name+'.json')) for name in ['root-acceptance','protocol','evaluation','training','audit']}),
        policy='Historical completed summaries only. Hash/read their development summary/table dependencies; do not load reciprocity per-query outcomes, roles, draws, weights or any sealed reserve. No new scoring, training or changed historical gates.',
        rrf='Preserve all four support/reference cells, six budgets, paired intervals, zero/tail/coverage/loading/request/ordering costs. Distinguish broad-budget ranking use from geometry and original B15 promotion failure.',
        dimension='Preserve full pipeline tradeoff, density and cost. Specify a 2D-overview/3D-detail endpoint contract and missing usability/identity checks; do not admit a larger fit.',
        precision='Use only the published512-cohort interval and execution timing. Show idealized square-root precision scenarios at halfwidth.0025 and80%-power effect.005; explicitly invalidate their use as admissions because within-cohort neighbor geometry and model-seed variance change.',
        stopping='One report; no tuning. Maximum600s wall,2threads,0.05GiB; aggregate forecast<0.1CPU-core hours and0GPU. Each of the three possibilities retains its initial1CPU-hour ceiling.'))
    enqueue(spec('archival-possibilities-v1',MODULE+'.archival_possibilities',['run'],threads=2,memory=2,
        seconds=600,disk=.05,outputs=[OUT],card='shared',experiment='BDS-X3D-XRRF-XPREC-archive-v1',
        registration=REG,sources=[__file__,Path(__file__).with_name('common.py')]))


def table(binding):
    return list(csv.DictReader(checked(binding).open()))


def run():
    started=time.monotonic();r=read(REG);checked(r['source']);inputs=r['inputs']
    delivery=read(checked(inputs['rrf']));assert delivery['status']=='complete'
    tables={name:table(b) for name,b in delivery['tables'].items()}
    score_summaries=[]
    for record in tables['metrics']:
        p=Path(record['score']);s=read(p);assert s['status']=='complete' and not s['protected_roles_opened']
        score_summaries.append(dict(summary=bind(p),support=int(record['support_rows']),references=int(record['reference_rows']),
            arm=record['arm'],identity=s['identity'],zero_fraction=s['zero_fraction'],query_quantiles=s['query_quantiles'],
            coverage=s['source_neighbor_coverage'],loaded_references=s['loaded_references'],
            arrays=s['arrays'],order_key_semantics=s['order_key_semantics'],euclidean_single_query_map_ranking=s['euclidean_single_query_map_ranking']))
    rrf=dict(delivery=inputs['rrf'],verified_tables=delivery['tables'],tables=tables,score_summaries=score_summaries,
        disposition='resolved_as_retained_development_tradeoff; no unchanged rerun',
        decisions=dict(validity='Completed qualified ranking profiles and paired development intervals retained; historical outcomes, not confirmation.',
            mechanism='Fusion changes ordering of the identical fine075 loaded union. It does not supply a single Euclidean map.',
            utility='Broad-budget recall may improve while tight recall worsens; coverage at union exhaustion cannot improve by reordering alone. Tail and ordering-work profiles remain explicit.',
            promotion='Original RRF B15 gate remains failed; no retrospective replacement gate.'),
        missing_or_not_applicable=dict(density='No new coordinate geometry; density and native movement are unchanged properties of the retained placements, not properties of RRF keys.',
            serving_cost='Ordering CPU excludes source embedding, placement, network, browser rendering and index construction.'),
        next='A new broad-budget use case must freeze an explicit tight-budget sacrifice, loading/request cap and latency contract before any independent comparison.')
    dim=read(checked(inputs['dimension']));assert dim['status']=='complete'
    density=[dict(arm=a['arm'],binding=a['report'],report=read(checked(a['report']))) for a in dim['reference_density']]
    score_records=[]
    for record in dim['records']:
        s=read(checked(record['score']))
        score_records.append(dict(arm=record['arm'],method=record['method'],binding=record['score'],
            profile=s))
    dimensional=dict(report=dim,density=density,scores=score_records,
        disposition='deferred_with_rationale: retained endpoints justify a use-case contract, not a larger fit',
        endpoint_contract=dict(overview='Retain exact accepted2D endpoint and coordinates; do not replace it with a PCA projection of3D.',
            detail='Explicit3D detail endpoint using existing reference/source IDs. Preserve global eligibility for geometry claims; any local window remains separately scored.',
            correspondence='Verify exact stable-ID order/set and whole-family roles in any export; selection/highlight carries across by ID, never nearest-screen position.',
            transition='A discrete endpoint switch with retained2D overview. No learned continuous interpolation or guarantee of intermediate geometry.',
            required_measurements=['3D occlusion and camera/selection behavior','browser frame time and payload','native3D density/collision profile','unchanged2D overview parity','cross-endpoint identity audit']),
        decisions=dict(validity='Historical development pipeline contrast, not isolated dimension intervention.',
            mechanism=dim['interpretation_scope'],utility='Tight detail gain and broad/density costs retained; interactive utility untested.',
            promotion='Original broad-budget gate fails; larger3D fit stays unadmitted.'),
        next='Use retained endpoint artifacts for a bounded interface/identity study if navigation becomes a priority; do not repeat an expensive fit to answer a display-contract question.')
    rec={key:read(checked(b)) for key,b in inputs['reciprocity'].items()}
    root=rec['root-acceptance'];assert root['all_writes_closed'] and root['all_observed_PIDs_absent']
    fam=root['family'];lo,hi=fam['interval'];half=(hi-lo)/2;se=half/1.959963984540054
    ideal=dict(original_n=512,halfwidth95=half,normal_approx_standard_error=se,
        n_for_halfwidth_0025=math.ceil(512*(half/.0025)**2),
        n_for_effect_005_at_80pct_power=math.ceil(512*((1.959963984540054+.8416212335729143)*se/.005)**2))
    precision=dict(source_summaries=inputs['reciprocity'],historical_family=fam,
        execution=root['execution'],retained_bytes=root['retained_unique_bytes'],idealized_scenarios=ideal,
        disposition='unresolved_effect; new fit/cohort deferred pending a fixed-geometry and seed design',
        decisions=dict(validity='Published primary interval and completed execution summaries only; fresh arrays remain unopened.',
            mechanism='Graph reciprocity confidence is an attraction-weight intervention, not a semantic label.',
            utility='Interval includes zero and useful positive effects; neither improvement nor equivalence established.',promotion='not_established'),
        limits=['Within-cohort reference neighborhoods change if512 is replaced by a larger cohort; square-root extrapolation is illustrative, not a valid admission forecast.',
            'Current interval omits model-seed variance. More query rows alone cannot estimate it.',
            'Training time is one45k-update continuation with qualification, not cost of independent baselines and seed pairs.',
            'Published CPU phase timings are wall seconds, not CPU-core hours. They are not relabeled as charged core-hours.'],
        next='Choose the scientific estimand first: independent replications of the fixed512-row design, or new queries against a frozen external reference geometry. Freeze seeds, independent roles, effect margin, selection cost and full paired baseline/treatment forecast before outcomes.')
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),
        rrf=rrf,dimensional=dimensional,reciprocity=precision,
        learning='Completed evidence preserves a broad-budget RRF tradeoff and a tight3D/detail-versus-broad/density tradeoff; reciprocity remains under-resolved. None of these archival assessments admits an expensive repeat.',
        protected_outcome_arrays_opened=False,elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
