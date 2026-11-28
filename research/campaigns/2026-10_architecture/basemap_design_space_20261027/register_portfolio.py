"""Freeze hypotheses/dependencies; executable specs separately bind parameters."""
from .common import *


def main():
    cards = [
        ('P1', ['BDS-P1-A','BDS-P1-B'], 'representation',
         'Can a source residual reveal useful detail with a frozen overview; separately, can a shared decoder serve TWO learned detail scales efficiently?',
         ['A: parent, matched flat continuation, static residual and switched-equivalence proof',
          'B: static compromise, independent heads, shared scale decoder, width/parameter-matched control'],
         ['A: qualified native objective and role audit only',
          'B: two distinct valid teacher or propagation targets'],
         'One learned detail level or static/shared equivalence cannot identify sharing. No useful detail at both checkpoints with adequate precision stops the tested residual recipe.'),
        ('P2A', ['BDS-P2A'], 'learning',
         'Do useful training-only teacher relations transfer better than coordinates, separating fitted geometry, insertion, student approximation and generalization?',
         ['native objective','coordinate MSE','normalized-distance Huber','relative-distance/angle'],
         ['role-matched training-only teacher; teacher insertion tested separately'],
         'Poor teacher on matched populations limits target quality; improved relation error with worse retrieval is surrogate mismatch, not useful map learning.'),
        ('P2B', ['BDS-P2B'], 'target',
         'Do overlapping contexts change useful shared-ID teacher relations beyond an exact consensus target?',
         ['one context','two-context targets','single averaged target',
          'conditional structure term','conditional auxiliary32D collapse control'],
         ['teacher relation outputs; no requirement for a successful student'],
         'Identical targets provide no consistency signal. Two-KL/consensus equality is target aggregation, not a distinct mechanism. Self-consistency of identical pointwise outputs is zero.'),
        ('P3', ['BDS-P3'], 'target',
         'Do lazy graph transition signatures at different times provide reproducible coarse/fine relations beyond a flat average?',
         ['source kNN','t1 both scales','mean(t1,t4,t16) both scales','t16 medium/t1 fine',
          'second fixed landmark grouping and exact small-graph oracle'],
         ['existing allowed training graph only; independent of NUMAP and ranking'],
         'Stationary dominance or lost distinction before learning stops that operator/time; approximation sensitivity prevents a semantic claim.'),
        ('P4', ['BDS-P4'], 'representation',
         'Do jointly learned local charts and overlap improve detail/seams at fixed global eligibility and parameter budget?',
         ['one residual','width-matched residual','hard16 experts','soft top2 experts','soft plus shared-ID agreement'],
         ['training-derived prototypes, common direct objective; teacher success not required'],
         'A gain obtained only by removing competing references is not geometry evidence. Overlap collapse/collision and seam harms remain visible.'),
        ('P5', ['BDS-P5'], 'representation',
         'Do progressive16/32/96 codes improve retrieval or display quality per byte/work?',
         ['PCA prefixes','independent widths','shared nested widths','FP16/int8 nested codes','separate display decoders'],
         ['existing MONET roles and qualified embedding/code controls; independent of OpenAlex'],
         'Retrieval-only improvement does not validate display. Full decoder/model/index accounting can falsify coordinate-byte savings.'),
        ('P6', ['BDS-P6'], 'systems',
         'Can anchored selective updates improve simulated arrivals at a useful old-map drift/quality and cost tradeoff?',
         ['frozen insertion','matched-work global replay','local hard anchors','local fixed-soft anchors'],
         ['family-closed nested131072/262144 training roles; source edges and old anchors'],
         'Native-frame drift or old-quality loss outside the declared task allowance defeats that utility claim; aligned stability alone is insufficient.'),
    ]
    records=[]
    for card,ids,kind,question,controls,deps,falsifier in cards:
        records.append(dict(card=card,experiment_ids=ids,disposition='covered_by_experiment',
            execution_status='registered_not_yet_admitted',hypothesis_class=kind,
            question=question,matched_controls=controls,technical_dependencies=deps,
            falsifier=falsifier,initial_gpu_hours_cap=1.7,initial_cpu_core_hours_cap=10.2,
            diagnostic_gpu_hours_cap=.3,diagnostic_cpu_core_hours_cap=1.8,
            per_card_disk_gib_cap=5,checkpoints='Two exposure checkpoints for learning runs; diagnostic-only runs use their own predeclared readouts.',
            serving_contract='Original embedding and declared scale; search/index at inference is a separately costed variant.',
            promotion='not_assessed_on_pilot',
            useful_effects=dict(tight_recall_absolute=.005,mechanism_relative_error=.1,work_bytes_fraction=.2),
            uncertainty='Paired identity-family bootstrap conditional on fixed fits/support/references; actual count/contrast family/interval level frozen in executable study. Training-seed and upstream variation separate.',
            continuation='At most one bounded diagnostic per tested recipe, new ID/hypothesis before execution; no unchanged sweeps.'))
    audits=[
        ('E01','covered_by_experiment',['BDS-P1-A','BDS-P1-B'],'Ranking loss negative; shared scales previously untested.'),
        ('E02','covered_by_experiment',['BDS-XNUMAP-01'],'Engineering blockage; bounded inference feasibility audit only initially.'),
        ('E03','covered_by_experiment',['BDS-X3D-01'],'Useful detail/broad tradeoff; old promotion still fails.'),
        ('E04','covered_by_experiment',['BDS-P4'],'Eligibility and learned-chart sharing kept separate.'),
        ('E05','covered_by_experiment',['BDS-XRRF-01'],'Broad/tight ranking tradeoff; no geometry claim.'),
        ('E06','covered_by_experiment',['BDS-P3'],'New propagation targets differ from failed random window probes.'),
        ('E07','resolved',[],'Preserve mean threshold miss and corrected11/16zero-including intervals; reconcile at closeout.'),
        ('E08','resolved',[],'Adaptive source-only cross-fitting already tested; no unchanged fixed-price rerun.'),
        ('E09','stopped_within_tested_scope',['BDS-P2A'],'Do not repeat failed alternating/native-coordinate recipes; no universal capacity rejection.'),
        ('E10','covered_by_experiment',['BDS-XPREC-01'],'Unresolved fresh effect; analytic precision/cost only, no fresh-cohort tuning.'),
        ('E11','resolved',['BDS-P5'],'Retain grouping agreement/coverage/stability tradeoff without transferring its effect size.'),
        ('E12','stopped_within_tested_scope',['BDS-P3'],'Failed multiscale mixtures retained; new average-target control required.'),
    ]
    extras=[dict(id=i,disposition='covered_by_experiment',initial_action=a,
                 initial_cpu_core_hours_cap=1,initial_gpu_hours_cap=0,
                 charge='shared screening',larger_work='deferred_until_new_forecast_and_discriminating_hypothesis')
        for i,a in [
        ('BDS-XNUMAP-01','Audit inference/reload/batch dependence and feasibility of one localized repair. No automatic training.'),
        ('BDS-X3D-01','Audit completed development3D tradeoff and specify retained2D-overview transition task; no new large fit.'),
        ('BDS-XRRF-01','Audit completed four-cell broad-budget ranking profiles, tails and cost availability; no unchanged expensive rerun.'),
        ('BDS-XPREC-01','Estimate conditional interval precision and training/evaluation cost without reopening fresh512 outcomes; account for changed cohort geometry.')]]
    value=dict(schema='basemap-design-space-portfolio-v1',status='registered',created_utc=now(),
        campaign=bind(ROOT/'campaign.json'),cards=records,
        audit_findings=[dict(id=i,disposition=d,experiments=e,rationale=r) for i,d,e,r in audits],
        additional_possibilities=extras,
        shared_experiment_ids=['BDS-DATA-01','BDS-QUAL-01','BDS-REPORT-01'],
        initial_priorities=['BDS-P1-A','BDS-P2A','BDS-P2B','BDS-P3'],
        advancement='No larger family allocation until all seven cards have informative initial results or explicit evidence-based inability. Rank uncertainty/value/discrimination/cost; preserve independent investigations.',
        target_data=dict(primary='OpenAlex corrected2M training / exposed dev4096 / heldout1M',
            mechanism='proposed262144 student-fitting rows and16384 family-separated student-validation rows from allowed train only; counts/selection bound before values or scores',
            development='fixed1024 from exposed dev4096 for pilot; full4096 for common2M followup',
            transfer=['existing FineWeb','existing DINO PCA/MONET'],
            protected='No predecessor fresh outcome tuning or sealed reserve access. No confirmation admitted yet.'),
        metric_profile=['all six recall budgets','source/map fractional ties','family contributions',
            'coverage C, unconditional R,1-C,C-R','zero recovery','inverse-budget tails',
            'source-distance excess','density/cohort scope','native movement/turnover',
            'exact collisions/occupancy','stage costs including failures/ancestry'],
        decisions=['validity','mechanism','utility','promotion'],
        shared_accounting='Shared numerical dependencies and auxiliary work counted once globally and allocated equally across seven cards for per-card limits. Initial and diagnostic reserve remain distinct.',
        source=bind(__file__),human_register=bind(DOCS/'register.md'))
    immutable(ROOT/'registrations/portfolio-v1.json',value)
    print(json.dumps(dict(status='registered',cards=len(records),audits=len(audits),additional=len(extras))))


if __name__=='__main__':main()
