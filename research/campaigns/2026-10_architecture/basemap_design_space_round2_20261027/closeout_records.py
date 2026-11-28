"""Administrative dispositions derived only from completed registered evidence."""
from .common import *
from .substrate import DATASETS


def main():
    required = [ROOT / 'reports' / f'synthesis-{q}-{ds}-v2.json'
                for q in ['teacher', 'propagation', 'growth', 'serving'] for ds in DATASETS]
    required += [ROOT / 'reports' / f'{q}-{ds}.json'
                 for q in ['teacher-truth-scope', 'teacher-coordinate-oracle',
                           'objective-audit', 'propagation-target-profile', 'propagation-id-atom',
                           'growth-balanced-cost'] for ds in DATASETS]
    required += [ROOT / 'reports/publication-v2.json',
                 ROOT / 'reports/diagnostic-publication-v1.json',
                 ROOT / 'reports/continuation-publication-v1.json',
                 ROOT / 'reports/figure-layout-v2.json']
    for p in required:
        assert p.exists() and read(p)['status'] == 'complete', p

    recovery = {}
    for ds in DATASETS:
        recovery['05-teachers-' + ds] = dict(
            recovered_by=['05-teachers-v2-' + ds],
            explanation='Original scorer rejected the reference identity contract. '
                        'No original result admitted; corrected v2 construction and full profiles complete.')
        recovery['12-growth-project-' + ds] = dict(
            recovered_by=['12-growth-cached-' + ds + '-v2'],
            explanation=('Original MONET source-view projection was interrupted after low-utilization '
                         'I/O; wall and conservative CPU charges remain.' if ds == 'monet-dino-full'
                         else 'Original projection superseded before execution, with zero numerical charge.')
                        + ' RAM-only cache recovery preserves decoded vectors, roles, arithmetic and truth witnesses.')
    recovery['11-growth-audit-openalex-denseon'] = dict(
        recovered_by=['11-growth-audit-recovery-openalex-v2'],
        explanation='Metadata path repair selects the verified phase1 v2 identity components. '
                    'Original failed audit retained; no scientific outcome used from it.')
    recovery['27-publication-v1'] = dict(
        recovered_by=['27-publication-v2'],
        explanation='Superseded before execution to incorporate the completed source-truth scope audit. '
                    'No numerical outcome or original decision gate changed.')
    dispositions = {}
    for q in sorted((ROOT / 'queue').glob('*.json')):
        s = read(checked(read(q)['spec']))
        receipt = ROOT / 'jobs' / s['id'] / 'receipt.json'
        assert receipt.exists(), s['id']
        r = read(receipt)
        if r['status'] == 'complete':
            continue
        assert s['id'] in recovery, ('Needs explicit operational review', s['id'], r['status'])
        entry = dict(status=r['status'], receipt=bind(receipt), **recovery[s['id']])
        for successor in entry['recovered_by']:
            assert read(ROOT / 'jobs' / successor / 'receipt.json')['status'] == 'complete'
        dispositions[s['id']] = entry
    immutable(ROOT / 'audits/operational-dispositions-v1.json', dict(
        status='complete', created_utc=now(), source=bind(__file__), jobs=dispositions,
        registration_only_incidents=[dict(
            identity='BDS-R2-synthesis-v1', numerical_jobs_admitted=0,
            explanation='Unsupported scheduler card label prevented admission. '
                        'v2 fixes administrative metadata; all original sources and contracts retained.')],
        interpretation_corrections=[dict(
            identity='synthesis-v2 teacher local-truth warning',
            explanation='The complete teacher-truth-scope audit proves source top15 and actual B15 '
                        'match in all 1,920 local/global contexts. Its fixed-geometry outsider contrast '
                        'supersedes the earlier unverified warning, without changing numerical results.')],
        accounting='Every failed execution remains charged; superseded-before-execution jobs have zero numerical charge.'))

    prior = PHASE1 / 'reports/final-dispositions-v1.json'
    entries = read(prior)['entries']
    revised = {
        'E01': ('Covered by experiment', 'propagation',
                'Round2 adds two genuinely learned target scales and an averaged-target control. '
                'The original independent-network and parameter controls remain phase1 evidence; '
                'this round does not establish a sharing advantage against independent networks.'),
        'E06': ('Covered by experiment', 'propagation',
                'Calibration, matched-time insertion, fixed-bias movement bounds, source ordering, '
                'direct target retrieval and conditional free-coordinate feasibility now separate '
                'target construction, geometric fit and source utility. Remaining recipes stay open.'),
        'E09': ('Stopped within its tested scope', 'teacher',
                'Historical alternating-regression recipes remain stopped. New context-frame/anchor '
                'factorial and exact coordinate-component oracles diagnose a different mechanism. '
                'All five new students lose tight source recovery against the frozen parent in the '
                'registered development panels; this does not reject local teachers as a family.'),
        'E11': ('Covered by experiment', 'serving',
                'Frozen codes now have actual trained quantization, index construction, full-million-reference '
                'quality, balanced query timing and complete serving-bundle bytes across three datasets. '
                'Native display remains exactly unchanged; previous grouping evidence retains its own population.'),
        'E12': ('Stopped within its tested scope', 'propagation',
                'The four historical affinity mixtures remain scoped negatives. New calibrated '
                'distinct-versus-average targets have separate identities and conditional diagnostics; '
                'their results are not a retrospective rescue or rejection of those mixtures.'),
        'P1': ('Covered by experiment', 'propagation',
               'Initial useful-detail/sharing controls remain complete. Round2 adds genuine learned '
               'levels under calibrated propagation targets, without repeating the original roster '
               'or treating two target labels as evidence that sharing itself is superior.'),
        'P2A': ('Covered by experiment', 'teacher',
                'Local teacher gains, full-reference outside competition, source-aware codebook '
                'transfer, five matched student arms and exact weighted-coordinate oracles are complete '
                'across three datasets. Better coordinate fidelity and useful retrieval remain distinct.'),
        'P2B': ('Covered by experiment', 'teacher',
                'Phase1 explicit context-target versus trivial-consistency controls are retained. '
                'Round2 quantifies overlap disagreement and the irreducible weighted-coordinate '
                'error; frame/anchor interventions do not establish useful global detail.'),
        'P3': ('Covered by experiment', 'propagation',
               'Both propagation times, calibration, kernel bias, target averaging, matched query '
               'extension, direct target profiles and admitted bounded/unbounded feasibility fits '
               'are complete. Target utility, pointwise fit and free fitted coordinates have separate scopes.'),
        'P5': ('Covered by experiment', 'serving',
               'PCA32/96 with exhaustive/IVF and FP32/trained-SQ8, a fixed 128-probe continuation '
               'and paired timing complete the retrieval/display cost comparison at one million references. '
               'No claim about UI interaction, network latency or end-to-end embedding cost is made.'),
        'P6': ('Covered by experiment', 'growth',
               'True old-only 2M parents plus 65,536 new families, three arrival rules and full '
               '2,065,536-reference profiles are complete across three datasets. Exact old immobility, '
               'source-recovery tradeoffs, cohort effects and warmed compact/dense/concat cost are separate results.')}
    diagnostic_kinds = {'teacher': ['teacher-truth-scope', 'teacher-coordinate-oracle'],
                        'propagation': ['objective-audit', 'propagation-target-profile', 'propagation-id-atom'],
                        'growth': ['growth-balanced-cost'], 'serving': []}
    final = []
    for old in entries:
        item = dict(old)
        item['phase1_disposition'] = old['disposition']
        item['phase1_outcome'] = old['outcome']
        item['phase1_evidence'] = old['evidence']
        if old['id'] in revised:
            disposition, question, outcome = revised[old['id']]
            evidence = [ROOT / 'reports' / f'synthesis-{question}-{ds}-v2.json' for ds in DATASETS]
            evidence += [ROOT / 'reports' / f'{kind}-{ds}.json'
                         for kind in diagnostic_kinds[question] for ds in DATASETS]
            item.update(disposition=disposition, outcome=outcome,
                        round2_question=question, round2_evidence=[bind(p) for p in evidence])
        else:
            item['round2_outcome'] = ('Phase1 disposition retained. The authorized four-direction '
                'follow-up does not supply new evidence that justifies reopening this separate recipe. '
                'Its explicit original rationale and unresolved scope remain in force.')
        final.append(item)
    out = ROOT / 'reports/final-dispositions-v1.json'
    immutable(out, dict(status='complete', experiment_id='BDS-R2-CLOSEOUT-dispositions-v1',
        created_utc=now(), source=bind(__file__), phase1_register=bind(prior),
        entries=final, round2_completed_reports=[bind(p) for p in required],
        interpretation='Dispositions record handling of every audit finding/card and the four '
                       'uncarded possibilities. Completed experiments do not imply family-wide '
                       'success or rejection; unresolved effects and alternative recipes remain open.',
        original_gates_unchanged=True, no_replication_phase=True,
        no_confirmation=True, predecessor_fresh_arrays_opened=False,
        predecessor_sealed_reserve_opened=False, no_extension=True))
    lines = ['# Follow-up dispositions after round 2', '', '**Machine:** GSV',
             f'**Assets:** `gsv:{ROOT}`', '',
             f'[Machine-readable register, evidence identities and phase1 history]({out})', '',
             'Every original finding/card remains accounted for. The four additional archival '
             'possibilities keep their explicit triage; they are separate from the four research '
             'directions authorized for this round. No outcome changes an original gate.', '',
             '| Finding / card | Disposition | Result and remaining scope |', '|---|---|---|']
    for item in final:
        text = item['outcome']
        if 'round2_question' not in item:
            text += ' Retained from phase1; no unchanged repeat in round2.'
        lines.append(f"|{item['id']}|{item['disposition']}|{text}|")
    (DOCS / 'round2/dispositions.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(entries=len(final), operational_incidents=len(dispositions), report=str(out))))


if __name__ == '__main__':
    main()
