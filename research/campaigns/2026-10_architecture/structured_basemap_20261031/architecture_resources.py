"""UNADMITTED phase-B resource policy. Metadata only until reviewed/activated.

Outstanding complete-roster admissions remain committed even after a partial
queue write. Every occupied attempt has one card/bucket owner. Inherited costs
are attribution only and cannot create new budget or a second charge.
"""
from .durable_common import ROOT, GIB, bind, checked, read
from datetime import datetime, timezone
from pathlib import Path
import math

NON_TASK_RETAINED_GIB = 0.125  #128MiB inside the unchanged aggregate4GiB.



def lexical_exists(path):
    try:Path(path).lstat()
    except FileNotFoundError:return False
    return True


def prelaunch_disposition(entry):
    """Authenticate an exact reviewed withdrawal with no numerical attempt.

    This never deletes an admission, queue, charge or card clock and never
    manufactures a numerical receipt. Any later job/output appearance makes
    the withdrawal invalid and fails resource accounting closed.
    """
    path=checked(entry['record'])
    assert path==ROOT/'prelaunch-dispositions'/(entry['task_id']+'.json')
    value=read(path);review=read(checked(entry['review']))
    assert value['schema']=='architecture-prelaunch-supersession-v1'
    assert value['status']=='withdrawn_before_execution' and value['phase']=='B'
    assert value['task_id']==entry['task_id'] and value['successor_task_id']==entry['successor_task_id']
    assert value['task_id']!=value['successor_task_id']
    assert review['status']=='passed' and not review['unresolved_material_objections']
    assert review['disposition']==entry['record']
    assert review['resource_policy_source']==bind(__file__)
    assert review['permission']=='withdraw_unstarted_commitment_only'
    old=read(checked(value['spec']))
    assert old['phase']=='B' and old['id']==value['task_id'] and old['kind']=='qualification'
    assert old['card_registration']==value['card_registration']
    admission=read(checked(value['admission']));queue=read(checked(value['queue']))
    assert value['admission']['path']==str(ROOT/'admissions'/(old['admission_id']+'.json'))
    assert value['queue']['path']==str(ROOT/'queue'/('gpu' if old['gpu'] else 'cpu')/(old['id']+'.json'))
    assert admission['phase']=='B' and admission['status']=='admitted_complete_reviewed_roster'
    assert admission['execution_review']==old['execution_review'] and admission['registration']==old['registration']
    assert sum(binding==value['spec'] for binding in admission['specs'])==1
    assert queue==dict(admission=value['admission'],spec=value['spec'])
    clock=ROOT/'card-clocks'/(old['card_id']+'.json')
    assert value['card_clock']==admission['card_clock']==bind(clock)
    assert read(clock)['card_registration']==old['card_registration']
    assert not lexical_exists(ROOT/'jobs'/old['id']), 'An attempted or published job cannot be withdrawn'
    assert all(not lexical_exists(p) for p in [*old['disk_paths'],*old['outputs']]), 'Visible numerical ownership cannot be withdrawn'
    assert value['released_unused_commitment']==dict(cpu_seconds=old['cpu_seconds_bound'],
        gpu_stage_seconds=old['gpu_seconds_bound'],retained_gib=old['retained_gib_bound'])
    assert value['numerical_attempt_occurred'] is False and value['new_allowance_created'] is False
    assert value['preserved_charges']
    for charge in value['preserved_charges']:
        checked(charge)
    original=read(checked(old['stage_request']));successor=read(checked(value['successor_request']))
    assert successor['task_id']==value['successor_task_id'] and successor['card_registration']==old['card_registration']
    changed={'task_id','execution_admission_id','artifact_root','scratch_root','output'}
    assert {k:v for k,v in original.items() if k not in changed}=={k:v for k,v in successor.items() if k not in changed}
    assert successor['execution_admission_id']!=original['execution_admission_id']
    assert all(successor[k]!=original[k] for k in ('artifact_root','scratch_root','output'))
    for new in (successor['artifact_root'],successor['scratch_root']):
        assert not any(Path(new).is_relative_to(Path(previous)) or Path(previous).is_relative_to(Path(new))
                       for previous in old['disk_paths']), 'Successor overlaps withdrawn numerical ownership'
    assert old['cpu_seconds_bound']<=value['successor_cpu_seconds_bound']
    checked(value['cpu_budget_basis'])
    return value,old


def prelaunch_entries():
    entries=read(ROOT/'state.json').get('prelaunch_supersessions',[])
    assert len({e['task_id'] for e in entries})==len(entries)
    assert len({e['successor_task_id'] for e in entries})==len(entries)
    assert not {e['task_id'] for e in entries}&{e['successor_task_id'] for e in entries}, 'Chained withdrawal is not authorized'
    return entries


def prelaunch_withdrawn(spec):
    for entry in prelaunch_entries():
        if entry['task_id']==spec['id']:
            _,old=prelaunch_disposition(entry)
            assert old==spec, 'Withdrawn task identity differs'
            return True
    return False


def validate_prelaunch_successor(spec):
    for entry in prelaunch_entries():
        if entry['successor_task_id']!=spec['id']:continue
        disposition,old=prelaunch_disposition(entry)
        for key in ('phase','kind','card_id','card_registration','family_id','bucket_id','stage_id',
                    'tranche_id','seconds','workers','library_threads','gpu','memory_gib','device_gib',
                    'gpu_seconds_bound','retained_gib_bound','deadline_utc','sample_seconds'):
            assert spec[key]==old[key], 'Prelaunch successor changed the fixed scientific/resource envelope: '+key
        assert spec['cpu_seconds_bound']==disposition['successor_cpu_seconds_bound']
        prior=read(checked(old['registration']))['qualification_tranche']
        current=read(checked(spec['registration']))['qualification_tranche']
        changed={'owned_scratch_directories','owned_retained_paths'}
        assert {k:v for k,v in prior.items() if k not in changed}=={k:v for k,v in current.items() if k not in changed}, 'Qualification tranche changed'
        assert spec['cpu_seconds_bound']<=prior['cpu_seconds_cap']
        assert spec['new_disk_gib']<=prior['scratch_gib_cap']+prior.get('retained_artifacts_gib_cap',prior['retained_receipts_mib_cap']/1024), 'Successor physical bound exceeds original tranche'
        assert spec['stage_request']==disposition['successor_request']
        request=read(checked(spec['stage_request']))
        assert spec['admission_id']==request['execution_admission_id']
        assert spec['argv'][:-1]==old['argv'][:-1] and spec['argv'][-1]==spec['stage_request']['path']
        assert spec['outputs']==[request['output']]
        assert spec['disk_paths']==[request['artifact_root'],request['scratch_root']]


def committed_specs(extra=()):
    result = {}
    def add(binding):
        spec = read(checked(binding))
        if spec['phase'] != 'B':
            return
        if prelaunch_withdrawn(spec):return
        if spec['id'] in result:
            assert result[spec['id']] == spec, 'One task identity has conflicting specs'
        result[spec['id']] = spec
    for path in (ROOT / 'queue').glob('*/B-*.json'):
        add(read(path)['spec'])
    for path in (ROOT / 'admissions').glob('B-*.json'):
        record = read(path)
        assert record['phase'] == 'B' and record['status'] == 'admitted_complete_reviewed_roster'
        for binding in record['specs']:
            add(binding)
    for spec in extra:
        assert spec['phase'] == 'B'
        assert not prelaunch_withdrawn(spec), 'A withdrawn task cannot be readmitted or retried'
        validate_prelaunch_successor(spec)
        if spec['id'] in result:
            assert result[spec['id']] == spec
        result[spec['id']] = spec
    return result


def obligations(extra=()):
    specs = committed_specs(extra)
    result, done = [], set()
    for path in (ROOT / 'jobs').glob('*/receipt.json'):
        receipt = read(path)
        if receipt['phase'] != 'B':
            continue
        spec = read(checked(receipt['spec']))
        assert spec['id'] == receipt['id'] and spec['phase'] == 'B'
        assert spec['id'] in specs and specs[spec['id']] == spec, 'Terminal receipt differs from complete durable commitment'
        assert receipt['id'] not in done
        done.add(receipt['id'])
        result.append(dict(id=receipt['id'], kind='terminal_attempt', spec=spec,
                           gpu_seconds=receipt['gpu_stage_seconds'], cpu_seconds=receipt['charged_cpu_seconds']))
    for spec in specs.values():
        if spec['id'] not in done:
            result.append(dict(id=spec['id'], kind='remaining_complete_roster_commitment', spec=spec,
                               gpu_seconds=spec['gpu_seconds_bound'], cpu_seconds=spec['cpu_seconds_bound']))
    for path in (ROOT / 'accounting').glob('*.json'):
        charge = read(path)
        if charge['phase'] == 'B':
            assert charge.get('gpu_stage_seconds', 0) == 0 or (charge.get('card_id') and charge.get('bucket_id', charge.get('bucket'))), 'GPU overhead needs one card/bucket owner'
            result.append(dict(id=str(path), kind='accounting', spec=charge,
                               accounting_binding=bind(path),
                               gpu_seconds=charge.get('gpu_stage_seconds', 0), cpu_seconds=charge['cpu_seconds']))
    for item in result:
        assert all(math.isfinite(item[k]) and item[k] >= 0 for k in ('cpu_seconds', 'gpu_seconds'))
    return result


def admitted_membership(spec, path):
    assert not prelaunch_withdrawn(spec), 'A withdrawn task cannot execute'
    validate_prelaunch_successor(spec)
    assert spec['id'].startswith('B-') and spec['admission_id'].startswith('B-')
    admission=read(ROOT/'admissions'/(spec['admission_id']+'.json'))
    assert admission['phase']=='B' and admission['status']=='admitted_complete_reviewed_roster'
    assert admission['execution_review']==spec['execution_review']
    assert admission['registration']==spec['registration']
    assert sum(b==bind(path) for b in admission['specs'])==1, 'Queued spec absent from complete durable admission'
    clock=ROOT/'card-clocks'/(spec['card_id']+'.json')
    assert admission['card_clock']==bind(clock),'Card clock differs from durable admission'


def producer_dependency(dependency, extra_specs=()):
    """A visible output alone cannot establish a successful producer."""
    specs=committed_specs(extra_specs)
    ident=dependency['producer_task_id']
    assert ident in specs,'Unknown dependency producer'
    spec=specs[ident]
    assert dependency['path'] in spec['outputs']
    receipt=read(ROOT/'jobs'/ident/'receipt.json')
    assert receipt['id']==ident and receipt['phase']=='B' and receipt['status']=='complete','Producer has no complete terminal receipt'
    assert read(checked(receipt['spec']))==spec,'Producer receipt/spec mismatch'
    matches=[b for b in receipt['outputs'] if b['path']==dependency['path']]
    assert len(matches)==1,'Dependency is not exactly one receipt-bound output'
    path=checked(matches[0])
    if 'status' in dependency:
        assert read(path)['status']==dependency['status']
    return matches[0]


def total(items):
    return dict(cpu_seconds=sum(v['cpu_seconds'] for v in items),
                gpu_stage_seconds=sum(v['gpu_seconds'] for v in items))


def spending(extra=()):
    return total(obligations(extra))


def retained_commitment(extra=()):
    return NON_TASK_RETAINED_GIB+sum(v['retained_gib_bound'] for v in committed_specs(extra).values())


def task_paths(extra=()):
    return [p for spec in committed_specs(extra).values()
            for p in [*spec['disk_paths'],str(ROOT/'jobs'/spec['id']),
                      *(str(ROOT/'code'/source['sha256']) for source in spec['sources'])]]


def card_paths(card_id, extra=()):
    return [p for spec in committed_specs(extra).values() if spec['card_id']==card_id
            for p in [*spec['disk_paths'], str(ROOT/'jobs'/spec['id']),
                      *(str(ROOT/'code'/source['sha256']) for source in spec['sources'])]]


def authority(spec):
    state = read(ROOT / 'state.json')
    current=state['architecture_authority']
    policy = read(checked(current))
    review = read(checked(state['architecture_authority_review']))
    assert review['status'] == 'passed' and not review['unresolved_material_objections']
    assert review['resource_authority'] == current
    assert policy['phase'] == 'B' and policy['status'] == 'registered'
    assert policy['non_task_retained_gib_cap']==NON_TASK_RETAINED_GIB
    if spec['resource_authority']!=current:
        # Reviewed successors can add cards or transfer allocation, preserving
        # immutable tasks, scientific identities and their original clocks.
        matches=[a for a in policy.get('compatible_ancestor_authorities',[]) if a['policy']==spec['resource_authority']]
        assert len(matches)==1,'Task policy is not an explicitly compatible reviewed ancestor'
        old=read(checked(matches[0]['policy']));old_review=read(checked(matches[0]['review']))
        assert old_review['status']=='passed' and not old_review['unresolved_material_objections']
        assert old_review['resource_authority']==spec['resource_authority']
        before,after=old['cards'][spec['card_id']],policy['cards'][spec['card_id']]
        for field in ('registration','family_id','bucket_id','numerical_stop_utc','report_stop_utc','wall_seconds_cap'):
            assert before[field]==after[field], 'Successor changed admitted scientific identity or clock'
    return policy


def validate(spec, allow_unadmitted_clock=False, extra_specs=()):
    policy = authority(spec)
    assert spec['phase'] == 'B' and spec['card_id'] in policy['cards']
    assert spec['id'].startswith('B-')
    assert math.isfinite(spec['retained_gib_bound']) and spec['retained_gib_bound']>=0
    card = policy['cards'][spec['card_id']]
    assert spec['bucket_id'] == card['bucket_id'] and spec['family_id'] == card['family_id']
    assert spec['card_registration'] == card['registration']
    checked(spec['card_registration'])
    for bound, cap in [('memory_gib', 'host_gib_cap'), ('device_gib', 'full_device_gib_cap'),
                       ('retained_gib_bound', 'retained_gib_cap')]:
        assert spec[bound] <= card[cap], 'Task violates stricter card cap: ' + cap
    # This controller measures complete processes/device occupancy. Until a
    # separately reviewed incremental monitor exists, stricter incremental
    # constraints must also fit those complete measured peaks. A producer
    # assertion alone cannot subtract a conveniently chosen baseline.
    for bound, cap in [('memory_gib', 'new_host_gib_cap'), ('device_gib', 'incremental_device_gib_cap')]:
        if cap in card:
            assert spec[bound] <= card[cap], 'Conservative complete-peak enforcement of ' + cap
    assert spec['deadline_utc'] == card['numerical_stop_utc']
    assert datetime.fromisoformat(card['numerical_stop_utc']) < datetime.fromisoformat(card['report_stop_utc'])
    clock = ROOT / 'card-clocks' / (spec['card_id'] + '.json')
    if clock.exists():
        clock_record=read(clock)
        assert clock_record['card_id']==spec['card_id'] and clock_record['card_registration']==card['registration']
        first = datetime.fromisoformat(clock_record['first_admitted_numerical_utc'])
        assert (datetime.fromisoformat(card['report_stop_utc']) - first).total_seconds() <= min(96 * 3600, card['wall_seconds_cap'])
    else:
        assert allow_unadmitted_clock, 'First card clock must be persisted at complete-roster admission, before queue waiting'
        assert (datetime.fromisoformat(card['report_stop_utc']) - datetime.now(timezone.utc)).total_seconds() <= min(96 * 3600, card['wall_seconds_cap'])
    candidates=[*extra_specs,spec]
    items = obligations(candidates)
    assert all(v['spec'].get('card_id') in policy['cards'] for v in items if v['spec'].get('card_id')), 'Unknown charged card owner'
    for item in items:
        owner=item['spec'];ident=owner.get('card_id')
        if ident:
            limits=policy['cards'][ident]
            assert owner.get('bucket_id',owner.get('bucket'))==limits['bucket_id'], 'Charged bucket differs from card owner'
            assert owner.get('family_id',limits['family_id'])==limits['family_id'], 'Charged family differs from card owner'
            if item['gpu_seconds']>0:
                # Labels are authoritative classifications, not optional
                # bookkeeping. A missing/changed stage cannot escape a
                # stage cap or the one-continuation diagnostic limit.
                stages=limits['gpu_stage_classifications']
                assert owner.get('stage_id') in stages,'Unclassified GPU obligation'
                classification=stages[owner['stage_id']]
                for field in ('diagnostic_question_id','diagnostic_id'):
                    assert owner.get(field)==classification[field], 'GPU classification differs from frozen stage policy'
                question=classification['diagnostic_question_id']
                assert bool(question)==bool(classification['diagnostic_id'])
                if question:
                    assert question in policy['diagnostic_rules']
                    assert classification['diagnostic_id']==policy['diagnostic_rules'][question]['diagnostic_id']
                if item['kind']=='accounting':
                    # Numerical attempts normally settle in receipts. A
                    # separate GPU charge needs an exact prospective or
                    # reconciled independent authority entry explaining its
                    # non-overlapping cost scope; a naked label is insufficient.
                    assert item['accounting_binding'] in policy.get('gpu_accounting_charges',[]),'GPU accounting requires an exact reviewed authority binding'
        else:
            assert item['kind']=='accounting' and item['gpu_seconds']==0, 'Unassigned numerical owner'
    committed=committed_specs(candidates)
    for owned in committed.values():
        assert math.isfinite(owned['retained_gib_bound']) and owned['retained_gib_bound']>=0
    all_cost = total(items)
    assert all_cost['gpu_stage_seconds'] <= 48 * 3600 and all_cost['cpu_seconds'] <= 240 * 3600
    ledger = read(checked(policy['ledger']))
    bucket_caps = policy['gpu_buckets_seconds']
    assert sum(bucket_caps.values()) == 48 * 3600
    assert ledger['budgets']['B']['gpu_stage_hours']==48 and ledger['budgets']['B']['cpu_core_hours']==240
    assert Path(policy['ledger']['path']).is_relative_to(ROOT/'registrations'), 'Authority binds an immutable allocation snapshot, not the mutable live ledger'
    for bucket, cap in bucket_caps.items():
        assert cap == ledger['budgets']['B']['gpu_buckets'][bucket] * 3600
        owned = [v for v in items if v['spec'].get('bucket_id', v['spec'].get('bucket')) == bucket]
        assert total(owned)['gpu_stage_seconds'] <= cap, 'Bucket exhausted: ' + bucket
    for ident, limits in policy['cards'].items():
        if limits.get('stage_gpu_seconds_caps'):
            assert set(limits['stage_gpu_seconds_caps'])==set(limits['gpu_stage_classifications']),'Every registered stage needs its split allocation cap'
        owned = [v for v in items if v['spec'].get('card_id') == ident]
        cost = total(owned)
        assert cost['gpu_stage_seconds'] <= limits['gpu_seconds_cap'], 'Card GPU cap: ' + ident
        assert cost['cpu_seconds'] <= limits['cpu_seconds_cap'], 'Card CPU cap: ' + ident
        retention=sum(v['retained_gib_bound'] for v in committed.values() if v['card_id']==ident)
        assert retention<=limits['retained_gib_cap'], 'Card retained commitment cap: '+ident
        for stage,cap in limits.get('stage_gpu_seconds_caps',{}).items():
            stage_items=[v for v in owned if v['spec'].get('stage_id')==stage]
            assert total(stage_items)['gpu_stage_seconds']<=cap,'Card stage allocation cap: '+ident+'/'+stage
    for family, limits in policy.get('family_caps', {}).items():
        owned = [v for v in items if v['spec'].get('card_id') and policy['cards'][v['spec']['card_id']]['family_id'] == family]
        cost = total(owned)
        for key in ('gpu_stage_seconds', 'cpu_seconds'):
            if key in limits:
                assert cost[key] <= limits[key], 'Whole-family allocation cap: ' + family
        if 'retained_gib_cap' in limits:
            retained=sum(v['retained_gib_bound'] for v in committed.values() if policy['cards'][v['card_id']]['family_id']==family)
            assert retained<=limits['retained_gib_cap'], 'Whole-family retained commitment cap: '+family
    # A diagnostic has one question and one admitted continuation identity;
    # its tasks can be many, but unselected allocations do not enlarge A.
    for question, rule in policy.get('diagnostic_rules', {}).items():
        diagnostic = [v for v in items if v['spec'].get('diagnostic_question_id') == question]
        identities = {v['spec']['diagnostic_id'] for v in diagnostic}
        assert len(identities) <= 1 and identities <= {rule['diagnostic_id']}
        assert total(diagnostic)['gpu_stage_seconds'] <= .15 * rule['branch_gpu_allocation_seconds']
    if spec.get('diagnostic_question_id'):
        assert spec['diagnostic_question_id'] in policy['diagnostic_rules']
    return card


def review_allowlist(spec):
    review = read(checked(spec['execution_review']))
    assert review['status'] == 'passed' and not review['unresolved_material_objections']
    assert review['registration'] == spec['registration'] and review['card_registration'] == spec['card_registration']
    # The immutable spec cannot include the hash of a review containing that
    # same spec hash. The review pins the canonical scientific/operational
    # body with execution_review removed; the queue writer binds final bytes.
    body = {k: v for k, v in spec.items() if k != 'execution_review'}
    allowed = review['permitted_spec_bodies']
    assert sum(v['id'] == spec['id'] for v in allowed) == 1
    assert next(v for v in allowed if v['id'] == spec['id']) == body
    if spec['kind'] == 'production':
        assert review['complete_roster_measured_admission']
        assert review['measured_forecast'] == spec['measured_forecast']
    return review
