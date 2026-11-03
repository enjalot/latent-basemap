"""Bounded source/artifact closure review; protected outcomes are never read."""
from .common import *

def declared_retirements():
    """Validate declared absence, including explicitly registered later retirements."""
    p=ROOT/'retentions/completed-state-v1/complete.json'
    if not p.exists():return {},None
    r=read(p);assert r['status']=='complete' and not r['lossless_archive']
    checked(r['registration']);checked(r['intent'])
    ledgers=[]
    for folder in ('completed-wide-density-v1','completed-predecessor2d-v2','completed-predecessor-openalex-v1','closed-charts-h14-v1','closed-charts-h18-v1','closed-support-charts-v1','closed-finer-support-v1','closed-affine-cache-v1','closed-student-state-v1','closed-resolution-cache-v1','closed-chart-controls-v1','closed-neighbor-state-v1','closed-scaled-state-v1'):
        path=ROOT/'retentions'/folder/'complete.json'
        if path.exists():
            cache=read(path);assert cache['status']=='complete' and not cache['lossless_archive']
            checked(cache['registration']);checked(cache['intent']);ledgers.append((path,cache))
    # Collect every declared original identity before resolving old evidence links.
    # A later retirement does not pretend that an earlier evidence file still exists.
    missing={}
    for item in r['retired_artifacts']:
        b=item['original'];assert not Path(b['path']).exists()
        missing[(b['path'],b['sha256'])]=dict(kind=item['kind'],regeneration=item['regeneration'])
    for item in r['unavailable_original_aliases']:
        b=item['original'];container=item['container'];assert (container['path'],container['sha256']) in missing
        checked(item['prior_archive']);assert not Path(b['path']).exists()
        missing[(b['path'],b['sha256'])]=dict(kind='retired_archive_member',container=container)
    for path,cache in ledgers:
        for item in cache['retired_artifacts']:
            b=item['original'];assert not Path(b['path']).exists()
            key=(b['path'],b['sha256']);assert key not in missing
            missing[key]=dict(kind=item.get('kind','completed_full_corpus_coordinate_cache'),regeneration=item['regeneration'],retirement=bind(path))
    chains=[]
    for path,record in [(p,r),*ledgers]:
        for b in record['verified_retained_evidence']:
            if Path(b['path']).exists():checked(b)
            else:
                key=(b['path'],b['sha256']);assert key in missing,f'Undeclared lost evidence: {b["path"]}'
                target=missing[key].get('retirement');assert target and target['path']!=str(path)
                # An evidence link can only be retired by a later completed ledger.
                later=read(checked(target));assert datetime.fromisoformat(later['completed_utc'])>datetime.fromisoformat(record['completed_utc'])
                chains.append(dict(earlier_ledger=bind(path),original=b,later_retirement=target,original_bytes_available=False))
    for item in r['retained_members']:checked(item['retained']);assert item['byte_identical']
    return missing,dict(receipt=bind(p),lossless_archive=False,immediate_exact_continuation_available=False,
        original_serialized_state_recreation_guaranteed=False,retired_artifacts=r['retired_artifacts'],
        retained_members=r['retained_members'],unavailable_original_aliases=r['unavailable_original_aliases'],later_retired_evidence_links=chains)

_DECLARED_MISSING=None

def explicitly_retired(binding):
    global _DECLARED_MISSING
    if _DECLARED_MISSING is None:_DECLARED_MISSING,_=declared_retirements()
    return (binding['path'],binding['sha256']) in _DECLARED_MISSING

def check_preserved(binding):
    """Resolve completed resume inputs through their explicit lossless ledger."""
    if Path(binding['path']).exists():return checked(binding)
    if explicitly_retired(binding):return None
    assert Path(binding['path']).is_relative_to(ROOT/'resume-inputs')
    record=read(ROOT/'archives/resume-inputs-solid-v1.json')
    assert record['status']=='complete' and record['lossless_verified']
    checked({k:record['archive'][k] for k in ('path','sha256')})
    assert any({k:v['original'][k] for k in ('path','sha256')}==binding for v in record['files'])

def run():
    global _DECLARED_MISSING
    _DECLARED_MISSING,completed_state_retirement=declared_retirements()
    retired_paths={p for p,h in _DECLARED_MISSING}
    failures=[];specs=0;bindings=0;changes=[];fits=0;archives=0
    for p in (ROOT/'jobs').glob('*/receipt.json'):
        r=read(p);s=read(p.parent/'spec.json');specs+=1
        for b in [s['registration'],*s['source_bindings']]:
            try:checked(b);bindings+=1
            except (AssertionError,OSError) as e:failures.append(dict(job=s['id'],binding=b,error=str(e)))
        bound_paths={b['path'] for b in s['source_bindings']}
        changed=r.get('source_files_changed_during_job',[])
        if changed:
            intersect=[x for x in changed if str(REPO/x) in bound_paths]
            changes.append(dict(job=s['id'],changed_files=changed,changed_declared_numerical_sources=intersect,interpretation='Independent report/runtime preparation can add unrelated modules during a fit. Declared numerical dependencies must remain exact; any intersection needs scientific review.'))
            if intersect:failures.append(dict(job=s['id'],changed_numerical_sources=intersect))
        if r['status']=='complete':
            for name in s['expected_outputs']:
                if not Path(name).exists() and name not in retired_paths:failures.append(dict(job=s['id'],missing_output=name))
    for p in (SECONDARY/'fits').glob('*/fit.json'):
        r=read(p)
        if r.get('status')!='complete':continue
        fits+=1
        for b in r['inference_models'].values():
            try:checked({k:b[k] for k in ['path','sha256']});bindings+=1
            except (AssertionError,OSError) as e:failures.append(dict(fit=str(p),error=str(e)))
        try:checked(r['exposure_counts']);bindings+=1
        except (AssertionError,OSError) as e:failures.append(dict(fit=str(p),error=str(e)))
    continuation_inputs=0
    for p in (ROOT/'registrations').glob('*-safe-resume-v*.json'):
        r=read(p)
        for b in [r['scientific_registration'],r['original_job'],r['original_spec'],r['identity'],
                  {k:r['checkpoint'][k] for k in ['path','sha256']},*r['preexisting_scientific_exports']]:
            try:check_preserved(b);bindings+=1
            except (AssertionError,OSError) as e:failures.append(dict(continuation=str(p),binding=b,error=str(e)))
        continuation_inputs+=1
    attempt=ROOT/'registrations/operations-openalex-coverage-attempt-allowance-v1.json'
    if attempt.exists():
        r=read(attempt)
        for b in [r['scientific_registration'],r['failed_job'],r['failed_stdout'],r['identity'],r['checkpoint'],*r['preexisting_scientific_exports']]:
            try:check_preserved(b);bindings+=1
            except (AssertionError,OSError) as e:failures.append(dict(continuation=str(attempt),binding=b,error=str(e)))
        continuation_inputs+=1
    retired_rolling_states=0
    restart=ROOT/'registrations/operations-accounting-restart-recovery-v1.json'
    if restart.exists():
        r=read(restart);f=r['fit_recovery']
        for b in [f['identity'],f['scientific_registration'],f['checkpoint'],f['resume_qualification'],r['journal'],r['corrected_accounting']]:
            try:check_preserved(b);bindings+=1
            except (AssertionError,OSError) as e:failures.append(dict(continuation=str(restart),binding=b,error=str(e)))
        for item in r['interrupted']:
            try:
                for key in ('state','spec','samples','stdout'):checked(item[key]);bindings+=1
                receipt=read(ROOT/'jobs'/item['id']/'receipt.json')
                assert receipt['recovered_receipt'] and receipt['recovery_registration']==bind(restart)
                assert receipt['charged_cpu_seconds']==item['cpu_upper_seconds'] and receipt['gpu_stage_seconds']==item['gpu_upper_seconds']
            except (AssertionError,OSError) as e:failures.append(dict(interrupted_job=item['id'],error=str(e)))
        continuation_inputs+=1
    for p in (ROOT/'retentions').glob('*rolling-state-retirement-v1.json'):
        r=read(p)
        try:
            checked(r['continuation']);checked(r['source']);bindings+=2
            check_preserved({k:r['retained_checkpoint'][k] for k in ['path','sha256']});bindings+=1
            for b in r['preserved_exports']:checked(b);bindings+=1
            for b in r['retired_full_states']:
                assert not Path(b['path']).exists()
                retired_rolling_states+=1
        except (AssertionError,OSError) as e:failures.append(dict(retention=str(p),error=str(e)))
    archived_members={}
    for p in (ROOT/'archives').glob('*.json'):
        r=read(p)
        if r.get('status')=='complete':
            try:
                assert r['lossless_verified']
                archive_binding={k:r['archive'][k] for k in ['path','sha256']}
                if explicitly_retired(archive_binding):
                    # The historical archive succeeded, then was deliberately
                    # retired. It is not counted as a currently verified archive.
                    continue
                archives+=1
                if Path(archive_binding['path']).exists():checked(archive_binding)
                else:
                    successor=read(p.with_name(p.stem+'-transport-v2.json'))
                    assert successor['status']=='complete' and successor['lossless_verified']
                    assert successor['prior_archive']==bind(p)
                    assert successor['superseded_transport']==r['archive'] and successor['original']==r['original']
                    checked({k:successor['archive'][k] for k in ['path','sha256']})
                bindings+=1
                for item in r.get('files',[]):
                    original=item['original']
                    archived_members[(original['path'],original['sha256'])]=dict(receipt=str(p),member=item.get('member'))
            except (AssertionError,OSError) as e:failures.append(dict(archive=str(p),error=str(e)))
    graph_bindings=0
    for p in (SECONDARY/'graphs').glob('*/fuzzy.json'):
        r=read(p);g=read(checked(r['graph']))
        for b in [r['graph'],r['manifest'],r['edges'],g['graph_ids'],g['graph_distances'],g['audit_rows']]:
            try:
                if Path(b['path']).exists():checked(b)
                else:assert (b['path'],b['sha256']) in archived_members or explicitly_retired(b)
                bindings+=1;graph_bindings+=1
            except (AssertionError,OSError) as e:failures.append(dict(graph=str(p),binding=b,error=str(e)))
    qualification=ROOT/'reports/training-observation-d3-v1.json'
    if qualification.exists():
        for name,record in read(qualification)['records'].items():
            b=record['checkpoint']
            try:
                if Path(b['path']).exists():checked(b)
                else:assert (b['path'],b['sha256']) in archived_members or explicitly_retired(b)
                bindings+=1
            except (AssertionError,OSError) as e:failures.append(dict(qualification=name,binding=b,error=str(e)))
    # Atlas artifacts are new frozen scientific state, including source truth,
    # local coordinates and serving projections outside the neural-fit folder.
    attempt_qualification=ROOT/'reports/attempt-allowance-qualification-v1.json'
    if attempt_qualification.exists():
        for name,record in read(attempt_qualification)['records'].items():
            b=record['checkpoint']
            try:
                if Path(b['path']).exists():checked(b)
                else:assert (b['path'],b['sha256']) in archived_members or explicitly_retired(b)
                bindings+=1
            except (AssertionError,OSError) as e:failures.append(dict(qualification=str(attempt_qualification),record=name,error=str(e)))
    atlas_files=0;seen=set()
    def inspect_bindings(value,origin):
        nonlocal bindings
        if isinstance(value,dict):
            if set(value)=={'path','sha256'}:
                key=(value['path'],value['sha256'])
                if key not in seen:
                    seen.add(key)
                    try:
                        if not explicitly_retired(value):checked(value)
                        bindings+=1
                    except (AssertionError,OSError) as e:failures.append(dict(atlas=str(origin),binding=value,error=str(e)))
            else:
                for v in value.values():inspect_bindings(v,origin)
        elif isinstance(value,list):
            for v in value:inspect_bindings(v,origin)
    for p in (ROOT/'hierarchy').rglob('*.json'):
        atlas_files+=1;value=read(p);inspect_bindings(value,p)
        if p.name=='truth.json':
            for filename,digest in value.get('files_sha256',{}).items():
                inspect_bindings(dict(path=str(p.parent/filename),sha256=digest),p)
    capacity_manifests=[]
    for pattern in ('capacity-factorial-*.json','capacity-density-factorial-*.json','capacity-geometry-*.json'):
        capacity_manifests.extend((ROOT/'reports').glob(pattern))
    capacity_manifests.extend((SECONDARY/'capacity-density').glob('*/complete.json'))
    capacity_manifests.extend((ROOT/'capacity-full-corpus').rglob('*.json'))
    capacity_manifests.extend((SECONDARY/'density').glob('*-w2048-d3-s42/complete.json'))
    capacity_manifests.extend((ROOT/'density-scores').glob('*-A4000000-w2048-d3-s42-*.json'))
    for p in capacity_manifests:inspect_bindings(read(p),p)
    reproducible_caches=[]
    retirement=ROOT/'retentions/monet-native3d-density-cache-v1.json'
    if retirement.exists():
        r=read(retirement)
        try:
            assert r['status']=='retired_reproducible_cache' and not r['lossless_archive']
            checked(r['registration']);checked(r['projection']);bindings+=2
            for group in r['proof'].values():
                for b in group:checked(b);bindings+=1
            original={k:r['original'][k] for k in ('path','sha256')}
            if Path(original['path']).exists():checked(original);bindings+=1
            reproducible_caches.append(dict(retirement=bind(retirement),original=original,available=Path(original['path']).exists(),regeneration=r['regeneration']))
        except (AssertionError,OSError) as e:failures.append(dict(retirement=str(retirement),error=str(e)))
    for wide_retirement in (ROOT/'retentions/completed-wide-density-v1/complete.json',ROOT/'retentions/completed-predecessor2d-v2/complete.json',ROOT/'retentions/completed-predecessor-openalex-v1/complete.json',ROOT/'retentions/closed-charts-h14-v1/complete.json',ROOT/'retentions/closed-charts-h18-v1/complete.json',ROOT/'retentions/closed-support-charts-v1/complete.json',ROOT/'retentions/closed-finer-support-v1/complete.json',ROOT/'retentions/closed-affine-cache-v1/complete.json',ROOT/'retentions/closed-student-state-v1/complete.json',ROOT/'retentions/closed-resolution-cache-v1/complete.json',ROOT/'retentions/closed-chart-controls-v1/complete.json',ROOT/'retentions/closed-neighbor-state-v1/complete.json',ROOT/'retentions/closed-scaled-state-v1/complete.json'):
        if wide_retirement.exists():
            try:
                cache=read(wide_retirement);assert cache['status']=='complete' and not cache['lossless_archive']
                checked(cache['registration']);checked(cache['intent']);bindings+=2
                for b in cache['verified_retained_evidence']:check_preserved(b);bindings+=1
                for item in cache['retired_artifacts']:
                    original=item['original'];assert explicitly_retired(original) and not Path(original['path']).exists()
                    reproducible_caches.append(dict(retirement=bind(wide_retirement),original=original,available=False,regeneration=item['regeneration']))
            except (AssertionError,OSError) as e:failures.append(dict(retirement=str(wide_retirement),error=str(e)))
    value=dict(status='passed' if not failures else 'requires_review',completed_utc=now(),job_specs=specs,bindings_checked=bindings,
        binding_check_scope='Available files are hashed. Explicitly retired state/cache artifacts are checked against the registered retirement/evidence ledger; their unavailable original bytes are NOT verified.',
        declared_unavailable_bindings=len(_DECLARED_MISSING),completed_state_retirement=completed_state_retirement,
        completed_fits=fits,verified_checkpoint_archives=archives,continuation_records_reviewed=continuation_inputs,continuation_state_availability='Declared retirement ledger distinguishes unavailable historical checkpoints from currently preserved inputs.',reviewed_superseded_state_retirements=retired_rolling_states,losslessly_archived_members=len(archived_members),losslessly_archived_fixture_members=sum("/training-qualification-d3-v1/" in k[0] for k in archived_members),verified_graph_bindings=graph_bindings,atlas_manifests_checked=atlas_files,capacity_manifests_checked=len(capacity_manifests),source_changes_review=changes,reproducible_retired_caches=reproducible_caches,failures=failures,protected_outcomes_read=False)
    immutable(ROOT/'reports/final-artifact-audit-v1.json',value)
    return value

if __name__=='__main__':run()
