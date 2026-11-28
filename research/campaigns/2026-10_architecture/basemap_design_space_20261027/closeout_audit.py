"""Close scientific evidence without reopening inherited confirmation or reserves."""
from .common import *
from .jobs import enqueue, spec
from collections import Counter, defaultdict
import sys
import time

REG=ROOT/'registrations/closeout-evidence-audit-v1.json'
OUT=ROOT/'reports/closeout-evidence-audit-v1.json'
REQUIRED=['p1-useful-detail-v1','residual-translation-diagnostic-v1','local-teacher-quality-v1',
 'context-disagreement-v1','propagation-targets-v1','chart-screen-v1',
 'scale-sharing-screen-v2','teacher-student-screen-v1','propagation-student-screen-v1',
 'context-student-screen-v1','code-learning-screen-v1','growth-coordinate-screen-v1',
 'code-reference-scale-v1','code-reference-profile-v1','growth-scale-comparison-v1',
 'growth-additional-development-v1','frozen-code-readout-screen-v1',
 'archival-possibilities-v1','numap-cpu-repair-probe-v2',
 'propagation-fit-diagnostic-v1','trained-query-diagnostic-v1']
RECOVERIES={
 'chart-qualification-v1':['chart-qualification-v2'],
 'code-learning-qualification-v1':['code-learning-qualification-v2'],
 'followup-audit-growth-v1':['followup-audit-growth-v2'],
 'followup-audit-precision-v1':['followup-audit-precision-v2'],
 'frozen-readout-fit-source512-v1':['frozen-readout-source-projection-v2'],
 'growth-scale-qualify-v1':['growth-scale-qualify-v2'],
 'local-teacher-quality-v1':['local-teacher-quality-resume-v1'],
 'numap-cpu-repair-probe-v1':['numap-cpu-repair-probe-v2'],
 'p1-fit-residual-v1':['p1-fit-residual-resume-v1'],
 'p1b-report-v1':['p1b-report-v2'],
 'scale-student-data-v1':['scale-student-data-v2']}


def register():
    # Assert names while still drafting, before freezing this registration.
    for n in REQUIRED: assert read(ROOT/'reports'/f'{n}.json')['status']=='complete', n
    for names in RECOVERIES.values():
        for n in names: assert read(ROOT/'jobs'/n/'receipt.json')['status']=='complete', n
    immutable(REG,dict(status='registered',experiment_id='BDS-CLOSEOUT-evidence-audit-v1',created_utc=now(),source=bind(__file__),
        required_reports={n:bind(ROOT/'reports'/f'{n}.json') for n in REQUIRED},recoveries=RECOVERIES,
        scope='Verify declared sources/registrations and required outputs, all reachable campaign-local content bindings, source snapshot objects and changed-file scope. Inventory inherited dependencies without reopening their numerical results. Preserve failed/interrupted receipts and conservative spending. No new scientific selection.',
        inherited_policy='Only explicitly named old construction receipts are read for cost. No predecessor fresh numerical arrays or sealed reserve opened. Old whole-campaign cost and earlier construction components are separate, not an additive lifetime total.',
        forecast=dict(cpu_wall_seconds=600,threads=2,memory_gib=4,storage_gib=.03)))
    enqueue(spec('closeout-evidence-audit-v1',MODULE+'.closeout_audit',['run'],threads=2,memory=4,seconds=600,disk=.03,
        outputs=[OUT],card='shared',experiment='BDS-CLOSEOUT-evidence-audit-v1',registration=REG,
        sources=[__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('scheduler.py')],category='closeout'))


def run():
    from .scheduler import alive
    started=time.monotonic();r=read(REG);checked(r['source']);issues=[];cache={}
    def digest(p):
        p=str(p)
        if p not in cache:cache[p]=sha(p)
        return cache[p]
    required={k:dict(binding=v,status=read(checked(v))['status']) for k,v in r['required_reports'].items()}
    jobs=[];sources={};changes=[];failures=[]
    for p in sorted((ROOT/'jobs').glob('*/spec.json')):
        s=read(p);folder=p.parent;receipt=folder/'receipt.json';state=folder/'state.json'
        d=read(receipt) if receipt.exists() else read(state) if state.exists() else {}
        status=d.get('status','unknown')
        if not receipt.exists() and status=='running' and not any(alive(d.get(k,{})) for k in ['controller','child']):status='interrupted_requires_review'
        for b in s.get('source_bindings',[]):
            ok=Path(b['path']).exists() and digest(b['path'])==b['sha256'];sources[b['path']]=dict(binding=b,matches=ok)
            if not ok:issues.append(dict(job=s['id'],kind='source_binding_changed',binding=b))
        b=s['registration'];ok=digest(b['path'])==b['sha256']
        if not ok:issues.append(dict(job=s['id'],kind='registration_changed',binding=b))
        outputs=[dict(path=f,exists=Path(f).is_file()) for f in s['expected_outputs']]
        if status=='complete' and not all(x['exists'] for x in outputs):issues.append(dict(job=s['id'],kind='missing_completed_output',outputs=outputs))
        jobs.append(dict(id=s['id'],status=status,spec=bind(p),receipt=bind(receipt) if receipt.exists() else None,
                         state=bind(state) if state.exists() else None,outputs=outputs,category=s['budget_category']))
        if status in ['failed','interrupted_requires_review']:
            recovery=r['recoveries'].get(s['id'],[])
            alive_checks={k:alive(d.get(k,{})) for k in ['controller','child']}
            if not recovery or any(alive_checks.values()):issues.append(dict(job=s['id'],kind='unresolved_failure_or_live_interruption',recovery=recovery,alive=alive_checks))
            failures.append(dict(job=s['id'],status=status,recovered_by=recovery,process_identity_live=alive_checks,
                accounting='Original failed charge retained.' if receipt.exists() else 'Full original wall reservation plus30seconds, multiplied by threads+1 for CPU; GPU full reservation if applicable. Never refunded or overwritten.'))
        changed=d.get('source_files_changed_during_job',[])
        if changed:
            before=read(d['source_snapshot_before']['path']);after=read(d['source_snapshot_after']['path'])
            declared={str(Path(v['path']).relative_to(REPO)) for v in s['source_bindings'] if Path(v['path']).is_relative_to(REPO)}
            detail=[]
            for name in changed:
                detail.append(dict(file=name,before=before['files'].get(name),after=after['files'].get(name),declared_dependency=name in declared,
                    scope='Scheduler/enqueue infrastructure; no live numerical-body edit.' if name.endswith(('/jobs.py','/queue.py')) else 'File outside this job\'s declared numerical source closure; separate new/revised experiment.'))
                if name in declared:issues.append(dict(job=s['id'],kind='declared_source_changed_during_job',file=name))
            changes.append(dict(job=s['id'],files=detail))
    objects=list((ROOT/'code/objects').iterdir());object_bad=[]
    for p in objects:
        if p.is_file() and digest(p)!=p.name:object_bad.append(str(p))
    if object_bad:issues.append(dict(kind='bad_source_objects',files=object_bad))
    refs=defaultdict(set);origins=defaultdict(set)
    def walk(x,origin):
        if isinstance(x,dict):
            if isinstance(x.get('path'),str) and isinstance(x.get('sha256'),str):
                refs[x['path']].add(x['sha256']);origins[x['path']].add(origin)
            for v in x.values():walk(v,origin)
        elif isinstance(x,list):
            for v in x:walk(v,origin)
    # Campaign artifacts only: inherited JSON is not recursively traversed.
    for folder in ['registrations','reports','fits','scores','targets','projections','data','specs']:
        for p in sorted((ROOT/folder).rglob('*.json')):
            walk(read(p),str(p))
    retired={f['path'] for f in read(ROOT/'audits/storage-cleanup/retirement-registry-v1.json')['files']}
    inventory=[];new_bytes_hashed=0
    for name,expected in sorted(refs.items()):
        p=Path(name);own=p.is_relative_to(ROOT);state='inherited_identity_recorded_not_reopened'
        exists=p.is_file();actual=None
        if own:
            state='verified' if exists and (actual:=digest(p)) in expected and len(expected)==1 else 'missing_or_conflicting_binding'
            if exists:new_bytes_hashed+=p.stat().st_size
            if state!='verified':issues.append(dict(kind='campaign_binding_issue',path=name,expected=sorted(expected),actual=actual))
        elif not exists:state='authorized_reconstructible_retirement' if name in retired else 'inherited_missing'
        inventory.append(dict(path=name,sha256_identities=sorted(expected),status=state,exists=exists,bytes=p.stat().st_size if exists else None,origins=sorted(origins[name])))
    old_costs={}
    receipts={
      'openalex2m_parent_fit':RANK/'correction/oa-2000000-N2-common-v3/fit_receipt.json',
      'monet2m_native_fit':BENCH/'matrix-templates-v5/monet-dino-full-matrix-11dfa12c08d4/2m/N2-ready-retry44g/fit_receipt.json',
      'openalex4m_graph':BENCH/'matrix-templates-v9/openalex-denseon-rowwise-v2/4m/graph/graph_receipt.json',
      'openalex4m_fuzzy':RANK/'correction/oa-4000000-fuzzy-v1/fuzzy_receipt.json',
      'monet2m_graph':BENCH/'matrix-templates-v5/monet-dino-full-matrix-11dfa12c08d4/2m/graph-retry44g/graph_receipt.json'}
    for key,p in receipts.items():
        x=read(p);old_costs[key]=dict(receipt=bind(p),elapsed_seconds=x.get('elapsed_seconds'),fit_seconds=x.get('fit_seconds'),
            timing_seconds=x.get('timing_seconds'),cpu_core_seconds='not_available_in_this_receipt',
            interpretation='Inherited component cost, not new campaign spending or a complete lifetime total. Overlapping earlier ledgers must not be summed twice.')
    inherited=dict(predecessor=read(ROOT/'audits/predecessor-closure-v1.json')['predecessor_spending'],earlier_components=old_costs,
        unavailable='Earlier source embedding production, all archived alternative construction, full historical CPU and model training failures are not reconstructed as zero. Identity inventory retained; cost unknown where receipts do not provide it.')
    folder=ROOT/'audits/closeout';folder.mkdir(exist_ok=True)
    immutable(folder/'artifact-inventory-v1.json',dict(artifacts=inventory,campaign_bytes_hashed=new_bytes_hashed,inherited_numerical_arrays_reopened=False,created_utc=now()))
    immutable(folder/'inherited-dependencies-v1.json',inherited)
    immutable(OUT,dict(status='complete',experiment_id=r['experiment_id'],registration=bind(REG),required_reports=required,jobs=jobs,
        job_counts=dict(Counter(x['status'] for x in jobs)),declared_sources=list(sources.values()),changed_files_review=changes,
        source_objects_checked=len(objects),source_object_failures=object_bad,failures_and_interruptions=failures,
        artifact_inventory=bind(folder/'artifact-inventory-v1.json'),inherited_costs=bind(folder/'inherited-dependencies-v1.json'),
        issues=issues,all_checks_pass=not issues,scope_limits='Runtime source snapshots are complete for repository Python sources; declared source closures and current hashes agree if checks pass. Inventory hashes campaign-local reachable content. External numerical arrays are not reopened by this audit. Published predecessor confirmation remains historical only; reserve remains unopened.',
        elapsed_seconds=time.monotonic()-started,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
