"""Closeout integrity audit, with transitive Python source scope and retained failures."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
from .scheduler import alive
from collections import Counter,defaultdict
import ast,sys,time
REG=ROOT/'registrations/evidence-audit-v1.json'
OUT=ROOT/'reports/evidence-audit-v1.json'
DISPOSITIONS=ROOT/'audits/operational-dispositions-v1.json'


def register():
    assert DISPOSITIONS.exists()
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-evidence-audit-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),operational_dispositions=bind(DISPOSITIONS),scope='Verify every queued job, immutable registration and declared source; review before/after changes against the transitive repository Python import closure. Verify content-addressed source objects and reachable round2 artifact hashes. Inherited numerical arrays and predecessor fresh/reserve are not reopened. Check all required analyses/publication and failures/supersessions.',forecast=dict(cpu_wall=600,threads=2,host_gib=4,new_disk_gib=.02),stopping='Any unresolved missing output, live dependency, source change or content mismatch blocks successful closeout. This audit cannot turn a failed experiment into a scientific rejection.'))
    enqueue(spec('28-evidence-audit-v1',MODULE+'.evidence_audit',['run'],threads=2,memory=4,seconds=600,disk=.02,outputs=[OUT],card='shared',experiment='BDS-R2-evidence-audit-v1',registration=REG,sources=[__file__,Path(__file__).with_name('common.py'),Path(__file__).with_name('scheduler.py')],category='closeout'),[dict(path=str(ROOT/'reports/publication-v2.json'),status='complete')])


def source_closure(module):
    done=set();pending=[module];files=set()
    while pending:
        mod=pending.pop()
        if mod in done:continue
        done.add(mod);path=REPO/Path(mod.replace('.','/')).with_suffix('.py');package=False
        if not path.exists():path=REPO/Path(mod.replace('.','/'))/'__init__.py';package=True
        if not path.exists():continue
        files.add(str(path.relative_to(REPO)))
        try:tree=ast.parse(path.read_text())
        except SyntaxError:continue
        context=mod.split('.') if package else mod.split('.')[:-1]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):pending.extend(a.name for a in node.names)
            elif isinstance(node,ast.ImportFrom):
                parent='.'.join(context[:len(context)-node.level+1]) if node.level else ''
                base='.'.join(x for x in [parent,node.module] if x)
                if base:pending.append(base)
                pending.extend(base+'.'+a.name for a in node.names if a.name!='*')
    return files


def run():
    started=time.monotonic();r=read(REG);dispositions=read(checked(r['operational_dispositions']));issues=[];cache={};jobs=[];changes=[];sources={};refs=defaultdict(set);origins=defaultdict(set)
    def digest(p):
        name=str(p)
        if name not in cache:cache[name]=sha(p)
        return cache[name]
    checked(read(ROOT/'campaign.json')['phase1_closure'])
    for path in sorted((ROOT/'queue').glob('*.json')):
        queue=read(path);s=read(checked(queue['spec']));folder=ROOT/'jobs'/s['id'];receipt=folder/'receipt.json';state=read(folder/'state.json') if (folder/'state.json').exists() else {};d=read(receipt) if receipt.exists() else state;status=d.get('status','unstarted');selfjob=s['id']=='28-evidence-audit-v1'
        if not selfjob and not receipt.exists():issues.append(dict(job=s['id'],issue='nonterminal queued job',status=status))
        for b in [s['registration'],*s['source_bindings']]:
            ok=Path(b['path']).exists() and digest(b['path'])==b['sha256'];sources[b['path']]=dict(binding=b,matches=ok)
            if not ok:issues.append(dict(job=s['id'],issue='changed registered source/contract',binding=b))
        outputs=[dict(path=p,exists=Path(p).is_file()) for p in s['expected_outputs']]
        if status=='complete' and not all(v['exists'] for v in outputs):issues.append(dict(job=s['id'],issue='missing completed output',outputs=outputs))
        resolved=None
        if not selfjob and status!='complete':
            resolved=dispositions['jobs'].get(s['id'])
            if not resolved:issues.append(dict(job=s['id'],issue='unreviewed noncompletion',status=status))
            else:
                for successor in resolved.get('recovered_by',[]):
                    recovery=ROOT/'jobs'/successor/'receipt.json'
                    if not recovery.exists() or read(recovery)['status']!='complete':issues.append(dict(job=s['id'],issue='incomplete recovery',successor=successor))
        if not selfjob and any(alive(state.get(k,{})) for k in ['child','controller']):issues.append(dict(job=s['id'],issue='job process still alive'))
        module=s['argv'][s['argv'].index('-m')+1] if '-m' in s['argv'] else None;closure=source_closure(module) if module else set();declared={str(Path(v['path']).relative_to(REPO)) for v in s['source_bindings'] if Path(v['path']).is_relative_to(REPO)}
        details=[]
        for name in d.get('source_files_changed_during_job',[]):
            before=read(d['source_snapshot_before']['path']);after=read(d['source_snapshot_after']['path']);used=name in closure|declared
            details.append(dict(file=name,before=before['files'].get(name),after=after['files'].get(name),in_repository_import_closure=used,disposition='blocks audit' if used else 'separate unused source added/revised; numerical source closure unchanged'))
            if used:issues.append(dict(job=s['id'],issue='used source changed in flight',file=name))
        if details:changes.append(dict(job=s['id'],changes=details))
        jobs.append(dict(id=s['id'],status=status,spec=queue['spec'],receipt=bind(receipt) if receipt.exists() else None,outputs=outputs,operational_disposition=resolved,repository_python_closure=sorted(closure)))
    def walk(value,origin):
        if isinstance(value,dict):
            if isinstance(value.get('path'),str) and isinstance(value.get('sha256'),str):refs[value['path']].add(value['sha256']);origins[value['path']].add(origin)
            for v in value.values():walk(v,origin)
        elif isinstance(value,list):
            for v in value:walk(v,origin)
    for name in ['registrations','reports','fits','scores','data','specs','audits']:
        for path in sorted((ROOT/name).rglob('*.json')):walk(read(path),str(path))
    inventory=[];ownbytes=0
    for name,expected in sorted(refs.items()):
        p=Path(name);own=p.is_relative_to(ROOT);exists=p.is_file();state='inherited identity recorded; numerical contents not reopened';actual=None
        if own:
            actual=digest(p) if exists else None;state='verified' if len(expected)==1 and actual in expected else 'content mismatch/missing'
            if state!='verified':issues.append(dict(issue='round2 bound artifact mismatch',path=name,expected=sorted(expected),actual=actual))
            if exists:ownbytes+=p.stat().st_size
        elif p.is_relative_to(REPO) and exists:
            actual=digest(p);state='repository source verified' if len(expected)==1 and actual in expected else 'repository source mismatch'
            if state!='repository source verified':issues.append(dict(issue=state,path=name,expected=sorted(expected),actual=actual))
        elif not exists:state='inherited missing';issues.append(dict(issue=state,path=name))
        inventory.append(dict(path=name,expected=sorted(expected),actual=actual,status=state,bytes=p.stat().st_size if exists else None,origins=sorted(origins[name])))
    objects=list((ROOT/'code/objects').iterdir())
    for p in objects:
        if p.is_file() and digest(p)!=p.name:issues.append(dict(issue='source object mismatch',path=str(p)))
    required=[ROOT/'reports'/f'synthesis-{q}-{ds}-v2.json' for q in ['teacher','propagation','growth','serving'] for ds in DATASETS]+[ROOT/'reports/publication-v2.json',ROOT/'reports/diagnostic-publication-v1.json',ROOT/'reports/continuation-publication-v1.json',ROOT/'reports/method-resource-audit-v1.json']
    required += [ROOT/'reports'/f'{kind}-{ds}.json' for kind in ['teacher-truth-scope','teacher-coordinate-oracle','objective-audit','propagation-target-profile','propagation-id-atom','growth-balanced-cost'] for ds in DATASETS]
    required += [ROOT/'reports/figure-layout-v2.json']
    for p in required:
        if not p.exists() or read(p)['status']!='complete':issues.append(dict(issue='required report incomplete',path=str(p)))
    outdir=ROOT/'audits/closeout';outdir.mkdir(exist_ok=True);immutable(outdir/'artifact-inventory-v1.json',dict(created_utc=now(),artifacts=inventory,own_bytes_hashed=ownbytes,protected_numerical_arrays_reopened=False))
    immutable(OUT,dict(status='complete',experiment_id='BDS-R2-evidence-audit-v1',registration=bind(REG),required_reports={p.name:bind(p) for p in required if p.exists()},jobs=jobs,job_counts=dict(Counter(v['status'] for v in jobs)),sources=list(sources.values()),source_changes_review=changes,source_objects_checked=len(objects),artifact_inventory=bind(outdir/'artifact-inventory-v1.json'),inherited_dependencies=bind(ROOT/'reports/method-resource-audit-v1.json'),issues=issues,all_checks_pass=not issues,elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
