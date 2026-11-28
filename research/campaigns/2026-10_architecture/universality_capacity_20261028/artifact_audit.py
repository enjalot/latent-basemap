"""Verify owned evidence, resolving declared archives and scratch retirement."""
from .common import *
from .jobs import spec,enqueue
from . import scheduler
import sys,time

REG=ROOT/'registrations/U0-artifact-closeout-audit-v1.json'
FOLDERS=['registrations','data','reports','scores','dimension-scores','large-scores','native-scores','density-scores','contrasts','geometry','regional-geometry','scale-diagnostics','locality-loss','reliability','precision','archives','audits']


def register():
    immutable(REG,dict(status='registered',experiment_id='UC-U0-artifact-closeout-audit-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
        scope='Owned scientific manifests and their file bindings, all admitted scientific source/registration bindings, explicit lossless archives, and declared scratch retirements. Upstream datasets and predecessor numerical outcomes are not opened; inherited bindings are counted separately.',
        interpretation='An archived original is resolved through its lossless receipt and the actual compressed artifact hash. A declared scratch retirement is distinct from a recoverable archive. Historical code versions resolve through retained content-addressed source objects; current scientific job-source bindings must still match.',
        timing='One early audit and a final audit after ordinary-work cutoff. The report refresher opens that final dependency only at/after the registered ordinary-work cutoff. Each audit has600seconds/2CPU/4GiB RAM and.05GiB disk within closeout reserve.',
        reporting='Preserve unresolved mismatches as review findings. Never rewrite an original binding or claim an unrun audit passed.'))
    for phase in ['early','final']:
        enqueue(spec('23-artifact-audit-'+phase,MODULE+'.artifact_audit',['run',phase],threads=2,memory=4,seconds=600,disk=.05,
            outputs=[ROOT/'reports'/f'artifact-audit-{phase}-v1.json'],card='U0',experiment='UC-U0-artifact-closeout-audit-v1',registration=REG,sources=[__file__],category='closeout'),
            [] if phase=='early' else [dict(path=str(ROOT/'reports/closing-window-open-v1.json'),status='complete')])


def walk(value):
    if isinstance(value,dict):
        if isinstance(value.get('path'),str) and isinstance(value.get('sha256'),str) and len(value['sha256'])==64:yield value
        for v in value.values():yield from walk(v)
    elif isinstance(value,list):
        for v in value:yield from walk(v)


def run(phase):
    assert phase in ['early','final'];started=time.monotonic();cachep=ROOT/'artifact-hash-cache.json';cache=read(cachep) if cachep.exists() else {};hashes={};errors=[]
    def file_sha(path):
        path=Path(path);st=path.stat();key=f'{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}'
        if key not in hashes:hashes[key]=cache.get(key) or sha(path)
        return hashes[key]
    documents=[]
    for folder in FOLDERS:
        for p in (ROOT/folder).rglob('*.json'):
            if any(token in p.name for token in ['live','artifact-audit-']):continue
            documents.append((p,read(p)))
    for base in [SECONDARY/'fits',SECONDARY/'native',SECONDARY/'graphs',SECONDARY/'graph-archives']:
        for p in base.rglob('*.json'):
            if 'live' in p.name:continue
            documents.append((p,read(p)))
    archives={};retired={}
    def metadata(value,path):
        if isinstance(value,dict):
            if value.get('lossless_verified') and isinstance(value.get('original'),dict) and isinstance(value.get('archive'),dict):
                b=value['original'];archives[(b['path'],b['sha256'])]=(value['archive'],path)
            for key,v in value.items():
                if 'retir' in key and isinstance(v,list):
                    for b in walk(v):retired[(b['path'],b['sha256'])]=path
                metadata(v,path)
            if value.get('status')=='verified_for_retirement' and value.get('query_indices_similarities_bit_exact') and 'index' in value:
                b=value['index'];retired[(b['path'],b['sha256'])]=path
        elif isinstance(value,list):
            for v in value:metadata(v,path)
    for p,r in documents:metadata(r,p)
    counts={};seen=set();resolutions=[]
    def mark(kind,b,origin,detail=None):
        counts[kind]=counts.get(kind,0)+1
        if kind!='current_owned_file':resolutions.append(dict(kind=kind,binding=dict(path=b['path'],sha256=b['sha256']),origin=str(origin),detail=detail))
    for origin,record in documents:
        for b in walk(record):
            path=Path(b['path']);key=(str(path),b['sha256'])
            if key in seen:continue
            seen.add(key);owned=path.is_relative_to(ROOT) or path.is_relative_to(SECONDARY)
            code=path.is_relative_to(RUNTIME)
            if not owned and not code:
                mark('inherited_or_external_binding_not_opened',b,origin);continue
            if path.is_file() and file_sha(path)==b['sha256']:
                mark('current_owned_file',b,origin);continue
            if key in archives:
                arc,receipt=archives[key];ap=Path(arc['path'])
                if ap.is_file() and file_sha(ap)==arc['sha256']:
                    mark('verified_lossless_archive',b,origin,dict(archive=arc,receipt=str(receipt)));continue
            if key in retired:
                mark('declared_retired_scratch',b,origin,dict(retirement_record=str(retired[key])));continue
            obj=ROOT/'code/objects'/b['sha256']
            if code and obj.is_file() and file_sha(obj)==b['sha256']:
                mark('historical_source_object',b,origin,dict(object=str(obj)));continue
            errors.append(dict(binding=dict(path=str(path),sha256=b['sha256']),origin=str(origin),exists=path.exists(),actual_sha256=file_sha(path) if path.is_file() else None))
        if isinstance(record,dict) and isinstance(record.get('files_sha256'),dict):
            for filename,digest in record['files_sha256'].items():
                p=origin.parent/filename
                if not p.is_file() or file_sha(p)!=digest:errors.append(dict(relative_file=str(p),expected_sha256=digest,origin=str(origin)))
    source_errors=[];specs=0
    for p in (ROOT/'specs').glob('*.job.json'):
        s=read(p);scheduler.validate(s,read(ROOT/'campaign.json'));specs+=1
        for b in [s['registration'],*s['source_bindings']]:
            path=Path(b['path'])
            if not path.is_file() or file_sha(path)!=b['sha256']:source_errors.append(dict(job=s['id'],binding=b))
    write(cachep,{**cache,**hashes})
    result=dict(status='complete',passed=not errors and not source_errors,phase=phase,registration=bind(REG),created_utc=now(),manifest_count=len(documents),distinct_file_bindings=len(seen),
        classifications=counts,resolutions=resolutions,unresolved_artifact_bindings=errors,current_job_source_bindings=dict(specs=specs,errors=source_errors,passed=not source_errors),
        confirmation_or_predecessor_numerical_outcomes_opened=False,elapsed_seconds=time.monotonic()-started,
        scope='Complete manifests visible at audit time. Missing future outcomes are pending/unexecuted, not fabricated. Hash cache keys include filesystem device/inode/size/mtime; declared archives retain original identities.')
    immutable(ROOT/'reports'/f'artifact-audit-{phase}-v1.json',result)
    lines=['# Evidence integrity audit','',f'Phase: {phase}; completed {result["created_utc"]}. [Campaign](README.md) · [Resource accounting](resource-accounting.md)','',
        f'Passed: **{result["passed"]}**. Checked {len(documents)} manifests, {len(seen)} distinct bindings and the source/registration bindings of {specs} admitted specifications.','',
        '| Classification | Distinct bindings |','|---|---:|']+[f'| {k} | {v} |' for k,v in sorted(counts.items())]
    lines+=['',f'Unresolved owned artifact bindings: {len(errors)}. Current scientific source-binding errors: {len(source_errors)}. [Exact findings and resolutions]('+str(ROOT/'reports'/f'artifact-audit-{phase}-v1.json')+') (gsv).','',
        'Archived inputs remain recoverable bit for bit; declared scratch retirement is reported separately. Upstream corpora and predecessor/confirmation numerical outcomes were not opened by this audit. The final phase is scheduled after the ordinary-work cutoff and must complete before the hard batch deadline.']
    (DOCS/'evidence-audit.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
