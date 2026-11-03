"""Refresh completion-time summary bindings for an already staged witness inventory."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

R=Path('/data2/latent-basemap-research/benchmark-20261019')
SRC=R/'reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v6.json'
OUT=R/'reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v7.json'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    if OUT.exists(): raise FileExistsError(OUT)
    d=json.loads(SRC.read_text())
    if d.get('schema')!='benchmark-larger-sealed-scalar-witness-job-inventory-v6':
        raise ValueError('unexpected parent witness inventory schema')
    for e in d['jobs']:
        rid=e['score_spec']['id']; specp=Path(e['score_spec']['path']); summary=Path(e['score_summary']['path'])
        if sha(specp)!=e['score_spec']['sha256'] or json.loads(specp.read_text()).get('id')!=rid:
            raise ValueError(f'score spec binding mismatch: {rid}')
        receiptp=R/'jobs'/rid/'receipt.json'
        complete=False; digest=None
        if receiptp.is_file():
            receipt=json.loads(receiptp.read_text())
            spec=json.loads(specp.read_text())
            canonical=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
            complete=(receipt.get('id')==rid and receipt.get('status')=='complete' and
                      receipt.get('returncode')==0 and receipt.get('spec_sha256')==canonical and
                      str(summary) in spec.get('expected_outputs',[]) and
                      str(summary) in receipt.get('expected_outputs',[]) and summary.is_file())
            if complete: digest=sha(summary)
        e['score_summary']['present_at_staging']=summary.is_file()
        e['score_summary']['complete_at_staging']=complete
        e['score_summary']['sha256']=digest
    d['schema']='benchmark-larger-sealed-scalar-witness-job-inventory-v7'
    d['status']='refreshed_completion_bindings_pending_witness_execution'
    d['derived_from']={'path':str(SRC),'sha256':sha(SRC)}
    d['refresh_policy']='Only successful exact score receipts and their bound summaries are hashed; no score values are opened.'
    with OUT.open('x') as f: json.dump(d,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({'inventory':str(OUT),'sha256':sha(OUT),'jobs':len(d['jobs']),
                      'complete':sum(x['score_summary']['complete_at_staging'] for x in d['jobs'])},sort_keys=True))

if __name__=='__main__': main()
