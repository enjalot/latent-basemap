"""Stage per-method Jina UMAP sealed-score bundle/execution review inputs."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
R=Path('/data2/latent-basemap-research/benchmark-20261019')
WITNESS_IMPL='61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'
METHODS=('U2-d','U2-n60')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def bind(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def dump(p,x):
 p=Path(p)
 if p.exists():raise FileExistsError(p)
 p.write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def main():
 winv=R/'reports/score-reviews/pilot-umap-sealed-witness-inventory-v1.json';w=json.loads(winv.read_text())
 staged=[]
 for method in METHODS:
  pubp=R/f'test-gates/jina-multilingual-rowwise512k-{method}-score-v2/publication.json';pub=json.loads(pubp.read_text())
  gate=pub['gate']; entries=[e for e in w['entries'] if e['dataset_id']=='jina-multilingual' and e['method']==method]
  if len(entries)!=3:raise ValueError('expected three witness entries')
  score_by_panel={}
  for j in pub['jobs']:
   spec=json.loads(Path(j['path']).read_text()); cfg=json.loads(spec['argv'][spec['argv'].index('--config')+1]); score_by_panel[cfg['reference_panel']]=(j,spec)
  panels=[]; execution_entries=[]
  for e in entries:
   panel=e['reference_panel']; j,spec=score_by_panel[panel]; summary=Path(e['score_summary']); witness=Path(e['witness_output'])
   if not summary.is_file() or not witness.is_file():raise FileNotFoundError(f'pending score/witness {panel}')
   score_job_id=e['score_job_id']; score_rc=R/'jobs'/score_job_id/'receipt.json'
   witness_rc=R/'jobs'/e['witness_job_id']/'receipt.json'
   for rp in (score_rc,witness_rc):
    rec=json.loads(rp.read_text())
    if rec['status']!='complete' or rec['returncode']!=0:raise ValueError(f'incomplete execution {rp}')
   arithmetic=R/f'reports/score-reviews/jina-multilingual-512k-{method}-test-{panel}-arithmetic-v1.json'
   panels.append({'summary':bind(summary),'witness':bind(witness),'arithmetic_output':str(arithmetic)})
   execution_entries.append({'query_role':'test_queries','reference_panel':panel,
    'score':{'id':score_job_id,'receipt_path':str(score_rc),'receipt_sha256':sha(score_rc),'spec_path':j['path'],'spec_sha256':j['sha256'],'summary_path':str(summary),'summary_sha256':sha(summary)},
    'witness':{'id':e['witness_job_id'],'output_path':str(witness),'output_sha256':sha(witness),'receipt_path':str(witness_rc),'receipt_sha256':sha(witness_rc),'spec_path':e['witness_spec'],'spec_sha256':sha(e['witness_spec'])}})
  bundleout=R/f'reports/score-reviews/jina-multilingual-{method}-test-bundle-review-v1.json'
  bundlein=R/f'reports/score-reviews/jina-multilingual-{method}-test-bundle-review-v1.inputs.json'
  dump(bundlein,{'campaign_root':str(R),'output':str(bundleout),'reviewed_witness_implementation_sha256':[WITNESS_IMPL],'panels':panels})
  inventory=R/f'reports/score-reviews/jina-multilingual-{method}-test-score-execution-inventory-v1.json'
  dump(inventory,{'schema':'benchmark-score-execution-inventory-v1','status':'complete','dataset_id':'jina-multilingual','entries':execution_entries})
  request=R/f'reports/score-reviews/jina-multilingual-{method}-test-score-execution-request-v1.json'
  dump(request,{'packets':[{'inventory':str(inventory),'score_publication':str(pubp),'reviews':{method:{'arithmetic':str(bundleout)}}}]})
  staged.append({'method':method,'bundle_input':bind(bundlein),'bundle_output':str(bundleout),'execution_inventory':bind(inventory),'execution_request':bind(request),'score_publication':bind(pubp),'panels':len(panels)})
 out=R/'reports/score-reviews/jina-multilingual-umap-test-review-packet-index-v1.json'
 dump(out,{'schema':'jina-multilingual-umap-test-review-packet-index-v1','status':'staged','witness_inventory':bind(winv),'methods':staged})
 print(json.dumps(bind(out),indent=2))
if __name__=='__main__':main()
