"""Bind completed OA2M N3 scores/witnesses into manager review packets."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
ROOT=Path('/data2/latent-basemap-research/benchmark-20261019')
SCORES=ROOT/'reports/score-reviews/openalex-rowwise2m-N3-public-score-job-inventory-v2.json'
WITNESSES=ROOT/'reports/score-reviews/openalex-rowwise2m-N3-public-witness-inventory-v2.json'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def bind(p):
 p=Path(p).resolve()
 return {'path':str(p),'sha256':sha(p)}

def main():
 score_inv=json.loads(SCORES.read_text()); witness_inv=json.loads(WITNESSES.read_text())
 assert len(score_inv['entries'])==len(witness_inv['entries'])==6
 assert witness_inv['method']=='N3' and witness_inv['training_rows']==2_000_000
 witness_by_summary={Path(e['score_summary']).resolve():e for e in witness_inv['entries']}
 entries=[]; panels=[]; witness_impls=set()
 for s in score_inv['entries']:
  summary_path=Path(s['output']).resolve()
  w=witness_by_summary[summary_path]
  score_id=s['id']; witness_id=w['id']
  score_spec=ROOT/'jobs/specs/openalex-rowwise2m-N3-public-v2'/(score_id+'.job.json')
  score_receipt=ROOT/'jobs'/score_id/'receipt.json'
  witness_spec=Path(w['spec_path']).resolve(); witness_receipt=ROOT/'jobs'/witness_id/'receipt.json'
  witness_output=Path(w['output']).resolve()
  for p in (summary_path,score_spec,score_receipt,witness_spec,witness_receipt,witness_output):
   if not p.is_file():raise FileNotFoundError(p)
  sr=json.loads(score_receipt.read_text());wr=json.loads(witness_receipt.read_text())
  assert sr['status']==wr['status']=='complete' and sr['returncode']==wr['returncode']==0
  assert str(summary_path) in sr['expected_outputs'] and str(witness_output) in wr['expected_outputs']
  score=json.loads(summary_path.read_text()); witness=json.loads(witness_output.read_text())
  assert witness['status']=='passed' and witness['comparison_identity']==score['comparison_identity']
  witness_impls.add(witness['implementation']['sha256'])
  entries.append({'query_role':s['query_role'],'reference_panel':s['reference_panel'],
   'score':{'id':score_id,'receipt_path':str(score_receipt),'receipt_sha256':sha(score_receipt),
            'spec_path':str(score_spec),'spec_sha256':sha(score_spec),
            'summary_path':str(summary_path),'summary_sha256':sha(summary_path)},
   'witness':{'id':witness_id,'receipt_path':str(witness_receipt),'receipt_sha256':sha(witness_receipt),
              'spec_path':str(witness_spec),'spec_sha256':sha(witness_spec),
              'output_path':str(witness_output),'output_sha256':sha(witness_output)}})
  panels.append({'summary':bind(summary_path),'witness':bind(witness_output)})
 assert len(witness_impls)==1
 execution_inventory={'schema':'manager-score-execution-inventory-v1','status':'complete',
                      'entries':entries}
 execution_path=ROOT/'reports/score-reviews/openalex-rowwise2m-N3-public-score-execution-inventory-v1.json'
 coord_output=ROOT/'reports/score-reviews/openalex-rowwise2m-N3-dev-fitted-coordinate-review-v1.json'
 coord_path=ROOT/'reports/score-reviews/openalex-rowwise2m-N3-dev-fitted-coordinate-review-v1.inputs.json'
 bundle_output=ROOT/'reports/score-reviews/openalex-rowwise2m-N3-dev-fitted-bundle-review-v1.json'
 bundle_path=ROOT/'reports/score-reviews/openalex-rowwise2m-N3-dev-fitted-bundle-review-v1.inputs.json'
 request_path=ROOT/'reports/score-reviews/openalex-rowwise2m-N3-public-score-execution-request-v1.json'
 for p in (execution_path,coord_path,coord_output,bundle_path,bundle_output,request_path):
  if p.exists():raise FileExistsError(p)
 execution_path.write_text(json.dumps(execution_inventory,indent=2,sort_keys=True)+'\n')
 coord={'output':str(coord_output),'panels':panels}
 coord_path.write_text(json.dumps(coord,indent=2,sort_keys=True)+'\n')
 bundle_panels=[]
 for i,panel in enumerate(panels,1):
  bundle_panels.append({**panel,'arithmetic_output':str(ROOT/f'reports/score-reviews/openalex-rowwise2m-N3-panel-{i}-arithmetic-v1.json')})
 bundle={'campaign_root':str(ROOT),'output':str(bundle_output),'panels':bundle_panels,
         'reviewed_witness_implementation_sha256':sorted(witness_impls)}
 bundle_path.write_text(json.dumps(bundle,indent=2,sort_keys=True)+'\n')
 request={'packets':[{'inventory':str(execution_path),'reviews':{'N3':{
  'coordinate':str(coord_output),'arithmetic':str(bundle_output)}}}]}
 request_path.write_text(json.dumps(request,indent=2,sort_keys=True)+'\n')
 outputs=[execution_path,coord_path,bundle_path,request_path]
 print(json.dumps({'outputs':[{'path':str(p),'sha256':sha(p)} for p in outputs],
                   'witness_implementation_sha256':sorted(witness_impls)},indent=2))
 return 0
if __name__=='__main__':raise SystemExit(main())
