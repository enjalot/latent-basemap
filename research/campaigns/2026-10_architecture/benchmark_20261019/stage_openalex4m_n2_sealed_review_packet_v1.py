"""Stage a hash-bound review packet for the completed OA 4M N2 sealed triplet."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
R=Path('/data2/latent-basemap-research/benchmark-20261019')
INV=R/'reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v2.json'
OUT=R/'reports/score-reviews/larger-sealed-method-reviews-v3'
DATASET='openalex-denseon'; N=4_000_000; METHOD='N2'
PANELS=('ref_train_4m','ref_heldout_1000000','train_union_proj_3x_4m')
WITNESS_DIR=R/'jobs/specs/larger-sealed-scalar-witnesses-v4'
WITNESS_OUT=R/'reports/score-reviews/larger-sealed-scalar-witnesses-v4/openalex-denseon/4000000/N2'
def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()
def bind(p:Path)->dict:return {'path':str(p),'sha256':sha(p)}
def dump(p:Path,obj:dict):
 if p.exists(): raise FileExistsError(p)
 p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def main():
 if OUT.exists(): raise FileExistsError(OUT)
 inv=json.loads(INV.read_text())
 if inv.get('schema')!='benchmark-larger-sealed-scalar-witness-job-inventory-v2': raise ValueError('wrong inventory schema')
 if sha(Path(inv['runner']['path']))!=inv['runner']['sha256']: raise ValueError('witness runner binding changed')
 if len([e for e in inv['jobs'] if e['dataset_id']==DATASET and int(e['training_rows'])==N and e['method']==METHOD])!=3: raise ValueError('expected original three OA4M panels')
 result=[]; OUT.mkdir(parents=True)
 bundle_path=OUT/'openalex-denseon-4000000-N2-test-bundle-review.inputs.json'
 bundle_out=OUT/'openalex-denseon-4000000-N2-test-bundle-review.json'
 exec_inv_path=OUT/'openalex-denseon-4000000-N2-test-execution-inventory.json'
 exec_req_path=OUT/'openalex-denseon-4000000-N2-test-execution-request.json'
 exec_out=OUT/'openalex-denseon-4000000-N2-test-execution-closure.json'
 panels=[]; executions=[]; publications=set()
 for panel in PANELS:
  matches=[e for e in inv['jobs'] if e['dataset_id']==DATASET and int(e['training_rows'])==N and e['method']==METHOD and e['reference_panel']==panel]
  if len(matches)!=1: raise ValueError(f'{panel}: expected one source entry')
  e=matches[0]
  oldid=e['witness_spec']['id']
  newname=f'openalex4m-N2-test-{panel}-v3-scalar-witness-v1.job.json'
  witness_spec=WITNESS_DIR/newname
  wd=json.loads(witness_spec.read_text())
  witness_id=wd['id']; witness_out=Path(wd['expected_outputs'][0])
  if oldid not in ('openalex4m-N2-test-ref_train_4m-v1-scalar-witness-v1','openalex4m-N2-test-ref_heldout_1000000-v1-scalar-witness-v1','openalex4m-N2-test-train_union_proj_3x_4m-v1-scalar-witness-v1'):
   raise ValueError(f'unexpected source witness id {oldid}')
  score_spec=Path(e['score_spec']['path']); score_receipt=R/'jobs'/e['score_spec']['id' ]/'receipt.json'
  summary=Path(e['score_summary']['path']); witness_receipt=R/'jobs'/witness_id/'receipt.json'
  for p in (score_spec,score_receipt,summary,witness_spec,witness_receipt,witness_out):
   if not p.is_file(): raise FileNotFoundError(p)
  ss=json.loads(score_spec.read_text()); sr=json.loads(score_receipt.read_text()); ws=json.loads(witness_spec.read_text()); wr=json.loads(witness_receipt.read_text())
  if sha(score_spec)!=e['score_spec']['sha256'] or ss['id']!=e['score_spec']['id']: raise ValueError('score spec mismatch')
  if sr.get('status')!='complete' or sr.get('returncode')!=0 or sr.get('id')!=ss['id']: raise ValueError('score job incomplete')
  if str(summary) not in ss.get('expected_outputs',[]) or str(summary) not in sr.get('expected_outputs',[]): raise ValueError('summary unbound')
  if ws.get('id')!=witness_id or wr.get('status')!='complete' or wr.get('returncode')!=0 or wr.get('id')!=witness_id: raise ValueError('witness job incomplete')
  if str(witness_out) not in wr.get('expected_outputs',[]): raise ValueError('witness output unbound')
  # All score cells use the original public gate, even though witness execution is in v3 path.
  publications.add(e['score_publication']['path'])
  panels.append({'summary':bind(summary),'witness':bind(witness_out),'arithmetic_output':str(OUT/f'openalex-denseon-4000000-N2-{panel}-arithmetic.json')})
  executions.append({'query_role':e['query_role'],'reference_panel':panel,
   'score':{'id':ss['id'],'receipt_path':str(score_receipt),'receipt_sha256':sha(score_receipt),'spec_path':str(score_spec),'spec_sha256':sha(score_spec),'summary_path':str(summary),'summary_sha256':sha(summary)},
   'witness':{'id':witness_id,'output_path':str(witness_out),'output_sha256':sha(witness_out),'receipt_path':str(witness_receipt),'receipt_sha256':sha(witness_receipt),'spec_path':str(witness_spec),'spec_sha256':sha(witness_spec)}})
 if len(publications)!=1: raise ValueError('panels do not share one publication')
 dump(bundle_path,{'campaign_root':str(R),'output':str(bundle_out),'reviewed_witness_implementation_sha256':inv['witness_implementation']['sha256'],'panels':panels})
 dump(exec_inv_path,{'schema':'benchmark-larger-sealed-method-execution-inventory-v1','status':'complete','entries':executions})
 dump(exec_req_path,{'packets':[{'inventory':str(exec_inv_path),'score_publication':next(iter(publications)),'reviews':{'N2':{'arithmetic':str(bundle_out)}}}]})
 receipt=OUT/'staging-receipt.json'
 dump(receipt,{'schema':'openalex4m-n2-sealed-review-staging-v1','status':'complete_pending_manager_review','source_inventory':bind(INV),'witness_specs':[bind(WITNESS_DIR/f'openalex4m-N2-test-{p}-v3-scalar-witness-v1.job.json') for p in PANELS],'bundle_inputs':bind(bundle_path),'execution_inventory':bind(exec_inv_path),'execution_request':bind(exec_req_path),'score_publication':next(iter(publications)),'training_rows':N})
 print(json.dumps({'status':'complete_pending_manager_review','receipt':bind(receipt),'bundle_inputs':bind(bundle_path),'execution_inventory':bind(exec_inv_path),'execution_request':bind(exec_req_path),'witnesses':[{ 'panel':p, 'id':json.loads((WITNESS_DIR/f'openalex4m-N2-test-{p}-v3-scalar-witness-v1.job.json').read_text())['id']} for p in PANELS]},sort_keys=True))
if __name__=='__main__': main()
