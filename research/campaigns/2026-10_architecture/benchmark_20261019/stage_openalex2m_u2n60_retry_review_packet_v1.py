"""Bind mixed-publication OA2M U2-n60 sealed panels without rerunning scores."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

R=Path('/data2/latent-basemap-research/benchmark-20261019')
REVIEW=R/'reports/score-reviews'
OLD_INV=REVIEW/'larger-sealed-scalar-witness-job-inventory-v2.json'
RETRY_SCORE_ID='openalex2m-U2-n60-test-train_union_proj_3x_2m-retry-v1-v1'
RETRY_WITNESS_ID='openalex2m-U2-n60-test-train_union_proj_3x_2m-retry-v1-scalar-witness-v1'
RETRY_SCORE_SPEC=R/'test-gates/openalex-rowwise2m-U2-n60-union-retry-score-publication-v1/openalex2m-U2-n60-test-train_union_proj_3x_2m-retry-v1.job.json'
RETRY_SUMMARY=R/'scores-test-v2/openalex-denseon/2m/U2-n60/test-request-retry-v1/train_union_proj_3x_2m/summary.json'
RETRY_WITNESS_SPEC=R/'jobs/specs/larger-sealed-scalar-witnesses-v5/openalex2m-U2-n60-test-train_union_proj_3x_2m-retry-v1-scalar-witness-v1.job.json'
RETRY_WITNESS=R/'reports/score-reviews/larger-sealed-scalar-witnesses-v5/openalex-denseon/2000000/U2-n60/test_queries__train_union_proj_3x_2m_retry.json'
OLD_PUBLICATION=R/'test-gates/openalex-rowwise2m-U2-n60-score-publication-v1/publication.json'
RETRY_PUBLICATION=R/'test-gates/openalex-rowwise2m-U2-n60-union-retry-score-publication-v1/publication.json'
OUT=REVIEW/'openalex2m-U2-n60-mixed-publication-review-v1'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p): p=Path(p).resolve(); return {'path':str(p),'sha256':sha(p)}
def write(p,v):
 p=Path(p)
 if p.exists(): raise FileExistsError(p)
 p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def successful(spec_path,summary_path,witness_spec_path,witness_path):
 sp,wp=Path(spec_path),Path(witness_spec_path); sm,wt=Path(summary_path),Path(witness_path)
 ss,ws=json.loads(sp.read_text()),json.loads(wp.read_text())
 srp=R/'jobs'/ss['id']/'receipt.json'; wrp=R/'jobs'/ws['id']/'receipt.json'
 sr,wr=json.loads(srp.read_text()),json.loads(wrp.read_text())
 sj,wj=json.loads(sm.read_text()),json.loads(wt.read_text())
 if ss.get('id')!=sr.get('id') or sr.get('status')!='complete' or sr.get('returncode')!=0: raise ValueError(f'score did not pass: {sp}')
 if ws.get('id')!=wr.get('id') or wr.get('status')!='complete' or wr.get('returncode')!=0: raise ValueError(f'witness did not pass: {wp}')
 if hashlib.sha256(json.dumps(ss,sort_keys=True).encode()).hexdigest()!=sr.get('spec_sha256'): raise ValueError('score receipt spec digest mismatch')
 if str(sm.resolve()) not in ss.get('expected_outputs',[]) or str(sm.resolve()) not in sr.get('expected_outputs',[]): raise ValueError('summary unbound')
 if str(wt.resolve()) not in wr.get('expected_outputs',[]): raise ValueError('witness unbound')
 if wj.get('status')!='passed' or wj.get('comparison_identity')!=sj.get('comparison_identity'): raise ValueError('witness identity/status mismatch')
 e={'query_role':sj['comparison_identity']['query_role'],'reference_panel':sj['comparison_identity']['reference_panel'],
    'summary':bind(sm),'witness':bind(wt),'score':{'id':ss['id'],'spec_path':str(sp),'spec_sha256':sha(sp),'receipt_path':str(srp),'receipt_sha256':sha(srp),'summary_path':str(sm),'summary_sha256':sha(sm)},
    'witness_exec':{'id':ws['id'],'spec_path':str(wp),'spec_sha256':sha(wp),'receipt_path':str(wrp),'receipt_sha256':sha(wrp),'output_path':str(wt),'output_sha256':sha(wt)}}
 return e

def main():
 if OUT.exists(): raise FileExistsError(OUT)
 src=json.loads(OLD_INV.read_text())
 old=[x for x in src['jobs'] if x['dataset_id']=='openalex-denseon' and int(x['training_rows'])==2_000_000 and x['method']=='U2-n60' and x['reference_panel'] in ('ref_train_2m','ref_heldout_1000000')]
 if len(old)!=2: raise ValueError('expected original successful train and heldout panels')
 entries=[]
 for x in old:
  entries.append(successful(x['score_spec']['path'],x['score_summary']['path'],x['witness_spec']['path'],x['witness_output']))
 entries.append(successful(RETRY_SCORE_SPEC,RETRY_SUMMARY,RETRY_WITNESS_SPEC,RETRY_WITNESS))
 expected={('test_queries','ref_train_2m'),('test_queries','ref_heldout_1000000'),('test_queries','train_union_proj_3x_2m')}
 if {(e['query_role'],e['reference_panel']) for e in entries}!=expected: raise ValueError('mixed panel coverage mismatch')
 pubs={'original':OLD_PUBLICATION,'retry':RETRY_PUBLICATION}
 for p in pubs.values():
  d=json.loads(p.read_text())
  if d.get('status')!='published': raise ValueError(f'publication not passed: {p}')
 impl={json.loads(Path(e['witness']['path']).read_text())['implementation']['sha256'] for e in entries}
 if len(impl)!=1: raise ValueError('witness implementation changed')
 OUT.mkdir(parents=True)
 coordout=OUT/'coordinate-review.json'; bundleout=OUT/'bundle-review.json'
 bundlepanels=[{'summary':e['summary'],'witness':e['witness'],'arithmetic_output':str(OUT/f"{e['query_role']}__{e['reference_panel']}-arithmetic.json")} for e in entries]
 coordin=OUT/'coordinate-review.inputs.json'; bundlein=OUT/'bundle-review.inputs.json'
 write(coordin,{'output':str(coordout),'panels':[{'summary':e['summary'],'witness':e['witness']} for e in entries]})
 write(bundlein,{'campaign_root':str(R),'output':str(bundleout),'reviewed_witness_implementation_sha256':sorted(impl),'panels':bundlepanels})
 old_entries=[e for e in entries if e['reference_panel']!='train_union_proj_3x_2m']
 retry_entries=[e for e in entries if e['reference_panel']=='train_union_proj_3x_2m']
 def execution_item(e):
  return {'query_role':e['query_role'],'reference_panel':e['reference_panel'],'score':e['score'],'witness':e['witness_exec']}
 oldinv=OUT/'execution-inventory-original-publication.json'; retryinv=OUT/'execution-inventory-retry-publication.json'; request=OUT/'execution-request.json'
 write(oldinv,{'schema':'manager-score-execution-inventory-v1','status':'complete','dataset_id':'openalex-denseon','entries':[execution_item(e) for e in old_entries]})
 write(retryinv,{'schema':'manager-score-execution-inventory-v1','status':'complete','dataset_id':'openalex-denseon','entries':[execution_item(e) for e in retry_entries]})
 write(request, {'packets': [
  {'inventory': str(oldinv), 'score_publication': str(OLD_PUBLICATION),
   'reviews': {'U2-n60': {'coordinate': str(coordout), 'arithmetic': str(bundleout)}}},
  {'inventory': str(retryinv), 'score_publication': str(RETRY_PUBLICATION),
   'reviews': {'U2-n60': {'coordinate': str(coordout), 'arithmetic': str(bundleout)}}},
 ]})
 receipt=OUT/'staging-receipt.json'
 write(receipt,{'schema':'openalex2m-U2-n60-mixed-publication-review-packet-v1','status':'complete_pending_manager_review','coordinate_inputs':bind(coordin),'bundle_inputs':bind(bundlein),'original_execution_inventory':bind(oldinv),'retry_execution_inventory':bind(retryinv),'execution_request':bind(request),'publications':{k:bind(v) for k,v in pubs.items()},'panels':entries})
 print(json.dumps({'status':'complete','receipt':bind(receipt),'coordinate_inputs':bind(coordin),'bundle_inputs':bind(bundlein),'execution_request':bind(request)},sort_keys=True))
if __name__=='__main__': main()
