"""Assemble immutable execution closure inputs from completed MiniMix UMAP test jobs."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
R=Path('/data2/latent-basemap-research/benchmark-20261019')
INV_IN=R/'reports/score-reviews/minilm-mix-umap-test-witness-inventory-v2.json'
INV_OUT=R/'reports/score-reviews/minilm-mix-umap-test-score-execution-inventory-v2.json'
REQ_OUT=R/'reports/score-reviews/minilm-mix-umap-test-score-execution-request-v2.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):
 if Path(p).exists():raise FileExistsError(p)
 Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
def main():
 source=json.loads(INV_IN.read_text());entries=[]
 if len(source.get('entries',[]))!=6:raise ValueError('expected six witness entries')
 for e in source['entries']:
  sp=Path(e['score_spec']); wp=Path(e['witness_spec']);score=json.loads(sp.read_text());wit=json.loads(wp.read_text())
  sr=R/'jobs'/score['id']/'receipt.json';wr=R/'jobs'/wit['id']/'receipt.json';so=Path(score['expected_outputs'][0]);wo=Path(wit['expected_outputs'][0])
  for name,p,expected in [('score_receipt',sr,score['id']),('witness_receipt',wr,wit['id']),('score_summary',so,None),('witness_output',wo,None)]:
   if not p.is_file():raise FileNotFoundError(p)
   if name.endswith('receipt'):
    rec=json.loads(p.read_text())
    if rec.get('status')!='complete' or rec.get('returncode')!=0 or rec.get('id')!=expected:raise ValueError(f'incomplete {name}: {p}')
  srec=json.loads(sr.read_text());wrec=json.loads(wr.read_text())
  if srec.get('expected_outputs')!=[str(so)] or wrec.get('expected_outputs')!=[str(wo)]:raise ValueError('scheduler output mismatch')
  witness=json.loads(wo.read_text())
  if witness.get('inputs',{}).get('score_summary',{}).get('path')!=str(so) or witness.get('inputs',{}).get('score_summary',{}).get('sha256')!=sha(so):raise ValueError('witness not linked to exact score summary')
  score_obj={'id':score['id'],'receipt_path':str(sr),'receipt_sha256':sha(sr),'spec_path':str(sp),'spec_sha256':sha(sp),'summary_path':str(so),'summary_sha256':sha(so)}
  witness_obj={'id':wit['id'],'output_path':str(wo),'output_sha256':sha(wo),'receipt_path':str(wr),'receipt_sha256':sha(wr),'spec_path':str(wp),'spec_sha256':sha(wp)}
  entries.append({'query_role':'test_queries','reference_panel':e['reference_panel'],'score':score_obj,'witness':witness_obj})
 out={'schema':'benchmark-test-score-execution-inventory-v1','status':'complete','dataset_id':'minilm-mix','training_rows':524288,'methods':['U2-d','U2-n60'],'test_gate_receipts':{}}
 for method in ('U2-d','U2-n60'):
  pub=R/f'test-gates/minilm-mix-v5-512k-{method}-score-v3/publication.json';x=json.loads(pub.read_text());gate=x['gate'];gp=Path(gate['path'])
  if sha(gp)!=gate['sha256']:raise ValueError('gate receipt mismatch')
  out['test_gate_receipts'][method]={'path':str(gp),'sha256':sha(gp)}
 out['entries']=entries;dump(INV_OUT,out)
 dump(REQ_OUT,{'packets':[{'inventory':str(INV_OUT),'inventory_sha256':sha(INV_OUT),'reviews':{'U2-d':{'coordinate':'pending_root_execution','arithmetic':'pending_root_execution'},'U2-n60':{'coordinate':'pending_root_execution','arithmetic':'pending_root_execution'}}}]})
 print(INV_OUT,sha(INV_OUT));print(REQ_OUT,sha(REQ_OUT))
if __name__=='__main__':main()
