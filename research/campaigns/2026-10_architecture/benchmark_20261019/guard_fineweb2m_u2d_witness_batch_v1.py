"""Hash-check the six completed FineWeb 2M U2-d scores before witnesses."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
from experiments.benchmark_20261019.guard_scalar_witness_dependencies_v1 import guard
R=Path('/data2/latent-basemap-research/benchmark-20261019')
SCORES=R/'reports/score-reviews/fineweb-rowwise2m-U2-d-public-score-job-inventory-v3.json'
WITS=R/'reports/score-reviews/fineweb-rowwise2m-U2-d-public-witness-inventory-v3.json'
OUT=R/'reports/score-reviews/fineweb2m-U2-d-witness-guards-v1'
INV=OUT/'dependency-inventory.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 if OUT.exists(): raise FileExistsError(OUT)
 sd=json.loads(SCORES.read_text()); wd=json.loads(WITS.read_text())
 if len(sd['entries'])!=6 or len(wd['entries'])!=6: raise ValueError('expected six score and witness entries')
 if sha(Path(wd['implementation']['path']))!=wd['implementation']['sha256']: raise ValueError('witness implementation changed')
 wm={(e['query_role'],e['reference_panel']):e for e in wd['entries']}
 jobs=[]
 for s in sd['entries']:
  key=(s['query_role'],s['reference_panel']); w=wm.get(key)
  if not w: raise ValueError(f'missing witness {key}')
  sp=Path(s['spec_path']); summ=Path(s['output']); wp=Path(w['spec_path']); spec=json.loads(sp.read_text()); witness=json.loads(wp.read_text())
  if sha(sp)!=s['spec_sha256'] or spec.get('id')!=s['id']: raise ValueError(f'score spec mismatch: {key}')
  if sha(wp)!=w['spec_sha256'] or witness.get('id')!=w['id']: raise ValueError(f'witness spec mismatch: {key}')
  rec=R/'jobs'/s['id']/'receipt.json'
  if not rec.is_file() or not summ.is_file(): raise FileNotFoundError(f'score incomplete: {key}')
  rd=json.loads(rec.read_text())
  canon=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
  if rd.get('status')!='complete' or rd.get('returncode')!=0 or rd.get('spec_sha256')!=canon: raise ValueError(f'score receipt/spec mismatch: {key}')
  if str(summ) not in spec.get('expected_outputs',[]) or str(summ) not in rd.get('expected_outputs',[]): raise ValueError(f'summary not receipt-bound: {key}')
  jobs.append({'dataset_id':s['dataset_id'],'training_rows':2_000_000,'method':'U2-d','query_role':s['query_role'],'reference_panel':s['reference_panel'],'score_spec':{'id':s['id'],'path':str(sp),'sha256':sha(sp)},'score_summary':{'path':str(summ),'sha256':sha(summ)},'witness_spec':{'id':w['id'],'path':str(wp),'sha256':sha(wp)},'witness_output':w['output']})
 if {(e['query_role'],e['reference_panel']) for e in jobs}!={(q,p) for q in ('dev_queries','fitted_train_prefix4096') for p in ('ref_train_2m','ref_heldout_1000000','train_union_proj_3x_2m')}: raise ValueError('registered panel coverage mismatch')
 OUT.mkdir(parents=True)
 inv={'schema':'scalar-witness-dependency-inventory-v1','witness_implementation':wd['implementation'],'jobs':jobs}
 with INV.open('x') as f: json.dump(inv,f,indent=2,sort_keys=True); f.write('\n')
 reports=[]
 for j in jobs:
  safe=f"{j['query_role']}__{j['reference_panel']}"; out=OUT/f'{safe}.json'
  report=guard(INV,j['score_spec']['id'],R,out)
  reports.append({'score_spec_id':j['score_spec']['id'],'guard':{'path':str(out),'sha256':sha(out)},'status':report['status']})
 receipt=OUT/'receipt.json'
 with receipt.open('x') as f: json.dump({'schema':'fineweb2m-U2-d-witness-dependency-guards-v1','status':'passed','score_inventory':{'path':str(SCORES),'sha256':sha(SCORES)},'witness_inventory':{'path':str(WITS),'sha256':sha(WITS)},'dependency_inventory':{'path':str(INV),'sha256':sha(INV)},'guards':reports},f,indent=2,sort_keys=True); f.write('\n')
 print(json.dumps({'status':'passed','receipt':str(receipt),'sha256':sha(receipt),'guards':reports},sort_keys=True))
if __name__=='__main__': main()
