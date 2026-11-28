"""Create exact scalar-witness job specs from published MiniMix UMAP test-score jobs.
This only reads metadata/specs; witnesses are run separately after scores finish.
"""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
R=Path('/data2/latent-basemap-research/benchmark-20261019')
TEMPLATE=R/'jobs/specs/minilm-wikipedia-en-rowwise512k-U2-d-test-ref-train-512k-scalar-witness-v3.job.json'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):
 p=Path(p)
 if p.exists(): raise FileExistsError(p)
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def arg(argv,flag):return argv[argv.index(flag)+1]
def main():
 template=json.loads(TEMPLATE.read_text()); entries=[]
 for method in ('U2-d','U2-n60'):
  publication=R/f'test-gates/minilm-mix-v5-512k-{method}-score-v3/publication.json'
  pub=json.loads(publication.read_text()); gate_rec=pub['gate']; gate=Path(gate_rec['path'])
  if sha(gate)!=gate_rec['sha256']:raise ValueError('gate digest mismatch')
  outdir=R/f'jobs/specs/minilm-mix-512k-{method}-test-witness-v2'; outdir.mkdir(parents=True,exist_ok=False)
  for item in pub['jobs']:
   score_path=Path(item['path'])
   if sha(score_path)!=item['sha256']:raise ValueError(f'score spec hash mismatch: {score_path}')
   score=json.loads(score_path.read_text()); argv=score['argv']; jid=score['id']
   panel=jid.split('-test-',1)[1].removesuffix('-v1')
   out=R/f'reports/score-reviews/minilm-mix-512k-{method}-test-witness-v2/{panel}.json'
   wid=f'minilm-mix-512k-{method}-test-{panel}-scalar-witness-v2'
   w=copy.deepcopy(template); wa=list(w['argv'])
   mapping={'--summary':str(Path(score['expected_outputs'][0])),'--query-map':arg(argv,'--query-map'),'--reference-map':arg(argv,'--reference-map'),'--query-ids':arg(argv,'--query-ids'),'--reference-ids':arg(argv,'--reference-ids'),'--truth-dir':arg(argv,'--truth-dir'),'--out':str(out)}
   for flag,value in mapping.items():wa[wa.index(flag)+1]=value
   w.update({'id':wid,'argv':wa,'expected_outputs':[str(out)],'threads':1,'memory_gib':2,'disk_gib':0.25,'seconds':600})
   spec=outdir/f'{wid}.job.json';dump(spec,w)
   entries.append({'dataset_id':'minilm-mix','method':method,'score_job_id':jid,'score_spec':str(score_path),'score_spec_sha256':sha(score_path),'score_summary':str(Path(score['expected_outputs'][0])),'query_role':'test_queries','reference_panel':panel,'truth_dir':arg(argv,'--truth-dir'),'witness_job_id':wid,'witness_spec':str(spec),'witness_spec_sha256':sha(spec),'witness_output':str(out),'gate_path':str(gate),'gate_sha256':sha(gate)})
 inv=R/'reports/score-reviews/minilm-mix-umap-test-witness-inventory-v2.json';dump(inv,{'schema':'benchmark-scalar-witness-inventory-v1','status':'staged_after_score_publication','dataset_id':'minilm-mix','entries':entries,'implementation':{'path':'experiments/benchmark_20261019/exact_map_rank_witness.py','sha256':sha(Path('experiments/benchmark_20261019/exact_map_rank_witness.py'))}})
 print(inv,sha(inv))
 for e in entries:print(e['witness_spec'],e['witness_spec_sha256'],e['score_summary'])
if __name__=='__main__':main()
