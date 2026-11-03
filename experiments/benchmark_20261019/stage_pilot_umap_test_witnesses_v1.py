"""Stage exact scalar-witness jobs for the 18 admitted pilot UMAP test scores."""
from __future__ import annotations
import copy,hashlib,json
from pathlib import Path

R=Path('/data2/latent-basemap-research/benchmark-20261019')
TEMPLATE=R/'jobs/specs/minilm-wikipedia-en-rowwise512k-U2-d-test-ref-train-512k-scalar-witness-v3.job.json'
DATASETS=('jina-multilingual','monet-dino-full','monet-dino-pca768')
METHODS=('U2-d','U2-n60')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,obj):
 p=Path(p)
 if p.exists():raise FileExistsError(p)
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def arg(a,flag):return a[a.index(flag)+1]
def main():
 template=json.loads(TEMPLATE.read_text()); entries=[]; by_method=[]
 for ds in DATASETS:
  for method in METHODS:
   pubpath=R/f'test-gates/{ds}-rowwise512k-{method}-score-v2/publication.json'
   pub=json.loads(pubpath.read_text()); gate_rec=pub['gate']; gate=Path(gate_rec['path'])
   if sha(gate)!=gate_rec['sha256']:raise ValueError(f'gate hash mismatch {gate}')
   specdir=R/f'jobs/specs/{ds}-rowwise512k-{method}-test-witness-v1'
   if specdir.exists():raise FileExistsError(specdir)
   specdir.mkdir(parents=True)
   local=[]
   for score_rec in pub['jobs']:
    score_path=Path(score_rec['path'])
    if sha(score_path)!=score_rec['sha256']:raise ValueError(f'score spec hash mismatch {score_path}')
    score=json.loads(score_path.read_text()); argv=score['argv']; config=json.loads(arg(argv,'--config'))
    panel=config['reference_panel']; summary=Path(score['expected_outputs'][0])
    out=R/f'reports/score-reviews/pilot-umap-sealed-witness-v1/{ds}/{method}/{panel}.json'
    wid=f'{ds}-512k-{method}-test-{panel}-scalar-witness-v1'
    w=copy.deepcopy(template); wa=list(w['argv'])
    mapping={'--summary':str(summary),'--query-map':arg(argv,'--query-map'),'--reference-map':arg(argv,'--reference-map'),
      '--query-ids':arg(argv,'--query-ids'),'--reference-ids':arg(argv,'--reference-ids'),'--truth-dir':arg(argv,'--truth-dir'),'--out':str(out)}
    for flag,value in mapping.items():wa[wa.index(flag)+1]=value
    w.update({'id':wid,'argv':wa,'expected_outputs':[str(out)],'threads':1,'memory_gib':2,'disk_gib':0.25,'seconds':600,'gpu':False,'is_fit':False})
    wp=specdir/f'{wid}.job.json';dump(wp,w)
    entry={'dataset_id':ds,'method':method,'query_role':'test_queries','reference_panel':panel,
      'score_job_id':score['id'],'score_spec':str(score_path),'score_spec_sha256':sha(score_path),
      'score_summary':str(summary),'truth_dir':arg(argv,'--truth-dir'),'gate_path':str(gate),'gate_sha256':sha(gate),
      'witness_job_id':wid,'witness_spec':str(wp),'witness_spec_sha256':sha(wp),'witness_output':str(out),
      'status':'awaiting_score_output'}
    entries.append(entry);local.append(entry)
   by_method.append({'dataset':ds,'method':method,'publication':{'path':str(pubpath),'sha256':sha(pubpath)},'entries':local})
 inv=R/'reports/score-reviews/pilot-umap-sealed-witness-inventory-v1.json'
 dump(inv,{'schema':'benchmark-scalar-witness-inventory-v1','status':'staged_after_score_publication','entries':entries,
   'implementation':{'path':'experiments/benchmark_20261019/exact_map_rank_witness.py','sha256':sha(Path('experiments/benchmark_20261019/exact_map_rank_witness.py'))},'publications':by_method})
 print(json.dumps({'path':str(inv),'sha256':sha(inv),'entries':len(entries)},indent=2))
if __name__=='__main__':main()
