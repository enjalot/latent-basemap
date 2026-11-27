"""Stage, without reading scores, exact witnesses for Jina U2-d 2M sealed scores."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

R = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
PUB = R/'test-gates/jina-multilingual-rowwise2m-U2-d-score-publication-v1/publication.json'
OUT = R/'jobs/specs/jina-multilingual-rowwise2m-U2-d-sealed-witnesses-v1'
INV = R/'reports/score-reviews/jina-multilingual-rowwise2m-U2-d-sealed-witness-inventory-v1.json'
WITNESS = REPO/'experiments/benchmark_20261019/exact_map_rank_witness.py'

def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()
def dump_new(p: Path, x: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f: json.dump(x,f,indent=2,sort_keys=True); f.write('\n')
def flag(argv, name):
    ix=argv.index('--'+name)
    if ix+1>=len(argv): raise ValueError(f'missing value for --{name}')
    return argv[ix+1]

def main():
    if OUT.exists() or INV.exists(): raise FileExistsError('fresh witness output/inventory path exists')
    publication=json.loads(PUB.read_text())
    if publication.get('status')!='published' or publication.get('test_scores_computed') is not False:
        raise ValueError('score publication is not the expected sealed publication')
    gate=publication['gate']; gate_path=Path(gate['path'])
    if sha(gate_path)!=gate['sha256']: raise ValueError('published gate hash mismatch')
    jobs=[]; outputs=[]
    for item in publication['jobs']:
        sp=Path(item['path'])
        if sha(sp)!=item['sha256']: raise ValueError(f'published score spec hash mismatch {sp}')
        ss=json.loads(sp.read_text()); argv=ss['argv']
        config=json.loads(flag(argv,'config'))
        if (config.get('dataset_id'),config.get('method'),config.get('training_rows'),config.get('query_role')) != ('jina-multilingual','U2-d',2_000_000,'test_queries'):
            raise ValueError(f'unexpected published score identity {sp}')
        panel=config['reference_panel']
        if panel not in {'ref_train_2m','ref_heldout_1000000','train_union_proj_3x_2m'}: raise ValueError(panel)
        expected=ss.get('expected_outputs',[])
        if len(expected)!=1 or not expected[0].endswith('/summary.json'): raise ValueError(f'invalid summary output in {sp}')
        summary=Path(expected[0]); score_id=ss['id']; score_rc=R/'jobs'/score_id/'receipt.json'
        if not score_rc.is_file() or not summary.is_file(): raise FileNotFoundError(f'score receipt/summary missing: {score_id}')
        receipt=json.loads(score_rc.read_text())
        if receipt.get('id')!=score_id or receipt.get('status')!='complete' or receipt.get('returncode')!=0 or str(summary) not in receipt.get('expected_outputs',[]):
            raise ValueError(f'score is not an exact successful dependency: {score_id}')
        witness_id=score_id+'-scalar-witness-v1'
        output=R/'reports/score-reviews/jina-multilingual-rowwise2m-U2-d-sealed-witnesses-v1'/f'{panel}.json'
        if output in outputs or output.exists(): raise ValueError(f'witness output collision/existing output: {output}')
        outputs.append(output)
        wspec=OUT/f'{witness_id}.job.json'
        witness={'id':witness_id,'argv':[str(REPO/'.venv/bin/python'),'-m','experiments.benchmark_20261019.exact_map_rank_witness',
          '--summary',str(summary),'--query-map',flag(argv,'query-map'),'--reference-map',flag(argv,'reference-map'),
          '--query-ids',flag(argv,'query-ids'),'--reference-ids',flag(argv,'reference-ids'),
          '--truth-dir',flag(argv,'truth-dir'),'--out',str(output)],
          'threads':1,'memory_gib':2,'disk_gib':0.25,'seconds':600,'gpu':False,'is_fit':False,
          'expected_outputs':[str(output)]}
        dump_new(wspec,witness)
        jobs.append({'dataset_id':'jina-multilingual','method':'U2-d','training_rows':2_000_000,
          'query_role':'test_queries','reference_panel':panel,
          'score_publication':{'path':str(PUB),'sha256':sha(PUB)},'score_gate':{'path':str(gate_path),'sha256':gate['sha256']},
          'score_spec':{'path':str(sp),'sha256':item['sha256'],'id':score_id},
          'score_receipt':{'path':str(score_rc),'sha256':sha(score_rc)},
          'score_summary':{'path':str(summary),'sha256':sha(summary)},
          'witness_spec':{'path':str(wspec),'sha256':sha(wspec),'id':witness_id},'witness_output':str(output)})
    if len(jobs)!=3 or len({j['reference_panel'] for j in jobs})!=3: raise ValueError('expected exact three sealed panels')
    dump_new(INV,{'schema':'benchmark-jina-multilingual-2m-U2-d-sealed-scalar-witness-inventory-v1',
      'status':'staged_pending_manager_admission','runner':{'path':str(Path(__file__).resolve()),'sha256':sha(Path(__file__).resolve())},
      'score_publication':{'path':str(PUB),'sha256':sha(PUB)},
      'witness_implementation':{'path':str(WITNESS),'sha256':sha(WITNESS)},'jobs':jobs})
    print(json.dumps({'inventory':str(INV),'sha256':sha(INV),'jobs':len(jobs),'output_paths':[str(p) for p in outputs]},indent=2))
if __name__=='__main__': main()
