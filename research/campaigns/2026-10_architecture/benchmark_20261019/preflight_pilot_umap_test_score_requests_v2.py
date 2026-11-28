"""Run actual metrics CLI preflight through the sealed-gate boundary only."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

ROOT=Path('/data2/latent-basemap-research/benchmark-20261019')
class GateBoundaryReached(Exception): pass

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    index_path=ROOT/'reports/score-reviews/pilot-umap-sealed-score-request-inventory-v2.json'
    index=json.loads(index_path.read_text()); entries=[]
    import experiments.benchmark_20261019.metrics as metrics
    import experiments.benchmark_20261019.test_gate as gate
    def stop(*args,**kwargs): raise GateBoundaryReached()
    gate.require_test_gate=stop
    for item in index['staged']:
        request=json.loads(Path(item['request']['path']).read_text())
        assert sha(item['request']['path'])==item['request']['sha256']
        assert request['execution_authorized'] is False
        for draft_name in request['spec_drafts']:
            p=ROOT/'jobs/drafts'/f'{draft_name}.json'; draft=json.loads(p.read_text()); argv=draft['argv']
            assert argv[:3]==['/home/enjalot/code/latent-basemap/.venv/bin/python','-m','experiments.benchmark_20261019.metrics']
            role_positions=[i for i,x in enumerate(argv) if x=='--reference-source-role']
            roles=[argv[i+1] for i in role_positions]
            assert len(set(roles))==len(roles), (draft_name,roles)
            assert all(i+1<len(argv) and not argv[i+1].startswith('--') for i in role_positions)
            sys.argv=['metrics',*argv[3:]]
            try:
                metrics._cli()
            except GateBoundaryReached:
                pass
            else:
                raise AssertionError(f'{draft_name}: consumer did not reach test-gate boundary')
            panel=json.loads(argv[argv.index('--config')+1])['reference_panel']
            assert draft['scheduler_template']['expected_output'].endswith('/summary.json')
            assert not Path(argv[argv.index('--out')+1]).exists()
            entries.append({'id':draft['id'],'sha256':sha(p),'panel':panel,'argv_pairs':(len(argv)-3)//2,'reference_roles':roles,'consumer_preflight':'passed_before_gate_and_before_source_read'})
    out=ROOT/'reports/score-reviews/pilot-umap-sealed-score-request-consumer-preflight-v2.json'
    if out.exists(): raise FileExistsError(out)
    out.write_text(json.dumps({'schema':'pilot-umap-sealed-score-request-consumer-preflight-v2','request_inventory':{'path':str(index_path),'sha256':sha(index_path)},'count':len(entries),'entries':entries},indent=2,sort_keys=True)+'\n')
    print(json.dumps({'path':str(out),'sha256':sha(out),'count':len(entries)},indent=2))
    return 0
if __name__=='__main__': raise SystemExit(main())
