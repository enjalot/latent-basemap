"""Stage manager bundle-review specs for completed MiniMix UMAP test scores."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
INVENTORY = ROOT / 'reports/score-reviews/minilm-mix-umap-test-score-execution-inventory-v2.json'
ALLOWLIST = '61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()

def binding(path):
    p=Path(path).resolve()
    return {'path':str(p),'sha256':sha(p)}

def main():
    inventory=json.loads(INVENTORY.read_text())
    assert inventory['status']=='complete' and inventory['dataset_id']=='minilm-mix'
    assert len(inventory['entries'])==6 and set(inventory['methods'])=={'U2-d','U2-n60'}
    entries=[]
    for method in ('U2-d','U2-n60'):
        panels=[]
        for e in inventory['entries']:
            summary=Path(e['score']['summary_path']).resolve()
            if f'/{method}/' not in str(summary): continue
            sb=binding(summary); wb=binding(e['witness']['output_path'])
            assert sb['sha256']==e['score']['summary_sha256']
            assert wb['sha256']==e['witness']['output_sha256']
            arithmetic=ROOT/f'reports/score-reviews/minilm-mix-v5-{method}-test-panel-{len(panels)+1}-arithmetic-v1.json'
            panels.append({'summary':sb,'witness':wb,'arithmetic_output':str(arithmetic)})
        assert len(panels)==3
        output=ROOT/f'reports/score-reviews/minilm-mix-v5-{method}-test-bundle-review-v1.json'
        spec_path=ROOT/f'reports/score-reviews/minilm-mix-v5-{method}-test-bundle-review-v1.inputs.json'
        if output.exists() or spec_path.exists(): raise FileExistsError(spec_path)
        spec={'schema':'manager-score-bundle-input-v1','campaign_root':str(ROOT),
              'output':str(output),'reviewed_witness_implementation_sha256':[ALLOWLIST],
              'panels':panels}
        spec_path.write_text(json.dumps(spec,indent=2,sort_keys=True)+'\n')
        entries.append({'method':method,'bundle_input':binding(spec_path),
                        'output':str(output),'panel_count':len(panels)})
    report={'schema':'minilm-umap-test-bundle-review-stage-v1','status':'ready_for_root_review',
            'execution_inventory':binding(INVENTORY),'reviewed_witness_implementation_sha256':ALLOWLIST,
            'score_gate_publications':[
                binding(ROOT/'test-gates/minilm-mix-v5-512k-U2-d-score-v3/publication.json'),
                binding(ROOT/'test-gates/minilm-mix-v5-512k-U2-n60-score-v3/publication.json')],
            'entries':entries,
            'coordinate_provenance':'Each score gate publication input review binds the exact test coordinate receipt and files; no test query coordinates are re-derived here.'}
    out=ROOT/'reports/score-reviews/minilm-mix-umap-test-bundle-review-input-inventory-v1.json'
    if out.exists(): raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'inventory':str(out),'sha256':sha(out),'entries':entries},indent=2))
    return 0

if __name__=='__main__': raise SystemExit(main())
