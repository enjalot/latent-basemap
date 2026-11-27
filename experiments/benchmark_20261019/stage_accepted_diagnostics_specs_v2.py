#!/usr/bin/env python3
"""Stage registered diagnostic specs from exact accepted 2M fit/coordinate evidence.

Metadata only: hashes receipts, manifests and accepted summaries, and writes
fresh input/job specs. It never opens score arrays, source vectors or tests.
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
REPO = Path('/home/enjalot/code/latent-basemap')
IMPLEMENTATION = REPO / 'experiments/benchmark_20261019/registered_diagnostics_v3.py'
REGISTRATION = ROOT / 'registrations/diagnostics-v1.json'
TARGETS = [('monet-dino-pca768', 'N2'), ('monet-dino-pca768', 'U2-n60'),
           ('jina-multilingual', 'U2-d')]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def bind(path):
    p=Path(path).resolve()
    return {'path':str(p),'sha256':sha(p)}

def write_new(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

def stage(board_path,out_dir):
    board=json.loads(Path(board_path).read_text())
    reg=json.loads(REGISTRATION.read_text())
    by={(x.get('dataset'),x.get('size'),x.get('method')):x for x in board['cells']}
    specs=[]
    for ds,method in TARGETS:
        cell=by[(ds,2_000_000,method)]
        coord_path=cell.get('coordinate_review') or cell.get('dev_coordinate_review')
        if not coord_path: raise ValueError(f'missing accepted coordinate review for {ds}/{method}')
        cr=json.loads(Path(coord_path).read_text())
        if cr.get('status')!='passed' or cr.get('failures'): raise ValueError('coordinate review not passed')
        panels=cr.get('panels',[])
        if len(panels)!=6: raise ValueError(f'expected six reviewed public panels: {ds}/{method}')
        panel=panels[0]
        if panel.get('role_manifest') is None or panel.get('fit') is None: raise ValueError('review panel missing manifest/fit binding')
        manifest_ref=panel['role_manifest']; fit_ref=panel['fit']; projection_ref=panel.get('projection')
        manifest_path=Path(manifest_ref['path']).resolve(); manifest=json.loads(manifest_path.read_text())
        fit_path=Path(fit_ref['path']).resolve(); fit=json.loads(fit_path.read_text())
        fitreview_path=Path(cell['fit_review']).resolve(); fitreview=json.loads(fitreview_path.read_text())
        audit_ref=fitreview.get('role_audit')
        if not isinstance(audit_ref,dict): raise ValueError('fit review lacks exact role audit binding')
        if fitreview.get('status')!='passed' or fitreview.get('failures'): raise ValueError('fit review not passed')
        proj=None
        if projection_ref:
            projection_path=Path(projection_ref['path']).resolve(); proj=json.loads(projection_path.read_text())
            if proj.get('status')!='complete': raise ValueError('projection receipt not complete')
        dim=2; train_role='train_2m'; projected_role='proj_4m'
        coords={}
        role_config=[('dev_queries','dev_queries'),(train_role,'train'),('ref_heldout','ref_heldout'),(projected_role,'projection')]
        for role,fitrole in role_config:
            if role not in manifest.get('role_arrays',{}) or role not in manifest.get('role_id_arrays',{}):
                raise ValueError(f'manifest missing registered role {role}')
            selectors=manifest['role_arrays'][role]; ids=manifest['role_id_arrays'][role]
            parent=manifest_path.parent
            selectors=(parent/selectors).resolve() if not Path(selectors).is_absolute() else Path(selectors).resolve()
            ids=(parent/ids).resolve() if not Path(ids).is_absolute() else Path(ids).resolve()
            if role==train_role or proj is None:
                rec=fit.get('inference_roles',{}).get(fitrole,{}).get('coordinates') or fit.get('coordinates',{}).get(fitrole)
                receipt_kind='fit'
            else:
                rec=proj.get('projection_roles',{}).get(fitrole)
                receipt_kind='projection'
            if not isinstance(rec,dict): raise ValueError(f'missing coordinate receipt for {ds}/{method}/{role}')
            coords[role]={'path':str(Path(rec['path']).resolve()),'sha256':rec['sha256'],
                          'receipt':receipt_kind,'receipt_role':fitrole,
                          'selector_path':str(selectors),'selector_sha256':manifest['role_array_sha256'][role],
                          'ids_path':str(ids),'ids_sha256':manifest['role_id_sha256'][role]}
        base={'schema':'benchmark-registered-diagnostics-input-v3','claim_scope':'registered 2M development geometry and coordinate-collapse diagnostics; descriptive only',
              'dataset_id':ds,'method':method,'training_rows':2_000_000,'map_dimensions':dim,
              'role_manifest_id':manifest['manifest_id'],'role_manifest':bind(manifest_path),
              'role_audit':{'path':str(Path(audit_ref['path']).resolve()),'sha256':audit_ref['sha256']},
              'fit_receipt':bind(fit_path),'fit_review':bind(fitreview_path),
              'coordinate_review':bind(coord_path),'implementation':bind(IMPLEMENTATION),
              'diagnostics_registration':bind(REGISTRATION),
              'source_metric':('cosine' if str(manifest['source']['metric']).lower().startswith('cosine')
                               else str(manifest['source']['metric']).lower()),
              'geometry':{'query_role':'dev_queries','reference_role':'dev_queries'},'coordinates':coords,
              'collapse_panels':[{'name':'ref-train-2m','roles':['train_2m']},
                                  {'name':'ref_heldout_1000000','roles':['ref_heldout']},
                                  {'name':'train_union_proj_3x','roles':['train_2m','proj_4m']}],
              'output':str((ROOT/'diagnostics-v3'/ds/'2m'/method/'dev-geometry-collapse-v1.json').resolve()),
              'source_artifact_path':str((ROOT/'diagnostics-v3'/ds/'2m'/method/'dev_queries.source-v1.npy').resolve())}
        if proj:
            base['projection_receipt']=bind(projection_path)
        if Path(base['output']).exists() or Path(base['source_artifact_path']).exists():
            raise FileExistsError(f'output already exists: {ds}/{method}')
        safe=f'{ds}-{method}'.replace('/','-')
        input_path=Path(out_dir)/f'{safe}.input.json'
        write_new(input_path,base)
        specs.append({'dataset':ds,'method':method,'input_spec':bind(input_path),
                      'output':base['output'],'source_artifact':base['source_artifact_path']})
    return specs

def main():
    p=argparse.ArgumentParser();p.add_argument('--reviews',required=True);p.add_argument('--out-dir',required=True);p.add_argument('--inventory',required=True);a=p.parse_args()
    inv={'schema':'registered-diagnostics-input-staging-inventory-v1','status':'complete','failures':[],
         'reviews_snapshot':bind(a.reviews),'producer':bind(__file__),'cells':stage(a.reviews,a.out_dir)}
    write_new(a.inventory,inv);print(json.dumps(inv,indent=2))
if __name__=='__main__':main()
