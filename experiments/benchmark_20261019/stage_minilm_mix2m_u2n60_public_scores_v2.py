"""Stage public score inputs for the accepted MiniLM mix 2M U2-n60 projection.

Only saved public map coordinates, audited selectors/IDs, and the registered
public density truths are read. No source vectors or test-role values are read.
"""
from __future__ import annotations

import copy, hashlib, json
from pathlib import Path
import numpy as np

from .score_job_specs import set_source_selectors
from .truth import array_sha256

R=Path('/data2/latent-basemap-research/benchmark-20261019')
MANIFEST=R/'datasets/minilm-mix/roles-v5/manifest.json'
AUDIT=R/'reports/minilm-mix-role-independent-audit-v5d.json'
FIT=R/'matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/2m/U2-n60-ilp64-v1/receipt.json'
PROJECTION=R/'matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/2m/U2-n60-ilp64-v1/projection-only-public-v2/receipt.json'
FIT_REVIEW=R/'reports/minilm-mix-rowwise2m-U2-n60-manager-fit-review-v1.json'
TRUTH_DEV=R/'truth-2m-public-v2/data-roles/minilm-mix/dev/minilm-mix'
TRUTH_FITTED=R/'truth-2m-public-v2/data-roles/minilm-mix/fitted-prefix4096/minilm-mix'
INPUTS=R/'scores-rowwise-v9/inputs/minilm-mix/U2-n60-public-v2/2m'
SCORE_SPECS=R/'jobs/specs/minilm-mix-rowwise2m-U2-n60-public-v2'
WITNESS_SPECS=R/'jobs/specs/minilm-mix-rowwise2m-U2-n60-public-v2-witnesses'
SCORE_ROOT=R/'scores-rowwise-v9/minilm-mix/2m/U2-n60-public-v2'
WITNESS_ROOT=R/'reports/score-reviews/minilm-mix-rowwise2m-U2-n60-public-witnesses-v2'
INVENTORY=R/'reports/score-reviews/minilm-mix-rowwise2m-U2-n60-public-score-job-inventory-v2.json'
WITNESS_INVENTORY=R/'reports/score-reviews/minilm-mix-rowwise2m-U2-n60-public-witness-inventory-v2.json'
STAGE_RECEIPT=R/'reports/score-reviews/minilm-mix-rowwise2m-U2-n60-public-staging-v2.json'
TRAINING_ROWS=2_000_000; DIMENSION=2; METHOD='U2-n60'; MID='59dbe0122f60b0f7caef1b21198eb94359b954cb02a24bab5827e62faf16b5a4'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(path,obj):
 if path.exists():raise FileExistsError(path)
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
def rolefile(m,key,role):
 p=Path(m[key][role]);return (p if p.is_absolute() else MANIFEST.parent/p).resolve()

def expected_outputs():
 paths=[INPUTS/'input-derivation-receipt.json']
 for qrole in ('dev_queries','fitted_train_prefix4096'):
  paths.extend((INPUTS/'queries'/f'{qrole}.coordinates.f32.npy',INPUTS/'queries'/f'{qrole}.ids.i64.npy'))
 for panel in ('ref_train_2m','ref_heldout_1000000','train_union_proj_3x_2m'):
  paths.extend((INPUTS/panel/'reference.coordinates.f32.npy',INPUTS/panel/'reference.ids.i64.npy'))
 for qrole in ('dev_queries','fitted_train_prefix4096'):
  for panel in ('ref_train_2m','ref_heldout_1000000','train_union_proj_3x_2m'):
   paths.append(SCORE_SPECS/f'minilm-mix-rowwise2m-U2-n60-{qrole}-{panel}-score-v2.job.json')
   paths.append(WITNESS_SPECS/f'minilm-mix-rowwise2m-U2-n60-{qrole}-{panel}-scalar-witness-v2.job.json')
 paths.extend((INVENTORY,WITNESS_INVENTORY,STAGE_RECEIPT))
 if len(paths)!=len(set(paths)): raise ValueError('declared output paths are not unique')
 return paths

def main():
 for p in (MANIFEST,AUDIT,FIT,PROJECTION,FIT_REVIEW):
  if not p.is_file():raise FileNotFoundError(p)
 manifest,audit,fit,proj,review=[json.loads(p.read_text()) for p in (MANIFEST,AUDIT,FIT,PROJECTION,FIT_REVIEW)]
 if sha(MANIFEST)!='f63adbfde32217cb3ae0224dc64d79680c30ccff6d27a2f039befe48170f41fd' or manifest['manifest_id']!=MID or manifest['dataset_id']!='minilm-mix':raise ValueError('Mini v5 role manifest identity mismatch')
 if audit.get('status')!='passed' or audit.get('failures') or audit.get('manifest_sha256')!=sha(MANIFEST):raise ValueError('MiniMix derivative role audit is not passed/bound')
 if fit.get('status')!='complete' or fit.get('method')!=METHOD or int(fit.get('training_size',-1))!=TRAINING_ROWS or fit.get('role_manifest_id')!=MID or fit.get('role_manifest_sha256')!=sha(MANIFEST):raise ValueError('fit receipt mismatch')
 if review.get('status')!='passed' or review.get('failures') or review.get('method')!=METHOD or review.get('fit_receipt',{}).get('sha256')!=sha(FIT):raise ValueError('fit review mismatch')
 if proj.get('status')!='complete' or proj.get('projection_only') is not True or proj.get('method')!=METHOD or proj.get('fit_receipt_sha256')!=sha(FIT) or proj.get('role_manifest_id')!=MID:raise ValueError('projection receipt mismatch')
 for p in (INPUTS,SCORE_SPECS,WITNESS_SPECS,SCORE_ROOT,WITNESS_ROOT,INVENTORY,WITNESS_INVENTORY,STAGE_RECEIPT):
  if p.exists():raise FileExistsError(p)
 coords={'train_2m':Path(fit['coordinates']['train']['path']).resolve(),
  'dev_queries':Path(proj['projection_roles']['dev_queries']['path']).resolve(),
  'ref_heldout':Path(proj['projection_roles']['ref_heldout']['path']).resolve(),
  'proj_4m':Path(proj['projection_roles']['projection']['path']).resolve()}
 role_alias={'train_2m':'train','dev_queries':'dev_queries','ref_heldout':'ref_heldout','proj_4m':'projection'}
 selectors={}; ids={}
 for role,path in coords.items():
  c=np.load(path,mmap_mode='r',allow_pickle=False); alias=role_alias[role]
  record=fit['coordinates']['train'] if role=='train_2m' else proj['projection_roles'][alias]
  if c.dtype!=np.float32 or c.shape!=(int(manifest['role_sizes'][role]),DIMENSION) or not np.isfinite(c).all() or sha(path)!=record['sha256']:raise ValueError(f'coordinate mismatch {role}')
  sp=rolefile(manifest,'role_arrays',role);ip=rolefile(manifest,'role_id_arrays',role)
  if sha(sp)!=manifest['role_array_sha256'][role] or sha(ip)!=manifest['role_id_sha256'][role]:raise ValueError(f'role binding mismatch {role}')
  arr=np.load(ip,mmap_mode='r',allow_pickle=False)
  if len(arr)!=manifest['role_sizes'][role]:raise ValueError(f'IDs length mismatch {role}')
  selectors[role]=sp;ids[role]=(ip,arr)
 INPUTS.mkdir(parents=True); qdir=INPUTS/'queries';qdir.mkdir();queries={}
 for qrole,src in [('dev_queries','dev_queries'),('fitted_train_prefix4096','train_2m')]:
  arr=np.load(coords[src],mmap_mode='r',allow_pickle=False);count=len(arr) if qrole=='dev_queries' else 4096
  ip,iarr=ids[src];cp=qdir/f'{qrole}.coordinates.f32.npy';qi=qdir/f'{qrole}.ids.i64.npy'
  np.save(cp,np.asarray(arr[:count],dtype=np.float32),allow_pickle=False);np.save(qi,np.asarray(iarr[:count],dtype=np.int64),allow_pickle=False)
  queries[qrole]={'source_role':src,'prefix_rows':4096 if qrole.startswith('fitted') else None,'coordinates':{'path':str(cp),'sha256':sha(cp)},'ids':{'path':str(qi),'sha256':sha(qi)},'source_coordinates':{'path':str(coords[src]),'sha256':sha(coords[src])},'source_ids':{'path':str(ip),'sha256':manifest['role_id_sha256'][src]},'selector':{'path':str(selectors[src]),'sha256':manifest['role_array_sha256'][src]}}
 panel_roles={'ref_train_2m':['train_2m'],'ref_heldout_1000000':['ref_heldout'],'train_union_proj_3x_2m':['train_2m','proj_4m']};panels={}
 for panel,rlist in panel_roles.items():
  pd=INPUTS/panel;pd.mkdir();cs=[];ii=[]
  for role in rlist:cs.append(np.asarray(np.load(coords[role],mmap_mode='r',allow_pickle=False)));ii.append(np.asarray(ids[role][1],dtype=np.int64))
  c=np.concatenate(cs).astype(np.float32,copy=False);i=np.concatenate(ii)
  if len(np.unique(i))!=len(i):raise ValueError(f'duplicate IDs in {panel}')
  cp=pd/'reference.coordinates.f32.npy';ip=pd/'reference.ids.i64.npy';np.save(cp,c,allow_pickle=False);np.save(ip,i,allow_pickle=False)
  panels[panel]={'roles':rlist,'rows':len(i),'coordinates':{'path':str(cp),'sha256':sha(cp)},'ids':{'path':str(ip),'sha256':sha(ip)}}
 input_receipt={'schema':'benchmark-minilm-mix-public-score-inputs-v2','status':'complete','dataset_id':'minilm-mix','method':METHOD,'training_rows':TRAINING_ROWS,'dimension':DIMENSION,'role_manifest':{'path':str(MANIFEST),'sha256':sha(MANIFEST),'manifest_id':MID},'role_audit':{'path':str(AUDIT),'sha256':sha(AUDIT)},'fit_receipt':{'path':str(FIT),'sha256':sha(FIT)},'fit_review':{'path':str(FIT_REVIEW),'sha256':sha(FIT_REVIEW)},'projection_receipt':{'path':str(PROJECTION),'sha256':sha(PROJECTION)},'queries':queries,'panels':panels,'test_values_opened':False}
 input_path=INPUTS/'input-derivation-receipt.json';dump(input_path,input_receipt);SCORE_SPECS.mkdir(parents=True);WITNESS_SPECS.mkdir(parents=True)
 entries=[];wentries=[]
 for qrole in ('dev_queries','fitted_train_prefix4096'):
  q=queries[qrole];tb=TRUTH_DEV if qrole=='dev_queries' else TRUTH_FITTED
  for panel in panel_roles:
   tname={'ref_train_2m':'ref-train-2m','ref_heldout_1000000':'ref-heldout','train_union_proj_3x_2m':'3x-train-2m'}[panel]
   td=tb/f"{'dev_queries' if qrole=='dev_queries' else 'train_512k'}__{tname}"
   if not (td/'truth.json').is_file():raise FileNotFoundError(td/'truth.json')
   template=json.loads((R/'jobs/specs/minilm-wikipedia-en-rowwise2m-N2-public-v2'/f'minilm-wikipedia-en-rowwise2m-N2-{qrole}-{panel}-score-v2.job.json').read_text())
   jid=f'minilm-mix-rowwise2m-U2-n60-{qrole}-{panel}-score-v2';out=SCORE_ROOT/qrole/panel;summary=out/'summary.json';ref=panels[panel];argv=list(template['argv'])
   repl={'--query-map':q['coordinates']['path'],'--reference-map':ref['coordinates']['path'],'--query-ids':q['ids']['path'],'--reference-ids':ref['ids']['path'],'--truth-dir':str(td),'--out':str(out),'--query-identity':array_sha256(np.asarray(np.load(q['ids']['path'],allow_pickle=False),dtype=np.int64)),'--reference-identity':array_sha256(np.asarray(np.load(ref['ids']['path'],allow_pickle=False),dtype=np.int64)),'--role-manifest':str(MANIFEST)}
   for flag,value in repl.items():argv[argv.index(flag)+1]=value
   cfg=json.loads(argv[argv.index('--config')+1]);cfg.update({'dataset_id':'minilm-mix','method':METHOD,'dimension':DIMENSION,'query_role':qrole,'reference_panel':panel,'fit_receipt':str(FIT),'fit_receipt_sha256':sha(FIT),'fit_complete_receipt':str(FIT),'fit_complete_receipt_sha256':sha(FIT),'fit_review_receipt':str(FIT_REVIEW),'fit_review_sha256':sha(FIT_REVIEW),'projection_receipt':str(PROJECTION),'projection_receipt_sha256':sha(PROJECTION),'coordinate_sha256':{'query':q['coordinates']['sha256'],'reference':ref['coordinates']['sha256'],'train':sha(coords['train_2m'])},'role_manifest_id':MID,'role_manifest_sha256':sha(MANIFEST),'training_rows':TRAINING_ROWS,'truth_receipt_sha256':sha(tb/'density_truth_receipt.json'),'truth_pair_receipt_sha256':sha(tb/'density_truth_receipt.json'),'truth_metadata_sha256':sha(td/'truth.json')})
   argv[argv.index('--config')+1]=json.dumps(cfg,sort_keys=True,separators=(',',':'));argv[argv.index('--code-id')+1]='rowwise-v5-minilm-mix-U2-n60-metrics-v2';argv=set_source_selectors(argv,panel=panel,query_role=qrole,query_prefix_rows=4096 if qrole.startswith('fitted') else None)
   spec=copy.deepcopy(template);spec.update({'id':jid,'argv':argv,'expected_outputs':[str(summary)]});sp=SCORE_SPECS/f'{jid}.job.json';dump(sp,spec)
   entries.append({'dataset_id':'minilm-mix','id':jid,'spec_path':str(sp),'spec_sha256':sha(sp),'output':str(summary),'query_role':qrole,'reference_panel':panel,'truth_manifest_sha256':sha(td/'truth.json')})
   wtemplate=json.loads((R/'jobs/specs/minilm-wikipedia-en-rowwise2m-N2-witnesses-v1'/f'minilm-wikipedia-en-rowwise2m-N2-{qrole}-{panel}-scalar-witness-v1.job.json').read_text());wid=f'minilm-mix-rowwise2m-U2-n60-{qrole}-{panel}-scalar-witness-v2';wo=WITNESS_ROOT/f'{wid}.json';wargv=list(wtemplate['argv'])
   for flag,value in {'--summary':str(summary),'--query-map':q['coordinates']['path'],'--reference-map':ref['coordinates']['path'],'--query-ids':q['ids']['path'],'--reference-ids':ref['ids']['path'],'--truth-dir':str(td),'--out':str(wo)}.items():wargv[wargv.index(flag)+1]=value
   ws=copy.deepcopy(wtemplate);ws.update({'id':wid,'argv':wargv,'expected_outputs':[str(wo)]});wp=WITNESS_SPECS/f'{wid}.job.json';dump(wp,ws);wentries.append({'id':wid,'spec_path':str(wp),'spec_sha256':sha(wp),'output':str(wo),'query_role':qrole,'reference_panel':panel,'score_job_id':jid,'score_summary':str(summary)})
 dump(INVENTORY,{'schema':'benchmark-public-score-job-inventory-v2','status':'staged_pending_manager_admission','dataset_id':'minilm-mix','method':METHOD,'training_rows':TRAINING_ROWS,'role_manifest':{'path':str(MANIFEST),'sha256':sha(MANIFEST),'manifest_id':MID},'role_audit':{'path':str(AUDIT),'sha256':sha(AUDIT)},'fit_receipt':{'path':str(FIT),'sha256':sha(FIT)},'fit_review':{'path':str(FIT_REVIEW),'sha256':sha(FIT_REVIEW)},'projection_receipt':{'path':str(PROJECTION),'sha256':sha(PROJECTION)},'input_receipt':{'path':str(input_path),'sha256':sha(input_path)},'entries':entries})
 dump(WITNESS_INVENTORY,{'schema':'benchmark-scalar-witness-inventory-v1','status':'staged_pending_score_admission','dataset_id':'minilm-mix','method':METHOD,'training_rows':TRAINING_ROWS,'implementation':{'path':str(Path(__file__).with_name('exact_map_rank_witness.py')),'sha256':sha(Path(__file__).with_name('exact_map_rank_witness.py'))},'entries':wentries})
 dump(STAGE_RECEIPT,{'schema':'minilm-mix-rowwise2m-U2-n60-public-score-staging-v2','status':'staged-awaiting-manager-admission','input_receipt':{'path':str(input_path),'sha256':sha(input_path)},'score_inventory':{'path':str(INVENTORY),'sha256':sha(INVENTORY)},'witness_inventory':{'path':str(WITNESS_INVENTORY),'sha256':sha(WITNESS_INVENTORY)}})
 print(json.dumps({'input':str(input_path),'input_sha256':sha(input_path),'score_inventory':str(INVENTORY),'score_inventory_sha256':sha(INVENTORY),'witness_inventory':str(WITNESS_INVENTORY),'witness_inventory_sha256':sha(WITNESS_INVENTORY),'stage_receipt':str(STAGE_RECEIPT),'stage_receipt_sha256':sha(STAGE_RECEIPT)},indent=2,sort_keys=True))

if __name__=='__main__':main()
