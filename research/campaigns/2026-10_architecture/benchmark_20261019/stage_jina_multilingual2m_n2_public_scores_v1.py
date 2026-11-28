"""Stage exact public score/witness jobs for the accepted Jina multilingual 2M N2 fit.

Only accepted public coordinate artifacts, audited row selectors/IDs, and the
already-built shared 2M truth are read. Source vectors and sealed test roles are
never opened. All outputs are write-once and await manager admission.
"""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
import numpy as np
from .score_job_specs import set_source_selectors
from .truth import array_sha256

R=Path('/data2/latent-basemap-research/benchmark-20261019')
MANIFEST=R/'datasets/jina-multilingual/roles-rowwise-v3/manifest.json'
AUDIT=R/'reports/jina-multilingual-rowwise-role-independent-audit-v3.json'
FIT=R/'matrix-templates-v6/jina-multilingual-matrix-1bf1c2af3865/2m/N2/fit_receipt.json'

FIT_REVIEW=R/'reports/jina-multilingual-rowwise2m-N2-manager-fit-review-v1.json'
TRUTH_DEV=R/'truth-2m-public-v2/data-roles/jina-multilingual/dev/jina-multilingual'
TRUTH_FITTED=R/'truth-2m-public-v2/data-roles/jina-multilingual/fitted-prefix4096/jina-multilingual'
INPUTS=R/'scores-rowwise-v3/inputs/jina-multilingual/N2-v1/2m'
SCORE_SPECS=R/'jobs/specs/jina-multilingual-rowwise2m-N2-public-v1'
WITNESS_SPECS=R/'jobs/specs/jina-multilingual-rowwise2m-N2-public-v1-witnesses'
SCORE_ROOT=R/'scores-rowwise-v3/jina-multilingual/2m/N2-v1'
WITNESS_ROOT=R/'reports/score-reviews/jina-multilingual-rowwise2m-N2-public-witnesses-v1'
INVENTORY=R/'reports/score-reviews/jina-multilingual-rowwise2m-N2-public-score-job-inventory-v1.json'
WITNESS_INVENTORY=R/'reports/score-reviews/jina-multilingual-rowwise2m-N2-public-witness-inventory-v1.json'
STAGE_RECEIPT=R/'reports/score-reviews/jina-multilingual-rowwise2m-N2-public-staging-v1.json'
TRAINING_ROWS=2_000_000; DIMENSION=2; METHOD='N2'; MID='1bf1c2af3865169fd5060f6b13db8c3ac2df5aba8e5f2e4250fe5c1a601577c2'

def expected_outputs():
 paths=[INPUTS/'input-derivation-receipt.json']
 for qrole in ('dev_queries','fitted_train_prefix4096'):
  paths.extend((INPUTS/'queries'/f'{qrole}.coordinates.f32.npy',INPUTS/'queries'/f'{qrole}.ids.i64.npy'))
 for panel in ('ref_train_2m','ref_heldout_1000000','train_union_proj_3x_2m'):
  paths.extend((INPUTS/panel/'reference.coordinates.f32.npy',INPUTS/panel/'reference.ids.i64.npy'))
 for qrole in ('dev_queries','fitted_train_prefix4096'):
  for panel in ('ref_train_2m','ref_heldout_1000000','train_union_proj_3x_2m'):
   paths.append(SCORE_SPECS/f'jina-multilingual-rowwise2m-N2-{qrole}-{panel}-score-v1.job.json')
   paths.append(WITNESS_SPECS/f'jina-multilingual-rowwise2m-N2-{qrole}-{panel}-scalar-witness-v1.job.json')
 paths.extend((INVENTORY,WITNESS_INVENTORY,STAGE_RECEIPT))
 return paths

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
def main():
 for p in (MANIFEST,AUDIT,FIT,FIT_REVIEW):
  if not p.is_file():raise FileNotFoundError(p)
 manifest,audit,fit,review=[json.loads(p.read_text()) for p in (MANIFEST,AUDIT,FIT,FIT_REVIEW)]
 if sha(MANIFEST)!='51bf22c86c56f378c6d3e3b50825c81cff8a85186dc08118e11611185a6ad0d5' or manifest['manifest_id']!=MID or manifest['dataset_id']!='jina-multilingual':raise ValueError('manifest identity mismatch')
 if sha(AUDIT)!='10806a9e7c6d4afe5ab7a99cbe86ce5d4b26b1c2d81aab18ac6c3b6250255491':raise ValueError('role audit bytes differ from the accepted Jina multilingual rowwise-v3 audit')
 if audit.get('status')!='passed' or audit.get('failures') or audit.get('manifest_sha256')!=sha(MANIFEST):raise ValueError('role audit not passed/bound')
 if (fit.get('status')!='complete' or fit.get('binding',{}).get('role_manifest_id')!=MID
     or fit.get('binding',{}).get('role_manifest_sha256')!=sha(MANIFEST)
     or fit.get('binding',{}).get('dataset')!='jina-multilingual-rowwise-2m-1bf1c2af38-N2'
     or fit.get('binding',{}).get('dimension')!=DIMENSION
     or fit.get('binding',{}).get('train_rows')!=TRAINING_ROWS
     or fit.get('binding',{}).get('dataset')!='jina-multilingual-rowwise-2m-1bf1c2af38-N2'
     or fit.get('binding',{}).get('dimension')!=DIMENSION
     or not {'train','dev_queries','ref_heldout','projection'}.issubset(fit.get('inference_roles',{}))):raise ValueError('fit receipt mismatch')
 if review.get('status')!='passed' or review.get('failures') or review.get('fit_receipt')!={'path':str(FIT),'sha256':sha(FIT)}:raise ValueError('fit review mismatch')
 
 declared=expected_outputs()
 if len(declared)!=len(set(declared)):raise ValueError('declared outputs are not unique')
 if any(p.exists() for p in declared):raise FileExistsError('one or more declared outputs already exist')
 for p in (INPUTS,SCORE_SPECS,WITNESS_SPECS,SCORE_ROOT,WITNESS_ROOT,INVENTORY,WITNESS_INVENTORY,STAGE_RECEIPT):
  if p.exists():raise FileExistsError(p)
 # Load the role-order coordinates from the exact fit and insertion receipts.
 coords={role:Path(fit['inference_roles'][role]['coordinates']['path']).resolve() for role in ('train','dev_queries','ref_heldout','projection')}
 coords={'train_2m':coords['train'],'dev_queries':coords['dev_queries'],'ref_heldout':coords['ref_heldout'],'proj_4m':coords['projection']}
 roles={'train_2m':'train_2m','dev_queries':'dev_queries','ref_heldout':'ref_heldout','proj_4m':'proj_4m'}
 selectors={}; ids={}
 for role,path in coords.items():
  c=np.load(path,mmap_mode='r',allow_pickle=False)
  role=roles[role]
  record=fit['inference_roles'][{'train_2m':'train','dev_queries':'dev_queries','ref_heldout':'ref_heldout','proj_4m':'projection'}[role]]['coordinates']
  if c.dtype!=np.float32 or c.shape!=(int(manifest['role_sizes'][role]),DIMENSION) or not np.isfinite(c).all() or sha(path)!=record['sha256']:raise ValueError(f'coordinate mismatch {role}')
  sp=rolefile(manifest,'role_arrays',role);ip=rolefile(manifest,'role_id_arrays',role)
  if sha(sp)!=manifest['role_array_sha256'][role] or sha(ip)!=manifest['role_id_sha256'][role]:raise ValueError(f'role binding mismatch {role}')
  arr=np.load(ip,mmap_mode='r',allow_pickle=False)
  if len(arr)!=manifest['role_sizes'][role]:raise ValueError(f'IDs length mismatch {role}')
  selectors[role]=sp;ids[role]=(ip,arr)
 INPUTS.mkdir(parents=True); qdir=INPUTS/'queries';qdir.mkdir()
 queries={}
 for qrole,src in [('dev_queries','dev_queries'),('fitted_train_prefix4096','train_2m')]:
  arr=np.load(coords[src],mmap_mode='r',allow_pickle=False);count=len(arr) if qrole=='dev_queries' else 4096
  ip,iarr=ids[src]; cp=qdir/f'{qrole}.coordinates.f32.npy'; qi=qdir/f'{qrole}.ids.i64.npy'
  np.save(cp,np.asarray(arr[:count],dtype=np.float32),allow_pickle=False);np.save(qi,np.asarray(iarr[:count],dtype=np.int64),allow_pickle=False)
  queries[qrole]={'source_role':src,'prefix_rows':4096 if qrole.startswith('fitted') else None,'coordinates':{'path':str(cp),'sha256':sha(cp)},'ids':{'path':str(qi),'sha256':sha(qi)},'source_coordinates':{'path':str(coords[src]),'sha256':sha(coords[src])},'source_ids':{'path':str(ip),'sha256':manifest['role_id_sha256'][src]},'selector':{'path':str(selectors[src]),'sha256':manifest['role_array_sha256'][src]}}
 panel_roles={'ref_train_2m':['train_2m'],'ref_heldout_1000000':['ref_heldout'],'train_union_proj_3x_2m':['train_2m','proj_4m']}; panels={}
 INPUT_TEMPLATES=INPUTS
 for panel,rlist in panel_roles.items():
  pd=INPUTS/panel;pd.mkdir(); cs=[];ii=[]
  for role in rlist:cs.append(np.asarray(np.load(coords[role],mmap_mode='r',allow_pickle=False)));ii.append(np.asarray(ids[role][1],dtype=np.int64))
  c=np.concatenate(cs).astype(np.float32,copy=False);i=np.concatenate(ii)
  if len(np.unique(i))!=len(i):raise ValueError(f'duplicate IDs in {panel}')
  cp=pd/'reference.coordinates.f32.npy';ip=pd/'reference.ids.i64.npy';np.save(cp,c,allow_pickle=False);np.save(ip,i,allow_pickle=False)
  panels[panel]={'roles':rlist,'rows':len(i),'coordinates':{'path':str(cp),'sha256':sha(cp)},'ids':{'path':str(ip),'sha256':sha(ip)}}
 input_receipt={'schema':'benchmark-jina-multilingual-parametric-public-score-inputs-v1','status':'complete','dataset_id':'jina-multilingual','method':METHOD,'training_rows':TRAINING_ROWS,'dimension':DIMENSION,'role_manifest':{'path':str(MANIFEST),'sha256':sha(MANIFEST),'manifest_id':MID},'role_audit':{'path':str(AUDIT),'sha256':sha(AUDIT)},'fit_receipt':{'path':str(FIT),'sha256':sha(FIT)},'fit_review':{'path':str(FIT_REVIEW),'sha256':sha(FIT_REVIEW)},'queries':queries,'panels':panels,'test_values_opened':False}
 input_path=INPUTS/'input-derivation-receipt.json';dump(input_path,input_receipt);SCORE_SPECS.mkdir(parents=True);WITNESS_SPECS.mkdir(parents=True)
 entries=[];wentries=[]
 for qrole in ('dev_queries','fitted_train_prefix4096'):
  q=queries[qrole];tb=TRUTH_DEV if qrole=='dev_queries' else TRUTH_FITTED
  for panel,rlist in panel_roles.items():
   tname={'ref_train_2m':'ref-train-2m','ref_heldout_1000000':'ref-heldout','train_union_proj_3x_2m':'3x-train-2m'}[panel]
   td=tb/f"{'dev_queries' if qrole=='dev_queries' else 'train_512k'}__{tname}";assert (td/'truth.json').is_file()
   template=json.loads((R/'jobs/specs'/f'openalex-rowwise2m-N2-{qrole}-{panel}-score-v2.job.json').read_text())
   jid=f'jina-multilingual-rowwise2m-N2-{qrole}-{panel}-score-v1';out=SCORE_ROOT/qrole/panel;summary=out/'summary.json';ref=panels[panel];argv=list(template['argv'])
   repl={'--query-map':q['coordinates']['path'],'--reference-map':ref['coordinates']['path'],'--query-ids':q['ids']['path'],'--reference-ids':ref['ids']['path'],'--truth-dir':str(td),'--out':str(out),'--query-identity':array_sha256(np.asarray(np.load(q['ids']['path'],allow_pickle=False),dtype=np.int64)),'--reference-identity':array_sha256(np.asarray(np.load(ref['ids']['path'],allow_pickle=False),dtype=np.int64)),'--role-manifest':str(MANIFEST)}
   for flag,value in repl.items():argv[argv.index(flag)+1]=value
   cfg=json.loads(argv[argv.index('--config')+1]);cfg.update({'method':METHOD,'dimension':DIMENSION,'query_role':qrole,'reference_panel':panel,'fit_receipt':str(FIT),'fit_receipt_sha256':sha(FIT),'fit_complete_receipt':str(FIT),'fit_complete_receipt_sha256':sha(FIT),'fit_review_receipt':str(FIT_REVIEW),'fit_review_sha256':sha(FIT_REVIEW),'dataset_id':'jina-multilingual','coordinate_sha256':{'query':q['coordinates']['sha256'],'reference':ref['coordinates']['sha256']},'role_manifest_id':MID,'role_manifest_sha256':sha(MANIFEST),'training_rows':TRAINING_ROWS,'truth_receipt_sha256':sha(tb/'density_truth_receipt.json'),'truth_pair_receipt_sha256':sha(tb/'density_truth_receipt.json'),'truth_metadata_sha256':sha(td/'truth.json')})
   argv[argv.index('--config')+1]=json.dumps(cfg,sort_keys=True,separators=(',',':'));argv[argv.index('--code-id')+1]='rowwise-v3-jina-multilingual-N2-metrics-v1';argv=set_source_selectors(argv,panel=panel,query_role=qrole,query_prefix_rows=4096 if qrole.startswith('fitted') else None)
   if cfg.get('dataset_id')!='jina-multilingual' or cfg.get('method')!=METHOD or cfg.get('role_manifest_id')!=MID or cfg.get('fit_receipt')!=str(FIT) or cfg.get('fit_complete_receipt')!=str(FIT):raise ValueError('score config is not bound to the accepted FineWeb method inputs')
   if argv[argv.index('--role-manifest')+1]!=str(MANIFEST):raise ValueError('CLI role manifest is not the accepted Jina multilingual manifest')
   for flag in ('--query-map','--reference-map','--query-ids','--reference-ids','--truth-dir','--role-manifest'):
    if any(token in argv[argv.index(flag)+1].lower() for token in ('openalex','fineweb','monet-clip')):raise ValueError(f'cross-dataset CLI input at {flag}')
   if any(token in json.dumps(cfg).lower() for token in ('openalex','fineweb','monet-clip')):raise ValueError('cross-dataset path remains in score config')
   spec=copy.deepcopy(template);spec.update({'id':jid,'argv':argv,'expected_outputs':[str(summary)]});sp=SCORE_SPECS/f'{jid}.job.json';dump(sp,spec)
   entries.append({'dataset_id':'jina-multilingual','id':jid,'spec_path':str(sp),'spec_sha256':sha(sp),'output':str(summary),'query_role':qrole,'reference_panel':panel,'truth_manifest_sha256':sha(td/'truth.json')})
   wtemplate=json.loads((R/'jobs/specs'/f'openalex-rowwise2m-N2-{qrole}-{panel}-scalar-witness-v1.job.json').read_text());wid=f'jina-multilingual-rowwise2m-N2-{qrole}-{panel}-scalar-witness-v1';wo=WITNESS_ROOT/f'{wid}.json';wargv=list(wtemplate['argv'])
   for flag,value in {'--summary':str(summary),'--query-map':q['coordinates']['path'],'--reference-map':ref['coordinates']['path'],'--query-ids':q['ids']['path'],'--reference-ids':ref['ids']['path'],'--truth-dir':str(td),'--out':str(wo)}.items():wargv[wargv.index(flag)+1]=value
   ws=copy.deepcopy(wtemplate);ws.update({'id':wid,'argv':wargv,'expected_outputs':[str(wo)]});wp=WITNESS_SPECS/f'{wid}.job.json';dump(wp,ws);wentries.append({'id':wid,'spec_path':str(wp),'spec_sha256':sha(wp),'output':str(wo),'query_role':qrole,'reference_panel':panel,'score_job_id':jid,'score_summary':str(summary)})
 dump(INVENTORY,{'schema':'benchmark-public-score-job-inventory-v1','status':'staged_pending_manager_admission','dataset_id':'jina-multilingual','method':METHOD,'training_rows':TRAINING_ROWS,'role_manifest':{'path':str(MANIFEST),'sha256':sha(MANIFEST),'manifest_id':MID},'fit_receipt':{'path':str(FIT),'sha256':sha(FIT)},'fit_review':{'path':str(FIT_REVIEW),'sha256':sha(FIT_REVIEW)},'input_receipt':{'path':str(input_path),'sha256':sha(input_path)},'entries':entries})
 dump(WITNESS_INVENTORY,{'schema':'benchmark-scalar-witness-inventory-v1','status':'staged_pending_score_admission','dataset_id':'jina-multilingual','method':METHOD,'training_rows':TRAINING_ROWS,'implementation':{'path':str(Path(__file__).with_name('exact_map_rank_witness.py')),'sha256':sha(Path(__file__).with_name('exact_map_rank_witness.py'))},'entries':wentries})
 dump(STAGE_RECEIPT,{'schema':'jina-multilingual2m-n2-public-score-staging-v1','status':'staged-awaiting-manager-admission','inputs':{'manifest':{'path':str(MANIFEST),'sha256':sha(MANIFEST)},'audit':{'path':str(AUDIT),'sha256':sha(AUDIT)},'fit':{'path':str(FIT),'sha256':sha(FIT)},'fit_review':{'path':str(FIT_REVIEW),'sha256':sha(FIT_REVIEW)},'truth_dev':{'path':str(TRUTH_DEV/'density_truth_receipt.json'),'sha256':sha(TRUTH_DEV/'density_truth_receipt.json')},'truth_fitted':{'path':str(TRUTH_FITTED/'density_truth_receipt.json'),'sha256':sha(TRUTH_FITTED/'density_truth_receipt.json')}},'input_receipt':{'path':str(input_path),'sha256':sha(input_path)},'score_inventory':{'path':str(INVENTORY),'sha256':sha(INVENTORY)},'witness_inventory':{'path':str(WITNESS_INVENTORY),'sha256':sha(WITNESS_INVENTORY)},'score_execution':'awaiting root admission'})
 print('input',input_path,sha(input_path));print('score_inventory',INVENTORY,sha(INVENTORY));print('witness_inventory',WITNESS_INVENTORY,sha(WITNESS_INVENTORY));print('stage',STAGE_RECEIPT,sha(STAGE_RECEIPT))
if __name__=='__main__':main()
