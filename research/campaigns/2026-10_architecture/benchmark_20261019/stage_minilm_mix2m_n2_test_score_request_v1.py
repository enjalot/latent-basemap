"""Stage a MiniLM Mix 2M parametric N2 sealed score-gate request from actual accepted receipts.

This builder only stages coordinate/ID inputs, score drafts, and a gate request.
It does not execute scoring and does not read test truth values.
"""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
import numpy as np
from .truth import array_sha256

R=Path('/data2/latent-basemap-research/benchmark-20261019')
DATASET='minilm-mix'; METHOD='N2'; N=2_000_000
MANIFEST=R/'datasets/minilm-mix/roles-v5/manifest.json'
AUDIT=R/'reports/minilm-mix-role-independent-audit-v5d.json'
FIT=R/'matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/2m/N2/fit_receipt.json'
FIT_COMPLETE=R/'matrix-templates-v7/minilm-mix-matrix-59dbe0122f60/2m/N2/complete.json'
FIT_REVIEW=R/'reports/minilm-mix-rowwise2m-N2-manager-fit-review-v1.json'
INFERENCE=R/'test-inference-v11/minilm-mix-rowwise2m-N2/complete.json'
INFERENCE_JOB=R/'jobs/minilm-mix-rowwise2m-N2-test-inference-v2/receipt.json'
TRUTH=R/'truth-test-v5/minilm-mix-2m-core/minilm-mix/density_truth_receipt.json'
SEARCH=R/'test-source-search-v2/minilm-mix-2m/search_receipt.json'
PANEL_INFO=(('ref_train_2m','ref-train-2m',('train_2m',),N,'train'),
            ('ref_heldout_1000000','ref-heldout',('ref_heldout',),0,'ref_heldout'),
            ('train_union_proj_3x_2m','3x-train-2m',('train_2m','proj_4m'),N,'union'))
INPUT=R/'scores-test-v2/inputs/minilm-mix/N2/2m/sealed-request-v1'
OUT=R/'scores-test-v2/minilm-mix/2m/N2/test-request-v1'
REQUEST=R/'jobs/drafts/minilm-mix-rowwise2m-N2-test-score-request-v1.json'
INDEX=R/'reports/score-reviews/minilm-mix-rowwise2m-N2-test-score-request-index-v1.json'


def sha(p:Path)->str:
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''): h.update(b)
 return h.hexdigest()
def bind(p:Path)->dict:
 p=Path(p).resolve()
 if not p.is_file(): raise FileNotFoundError(p)
 return {'path':str(p),'sha256':sha(p)}
def write_new(p:Path,d:dict):
 if p.exists(): raise FileExistsError(p)
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
def role_path(mpath:Path,m:dict,section:str,role:str)->Path:
 p=Path(m[section][role]); return (p if p.is_absolute() else mpath.parent/p).resolve()
def replace(argv:list[str],flag:str,value:str):
 f='--'+flag; found=[i for i,x in enumerate(argv) if x==f]
 if len(found)!=1: raise ValueError(f'expected exactly one {f}, got {len(found)}')
 argv[found[0]+1]=value
def remove_repeated(argv:list[str],flag:str):
 f='--'+flag
 while f in argv:
  i=argv.index(f); del argv[i:i+2]
def role_coord(fit:dict,role:str)->Path:
 return Path(fit['inference_roles'][role]['coordinates']['path']).resolve()

def main():
 import argparse
 global INFERENCE, INFERENCE_JOB
 parser=argparse.ArgumentParser()
 parser.add_argument('--inference-receipt',type=Path,required=True)
 parser.add_argument('--inference-job-receipt',type=Path,required=True)
 args=parser.parse_args()
 INFERENCE=args.inference_receipt.resolve(); INFERENCE_JOB=args.inference_job_receipt.resolve()
 for p in (MANIFEST,AUDIT,FIT,FIT_COMPLETE,FIT_REVIEW,INFERENCE,INFERENCE_JOB,TRUTH,SEARCH):
  if not p.is_file(): raise FileNotFoundError(p)
 if INPUT.exists() or OUT.exists() or REQUEST.exists() or INDEX.exists(): raise FileExistsError('MiniLM N2 sealed v2 namespace already exists')
 m=json.loads(MANIFEST.read_text()); audit=json.loads(AUDIT.read_text()); fit=json.loads(FIT.read_text()); review=json.loads(FIT_REVIEW.read_text()); inf=json.loads(INFERENCE.read_text()); tr=json.loads(TRUTH.read_text())
 manifest_sha=sha(MANIFEST)
 if (m.get('dataset_id')!=DATASET or m.get('manifest_id')!='59dbe0122f60b0f7caef1b21198eb94359b954cb02a24bab5827e62faf16b5a4'
     or manifest_sha!='f63adbfde32217cb3ae0224dc64d79680c30ccff6d27a2f039befe48170f41fd'
     or audit.get('status')!='passed' or audit.get('failures') or m.get('identity_status')!='verified'
     or audit.get('manifest_id')!=m.get('manifest_id') or audit.get('manifest_sha256')!=manifest_sha):
  raise ValueError('manifest/audit identity is not qualified and mutually bound')
 expected_fit=bind(FIT)
 reviewed_fit=review.get('fit_receipt',{})
 if (fit.get('status')!='complete' or review.get('status')!='passed' or review.get('failures')
     or review.get('test_queries_opened') is not False
     or Path(reviewed_fit.get('path','')).resolve()!=FIT.resolve()
     or reviewed_fit.get('sha256')!=expected_fit['sha256']):
  raise ValueError('parametric fit/review is not accepted or exact fit receipt is not bound')
 search=json.loads(SEARCH.read_text())
 if (search.get('status')!='complete' or search.get('dataset')!=DATASET
     or search.get('role_manifest_id')!=m.get('manifest_id')
     or search.get('role_manifest_sha256')!=manifest_sha
     or search.get('reference_rows')!=N or search.get('dimensions')!=384
     or search.get('query_rows')!={'test_queries':4096}
     or search.get('role_names')!=['test_queries']
     or search.get('reference_identity',{}).get('rows')!=N
     or search.get('reference_identity',{}).get('ids_sha256')!=m.get('role_id_sha256',{}).get('train_2m')):
  raise ValueError('source-search receipt does not bind this MiniLM Mix 2M manifest and sealed query role')
 if inf.get('status')!='complete' or inf.get('method')!='N2' or inf.get('training_rows')!=N or inf.get('dimension')!=2: raise ValueError('saved N2 test inference does not match registration')
 if tr.get('dataset_id')!=DATASET or tr.get('query_role')!='test_queries' or tr.get('metric')!='cosine': raise ValueError('sealed truth identity mismatch')
 if len(tr.get('pairs',[]))!=3: raise ValueError('sealed truth does not contain three panels')
 # Verify only array structure and binding digests here; no truth numerical values are loaded.
 train=role_coord(fit,'train'); held=role_coord(fit,'ref_heldout'); proj=role_coord(fit,'projection')
 role_arrays={r:role_path(MANIFEST,m,'role_arrays',r) for r in ('train_2m','ref_heldout','proj_4m','test_queries')}
 role_ids={r:role_path(MANIFEST,m,'role_id_arrays',r) for r in role_arrays}
 for r,p in [('train',train),('ref_heldout',held),('projection',proj)]:
  expected=fit['inference_roles'][r]['coordinates']['sha256']
  if sha(p)!=expected: raise ValueError(f'fit coordinate binding mismatch for {r}')
 for p in list(role_arrays.values())+list(role_ids.values()):
  if not p.is_file(): raise FileNotFoundError(p)
 test_id=Path(inf['test_ids_path']).resolve(); test_sel=Path(inf['test_selector_path']).resolve(); qcoord=Path(inf['coordinates']['path']).resolve()
 if bind(test_id)!=bind(role_ids['test_queries']) or bind(test_sel)!=bind(role_arrays['test_queries']): raise ValueError('test role IDs/selectors differ from audited manifest')
 if bind(qcoord)['sha256']!=inf['coordinates']['sha256'] or inf['coordinates']['shape']!=[4096,2]: raise ValueError('test coordinates do not match inference receipt')
 pairs={x['reference_role']:x for x in tr['pairs']}
 required={x[1] for x in PANEL_INFO}
 if set(pairs)!=required: raise ValueError(f'truth panel names mismatch: {set(pairs)}')
 # Stage reference coordinate/ID files in exact declared role order.
 INPUT.mkdir(parents=True)
 train_xy=np.load(train,mmap_mode='r',allow_pickle=False); held_xy=np.load(held,mmap_mode='r',allow_pickle=False); proj_xy=np.load(proj,mmap_mode='r',allow_pickle=False)
 if train_xy.shape!=(N,2) or held_xy.shape!=(1_000_000,2) or proj_xy.shape!=(4_000_000,2): raise ValueError('fit reference coordinate shapes are not exact')
 if any(a.dtype!=np.float32 for a in (train_xy,held_xy,proj_xy)): raise ValueError('fit coordinates must remain FP32')
 ids={r:np.load(p,mmap_mode='r',allow_pickle=False) for r,p in role_ids.items() if r!='test_queries'}
 if ids['train_2m'].shape!=(N,) or ids['ref_heldout'].shape!=(1_000_000,) or ids['proj_4m'].shape!=(4_000_000,): raise ValueError('source reference ID shapes mismatch')
 source_verify=Path(m.get('source',{}).get('vector_receipt_path') or m['source_store_identity']['verification_receipt_path']).resolve()
 source_verify_binding=bind(source_verify)
 base=R/'jobs/specs/openalex-rowwise2m-N2-dev_queries-ref_train_2m-score-v2.job.json'; template=json.loads(base.read_text()); base_req=R/'jobs/drafts/openalex-rowwise512k-N2-test-score-gate-request-draft-v3.json'; req_template=json.loads(base_req.read_text())
 module=Path(__file__).resolve().parent; code_names=('metrics.py','map_rank_tree.py','source_views.py','source_store.py','test_gate.py','truth.py','truth_roles.py','schema.py','map_rank_gpu.py','truth_gpu.py'); code=[bind(module/n) for n in code_names]
 truth_panels={k:v for k,v,_,_,_ in PANEL_INFO}; contexts=[]; drafts=[]
 for panel,truth_role,roles,train_size,source_kind in PANEL_INFO:
  panel_dir=INPUT/panel; panel_dir.mkdir()
  if source_kind=='train': xy=np.asarray(train_xy); ref_ids=np.asarray(ids['train_2m'])
  elif source_kind=='ref_heldout': xy=np.asarray(held_xy); ref_ids=np.asarray(ids['ref_heldout'])
  else:
   xy=np.concatenate((np.asarray(train_xy),np.asarray(proj_xy)),axis=0)
   ref_ids=np.concatenate((np.asarray(ids['train_2m']),np.asarray(ids['proj_4m'])),axis=0)
  if xy.dtype!=np.float32 or not np.isfinite(xy).all(): raise ValueError(f'bad reference coordinates for {panel}')
  rp=panel_dir/'reference.coordinates.f32.npy'; ip=panel_dir/'reference.ids.npy'
  np.save(rp,xy,allow_pickle=False); np.save(ip,ref_ids,allow_pickle=False)
  ref_coord=bind(rp); ref_id=bind(ip)
  query_identity=array_sha256(np.asarray(np.load(test_id,allow_pickle=False),dtype=np.int64))
  reference_identity=array_sha256(np.asarray(ref_ids,dtype=np.int64))
  pair=pairs[truth_role]; truth_dir=Path(pair['truth_dir']).resolve()
  role_id_bindings={r:bind(role_ids[r]) for r in set(roles)|{'test_queries'}}
  role_sel_bindings={r:bind(role_arrays[r]) for r in role_id_bindings}
  arts={'coordinate_receipt':bind(INFERENCE),'query_coordinates':bind(qcoord),'query_ids':bind(test_id),'reference_coordinates':ref_coord,'reference_ids':ref_id,'source_verification_receipt':source_verify_binding}
  for r in role_id_bindings: arts[f'source_ids_{r}']=role_id_bindings[r]; arts[f'source_selector_{r}']=role_sel_bindings[r]
  for key,name in [('truth_manifest','truth.json'),('truth_offsets','offsets.i64.npy'),('truth_ids','ids.i64.npy'),('truth_weights','weights.f64.npy'),('truth_eligible_counts','eligible-counts.i64.npy'),('truth_source_cutoff','source-cutoff.f32.npy')]: arts[key]=bind(truth_dir/name)
  ctx={'method':METHOD,'reference_panel':panel,'training_size':train_size}; gid=f'minilm-mix-rowwise2m-N2-test-{panel}'
  contexts.append({'artifacts':arts,'code':copy.deepcopy(code),'context':ctx,'dataset':DATASET,'grant_id':gid,'purpose':'score'})
  argv=list(template['argv']); cfg=json.loads(argv[argv.index('--config')+1])
  fit_bind=bind(FIT); review_bind=bind(FIT_REVIEW); truth_bind=bind(TRUTH)
  cfg.update({'coordinate_sha256':{'query':bind(qcoord)['sha256'],'reference':ref_coord['sha256']},'dataset_id':DATASET,'method':METHOD,'training_rows':N,'query_role':'test_queries','reference_panel':panel,'role_manifest_id':m['manifest_id'],'role_manifest_sha256':bind(MANIFEST)['sha256'],'fit_receipt':str(FIT),'fit_receipt_sha256':fit_bind['sha256'],'fit_complete_receipt':str(FIT_COMPLETE),'fit_complete_receipt_sha256':bind(FIT_COMPLETE)['sha256'],'fit_review_receipt':str(FIT_REVIEW),'fit_review_sha256':review_bind['sha256'],'truth_pair_receipt':str(TRUTH),'truth_pair_receipt_sha256':truth_bind['sha256'],'truth_receipt_sha256':truth_bind['sha256'],'truth_metadata_sha256':arts['truth_manifest']['sha256'],'dimension':2})
  for flag,val in {'query-map':str(qcoord),'reference-map':str(rp),'query-ids':str(test_id),'reference-ids':str(ip),'truth-dir':str(truth_dir),'out':str(OUT/panel),'query-identity':query_identity,'reference-identity':reference_identity,'code-id':f'minilm-mix-rowwise2m-N2-test-v2','config':json.dumps(cfg,sort_keys=True,separators=(',',':')),'role-manifest':str(MANIFEST),'query-source-role':'test_queries','source-metric':'cosine'}.items(): replace(argv,flag,val)
  for flag,val in {'test-gate-grant':gid,'test-gate-path':'PENDING_ROOT_GATE','test-gate-sha256':'PENDING_ROOT_GATE_SHA'}.items():
   if '--'+flag in argv: replace(argv,flag,val)
   else: argv.extend(['--'+flag,val])
  if '--coordinate-receipt' in argv: replace(argv,'coordinate-receipt',str(INFERENCE))
  else:
   pos=argv.index('--source-metric'); argv[pos:pos]=['--coordinate-receipt',str(INFERENCE)]
  remove_repeated(argv,'reference-source-role'); pos=argv.index('--source-metric'); argv[pos:pos]=sum((['--reference-source-role',r] for r in roles),[])
  did=f'minilm-mix-rowwise2m-N2-test-{panel}-draft-v4'; dpath=R/'jobs/drafts'/f'{did}.json'
  draft={'id':did,'argv':argv,'scheduler_template':{'threads':1,'memory_gib':2,'disk_gib':0.25,'seconds':1800,'gpu':False,'expected_output':str(OUT/panel/'summary.json')},'status':'draft-awaiting-root-gate','dataset':DATASET,'method':METHOD,'context':ctx}
  drafts.append((dpath,draft))
 # Ensure top-level sealed bindings match actual publisher schema.
 request=copy.deepcopy(req_template); fit_review_data=review
 request.update({'dataset':DATASET,'method':METHOD,'training_rows':N,'status':'draft-awaiting-root-review','execution_authorized':False,'request_version':1,'role_manifest':bind(MANIFEST),'role_audit':bind(AUDIT),'fit_receipt':bind(FIT),'fit_review':bind(FIT_REVIEW),'inference_receipt':bind(INFERENCE),'inference_job':bind(INFERENCE_JOB),'truth_receipt':bind(TRUTH),'test_query_selector':bind(test_sel),'test_query_ids':bind(test_id),'contexts':contexts,'spec_drafts':[p.stem for p,_ in drafts],'source_search_receipt':bind(SEARCH),'root_action_requested':'Review exact MiniLM Mix N2 test coordinates, truth panels, role order, fit and inference receipts, then publish score grants only if all bindings pass.','selection_policy':'All three frozen test reference panels for the accepted MiniLM Mix N2 2M fit; no test outcome informed the recipe.'})
 for p,d in drafts: write_new(p,d)
 write_new(REQUEST,request)
 write_new(INDEX,{'schema':'minilm-mix-rowwise2m-N2-test-score-request-index-v3','status':'draft-awaiting-root-review','request':bind(REQUEST),'drafts':[bind(p) for p,_ in drafts],'manifest':bind(MANIFEST),'role_audit':bind(AUDIT),'fit_review':bind(FIT_REVIEW),'inference_receipt':bind(INFERENCE),'truth_receipt':bind(TRUTH),'test_values_scored':False})
 print(json.dumps({'request':bind(REQUEST),'index':bind(INDEX),'drafts':[bind(p) for p,_ in drafts],'reference_inputs':{x[0]:{'coords':bind(INPUT/x[0]/'reference.coordinates.f32.npy'),'ids':bind(INPUT/x[0]/'reference.ids.npy')} for x in PANEL_INFO}},indent=2,sort_keys=True))
if __name__=='__main__': main()
