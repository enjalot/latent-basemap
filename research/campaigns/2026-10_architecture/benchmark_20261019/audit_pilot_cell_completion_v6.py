#!/usr/bin/env python3
"""Evidence inventory for the 24 registered 512K pilot cells.

This is metadata-only: it validates JSON review/receipt hashes and the already
qualified accepted-results evidence inventory. It never opens score arrays,
coordinates, vectors, embeddings, or truth tensors, and never edits reviews.json.
Root remains the sole owner of matrix status changes.
"""
from __future__ import annotations
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT=Path('/data2/latent-basemap-research/benchmark-20261019')

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def load(path: Path) -> Any: return json.loads(path.read_text())
def ref(path_value: str | None) -> dict[str,Any] | None:
    if not path_value: return None
    p=Path(path_value).resolve()
    if not p.is_file(): return {'path':str(p),'status':'missing_file','passed':False}
    digest=sha(p)
    try: value=load(p)
    except Exception as e: return {'path':str(p),'sha256':digest,'status':'invalid_json','passed':False,'error':str(e)}
    status=value.get('status')
    return {'path':str(p),'sha256':digest,'status':status,'passed':status in ('passed','complete') and not value.get('failures'), 'schema':value.get('schema')}

def values(cell:dict[str,Any], keys:tuple[str,...])->list[str]:
    out=[]
    for k in keys:
        v=cell.get(k)
        if isinstance(v,str): out.append(v)
        elif isinstance(v,list): out.extend(x for x in v if isinstance(x,str))
    return list(dict.fromkeys(out))

def review_for_dataset(path_value:str,dataset:str)->dict[str,Any]:
    result=ref(path_value)
    if not result or not result['passed']: return result or {'status':'missing','passed':False}
    obj=load(Path(result['path']))
    records=obj.get('reports')
    if isinstance(records,list):
        matching=[r for r in records if r.get('dataset')==dataset and r.get('status','passed')=='passed']
        result['dataset_records']=len(matching)
        result['datasets_in_review']=[r.get('dataset') for r in records if r.get('dataset')]
        result['passed_for_dataset']=bool(matching)
        result['matching_report_records']=[{k:r.get(k) for k in ('dataset','dimension','method_panels','paired_family_intervals','absolute_family_intervals','absolute_cohort_intervals_checked','paired_cohort_intervals_checked')} for r in matching]
    else:
        result['passed_for_dataset']=(obj.get('dataset')==dataset or obj.get('dataset_id')==dataset)
    return result

def candidate_panels(export:dict[str,Any],dataset:str,size:int,method:str,kind:str)->list[dict[str,Any]]:
    return [p for p in export['panels'] if p['dataset']==dataset and int(p['training_rows'])==size and p['method']==method and p['panel_kind']==kind]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reviews',type=Path,required=True); ap.add_argument('--registration',type=Path,required=True); ap.add_argument('--accepted-results',type=Path,required=True); ap.add_argument('--cost-ledger',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    rpath=a.reviews.resolve(); regpath=a.registration.resolve(); epath=a.accepted_results.resolve(); lpath=a.cost_ledger.resolve()
    rh,gh,eh,lh=map(sha,(rpath,regpath,epath,lpath))
    reviews=load(rpath); reg=load(regpath); exported=load(epath); ledger=load(lpath)
    regcells=[c for c in reg['cells'] if int(c['training_size'])==524288]
    reviewindex={(c['dataset'],int(c['size']),c['method']):c for c in reviews['cells']}
    if len(regcells)!=24: raise ValueError(f'expected24 pilot cells, found {len(regcells)}')
    if len(exported.get('panels',[]))!=267: raise ValueError('accepted-results candidate must contain 267 current panels')
    ledger_index={x['job_id']:x for x in ledger.get('inventory',[])}
    review_receipts=[x for x in reviews.get('review_receipts',[]) if isinstance(x,str)]
    # Shared root reviews are included only when their report records explicitly
    # name this dataset; the status never flows across dataset identities.
    global_test_report_paths=[p for p in review_receipts if 'test-report' in Path(p).name.lower() and 'manager' in Path(p).name.lower()]
    global_cohort_paths=[p for p in review_receipts if 'test-cohort' in Path(p).name.lower() and 'manager' in Path(p).name.lower()]
    rows=[]
    for rc in regcells:
        ds,sz,method=rc['dataset'],int(rc['training_size']),rc['method']; c=reviewindex[(ds,sz,method)]
        # Fitting review and its actual scheduler receipt/cost ledger row.
        fit_refs=[]
        for p in values(c,('fit_review','native_fit_review')):
            rr=ref(p)
            if rr and rr['passed']:
                o=load(Path(rr['path'])); jr=o.get('job_receipt') or o.get('scheduler_receipt'); jrrec=None
                if isinstance(jr,dict) and jr.get('path') and jr.get('sha256'):
                    jref=ref(jr['path']); job=load(Path(jr['path'])) if jref and jref.get('sha256')==jr['sha256'] else {}
                    jid=job.get('id'); li=ledger_index.get(jid); ledger_match=bool(li and li.get('receipt_snapshot',{}).get('sha256')==jr['sha256'])
                    jrrec={'path':jr['path'],'sha256':jr['sha256'],'receipt_passed':bool(jref and jref['sha256']==jr['sha256'] and job.get('status')=='complete' and job.get('returncode')==0),'job_id':jid,'wall_seconds':job.get('wall_seconds'),'cpu_seconds':job.get('cpu_seconds'),'peak_sampled_rss_bytes':job.get('peak_sampled_rss_bytes'),'gpu_stage_seconds':job.get('gpu_stage_seconds'),'ledger_v8_match':ledger_match,'ledger_classification':li.get('classification') if li else None}
                fit_refs.append({**rr,'job_receipt':jrrec})
        fit_pass=any(x['passed'] for x in fit_refs)
        pub=candidate_panels(exported,ds,sz,method,'public'); test=candidate_panels(exported,ds,sz,method,'test')
        diag_refs=[ref(p) for p in values(c,('diagnostics_review',))]
        diag_pass=any(x and x['passed'] for x in diag_refs)
        dev_refs=[]
        for p in values(c,('development_report_review','six_budget_development_report_review','six_budget_report_manager_acceptance','six_budget_report_acceptance')):
            rr=ref(p)
            if rr and rr['passed']:
                obj=load(Path(rr['path']))
                # Summary review records may carry dataset/methods; source path
                # and cell's accepted report-family fields bind older schemas.
                methods=obj.get('methods') or obj.get('accepted_methods') or []
                dsid=obj.get('dataset_id')
                applies=(dsid in (None,ds) and (not methods or method in methods))
                dev_refs.append({**rr,'cell_identity_consistent':applies,'methods':methods or None,'claim_scope':obj.get('claim_scope')})
        dev_pass=any(x['passed'] and x.get('cell_identity_consistent') for x in dev_refs)
        # Direct cell report references plus shared manager reviews, filtered by
        # exact dataset records inside the reviewed file.
        trpaths=values(c,('test_report_review','test_report_manager_review'))
        trpaths += [p for p in global_test_report_paths if p not in trpaths]
        trrefs=[]
        for p in dict.fromkeys(trpaths):
            rr=review_for_dataset(p,ds)
            if rr and rr.get('passed_for_dataset'): trrefs.append(rr)
        test_report_pass=bool(trrefs)
        tcpaths=values(c,('test_cohort_report_review','test_cohort_review','test_cohort_reviews'))
        tcpaths += [p for p in global_cohort_paths if p not in tcpaths]
        tcrefs=[]
        for p in dict.fromkeys(tcpaths):
            rr=review_for_dataset(p,ds)
            if rr and rr.get('passed_for_dataset'): tcrefs.append(rr)
        cohort_pass=bool(tcrefs)
        tepaths=values(c,('test_report_execution_review',))
        terefs=[ref(p) for p in tepaths]
        test_report_exec=any(x and x['passed'] for x in terefs)
        panel_bindings_ok=(len(pub)==6 and len(test)==3 and all(isinstance(x.get('summary'),dict) and x['summary'].get('path') and x['summary'].get('sha256') and x.get('coordinate_arithmetic_and_array_bindings') for x in pub+test))
        fit_cost=fit_pass and any((x.get('job_receipt') or {}).get('receipt_passed') and (x.get('job_receipt') or {}).get('ledger_v8_match') for x in fit_refs)
        rows.append({'dataset':ds,'training_rows':sz,'method':method,'board_status':c.get('status'),'fit_review_passed':fit_pass,'fit_review_and_scheduler_receipts':fit_refs,'campaign_ledger_v8_fit_cost_match':fit_cost,'public_panel_count':len(pub),'public_panel_complete':len(pub)==6,'sealed_panel_count':len(test),'sealed_panel_complete':len(test)==3,'panel_level_reviewed_bindings_complete':panel_bindings_ok,'diagnostics_passed':diag_pass,'diagnostics_refs':[x for x in diag_refs if x],'development_comparison_review_passed':dev_pass,'development_comparison_refs':dev_refs,'test_pooled_report_review_passed':test_report_pass,'test_pooled_report_refs':trrefs,'test_cohort_review_passed':cohort_pass,'test_cohort_refs':tcrefs,'separate_test_report_execution_closure_passed':test_report_exec,'test_report_execution_refs':[x for x in terefs if x],'status_change_recommendation':'root_review_required','evidence_notes':['Panel counts come from candidate v7, which binds the current immutable reviews snapshot and passed source closure/bundle records.','Campaign fit cost match is against immutable ledger v8 as of 2026-10-20T08:41:43Z; later report jobs are not attributed by this audit.','A separate test-report execution closure is tracked independently; accepted score-panel executions are counted via their panel-level reviewed bindings.']})
    counts={k:sum(bool(r[k]) for r in rows) for k in ('fit_review_passed','campaign_ledger_v8_fit_cost_match','public_panel_complete','sealed_panel_complete','panel_level_reviewed_bindings_complete','diagnostics_passed','development_comparison_review_passed','test_pooled_report_review_passed','test_cohort_review_passed','separate_test_report_execution_closure_passed')}
    output={'schema':'latent-basemap-pilot-cell-completion-evidence-audit-v6','created_utc':datetime.now(timezone.utc).isoformat(),'scope':'metadata-only; no numerical score arrays, coordinates, vectors, embeddings, or truth tensors opened; does not mutate ROOT/reviews.json','authority':{'reviews_snapshot':{'path':str(rpath),'sha256':rh,'updated_utc':reviews.get('updated_utc')},'registration':{'path':str(regpath),'sha256':gh},'accepted_results_candidate':{'path':str(epath),'sha256':eh,'panels':len(exported['panels']),'source_snapshot':exported.get('source_snapshot')},'cost_ledger_snapshot':{'path':str(lpath),'sha256':lh,'captured_utc':ledger.get('captured_utc'),'snapshot_cutoff_utc':ledger.get('snapshot_cutoff_utc')}},'registered_pilot_cells':24,'criterion_pass_counts':counts,'interpretation':'This is an evidence inventory for root review, not a status updater. Missing distinct test-report execution closures are reported separately from accepted panel-level execution evidence. Campaign cost inclusion is bounded by ledger v8 cutoff; later jobs are not inferred.','cells':rows}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__': main()
