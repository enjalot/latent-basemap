"""Stage corrected v2 sealed score requests for pilot UMAP methods.

This is metadata-only. It clones the already reviewed Mini U2-d score argv,
normalizes repeated reference-role arguments to exactly the registered role
sequence, and writes fresh, hash-bound request/spec/output paths.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .truth import array_sha256

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
PANELS = [
    ("ref-train-512k", "ref-train-512k", ["train_512k"]),
    ("ref_heldout_1000000", "ref-heldout", ["ref_heldout"]),
    ("train_union_proj_3x", "3x-train-512k", ["train_512k", "proj_1m"]),
]
DATASETS = {
    "jina-multilingual": {"manifest":"datasets/jina-multilingual/roles-rowwise-v3/manifest.json","audit":"reports/jina-multilingual-rowwise-role-independent-audit-v3.json","truth":"truth-test-v3/jina-multilingual-512k-core/jina-multilingual/density_truth_receipt.json","source_search":"test-source-search-v2/jina-multilingual-512k/search_receipt.json","role_audit_sha":"10806a9e7c6d4afe5ab7a99cbe86ce5d4b26b1c2d81aab18ac6c3b6250255491","fit_review_prefix":"reports/jina-multilingual-rowwise-v3-512k-","public_inputs":"scores-rowwise-v6/inputs/jina-multilingual","test_inference_root":"test-inference-v6","scheduler_job_prefix":"jina-multilingual-rowwise512k","identity_receipt":"datasets/jina-multilingual/identity/vector-digest-receipt.json"},
    "monet-dino-full": {"manifest":"datasets/monet-dino-full/roles-paired-assignment-rowwise-v3/manifest.json","audit":"reports/dino-paired-rowwise-role-independent-audit-v1.json","truth":"truth-test-v2/monet-dino-full-512k-core/monet-dino-full/density_truth_receipt.json","source_search":"test-source-search-v2/monet-dino-full-512k/search_receipt.json","role_audit_sha":"6917ae57fe853b3fc839e4fa8a41b2faaad6a48e4b3804651c9c6fe04c33cd5d","fit_review_prefix":"reports/monet-dino-full-rowwise512k-","public_inputs":"scores-rowwise-v7/inputs/monet-dino-full","test_inference_root":"test-inference-v6","scheduler_job_prefix":"monet-dino-full-rowwise512k","identity_receipt":"datasets/monet-dino-full/identity/vector-digest-receipt.json"},
    "monet-dino-pca768": {"manifest":"datasets/monet-dino-pca768/roles-paired-cache-v3/manifest.json","audit":"reports/monet-dino-pca768-paired-role-derivative-manager-audit-v1.json","truth":"truth-test-v2/monet-dino-pca768-512k-core/monet-dino-pca768/density_truth_receipt.json","source_search":"test-source-search-v2/monet-dino-pca768-512k/search_receipt.json","role_audit_sha":"cee4795abc18cd74ca86a6d8dda9c60cf8804e93940fd5e4072714a1aaf3cbe8","fit_review_prefix":"reports/monet-dino-pca768-rowwise512k-","public_inputs":"scores-rowwise-v7/inputs/monet-dino-pca768","test_inference_root":"test-inference-v6","scheduler_job_prefix":"monet-dino-pca768-rowwise512k","identity_receipt":"datasets/monet-dino-pca768/selected-source-cache-assignment-v3/cache-receipt.json"},
}


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""): h.update(block)
    return h.hexdigest()


def binding(path: Path) -> dict:
    path=path.resolve()
    if not path.is_file(): raise FileNotFoundError(path)
    return {"path":str(path),"sha256":sha(path)}


def role_file(manifest_path,manifest,section,role):
    p=Path(manifest[section][role])
    return (p if p.is_absolute() else manifest_path.parent/p).resolve()


def build(dataset,method):
    cfg=DATASETS[dataset]
    mp=(ROOT/cfg["manifest"]).resolve(); manifest=json.loads(mp.read_text()); mb=binding(mp)
    audit=binding(ROOT/cfg["audit"]); assert audit["sha256"]==cfg["role_audit_sha"]
    tp=(ROOT/cfg["truth"]).resolve(); tr=json.loads(tp.read_text()); tb=binding(tp)
    pairs={p["reference_role"]:p for p in tr["pairs"]}; assert set(pairs)=={p[1] for p in PANELS}
    ms="U2-d" if method=="U2-d" else "U2-n60"
    ip=(ROOT/cfg["test_inference_root"]/f"{cfg['scheduler_job_prefix']}-{ms}-test-inference-v3/receipt.json").resolve()
    inf=json.loads(ip.read_text()); ib=binding(ip)
    assert inf["status"]=="complete" and inf["method"]==method and inf["training_rows"]==524288
    qcoord=Path(inf["inference_roles"]["test_queries"]["coordinates"]["path"]).resolve(); qb=binding(qcoord)
    qid=role_file(mp,manifest,"role_id_arrays","test_queries"); qsel=role_file(mp,manifest,"role_arrays","test_queries")
    qidb=binding(qid); qselb=binding(qsel)
    qids=np.asarray(np.load(qid,mmap_mode="r",allow_pickle=False),dtype=np.int64); qidentity=array_sha256(qids)
    fp=Path(inf["fit_receipt_path"]).resolve(); fb=binding(fp)
    pp=Path(inf["projection_qualification_receipt_path"]).resolve(); pb=binding(pp)
    frp=(ROOT/f"{cfg['fit_review_prefix']}{method}-manager-fit-review-v1.json").resolve(); frb=binding(frp)
    ijp=(ROOT/"jobs"/f"{cfg['scheduler_job_prefix']}-{ms}-test-inference-v3/receipt.json").resolve(); ijb=binding(ijp)
    sp=Path(inf["source_search_receipt_path"]).resolve(); sb=binding(sp)
    sib=binding(ROOT/cfg["identity_receipt"])
    base=ROOT/"jobs/drafts/minilm-mix-v5-512k-U2-d-test-score-request-v3.json"
    base_req=json.loads(base.read_text())
    templates=[json.loads((ROOT/"jobs/drafts"/(n+".json")).read_text()) for n in base_req["spec_drafts"]]
    code=copy.deepcopy(base_req["contexts"][0]["code"])
    contexts=[]; built=[]; names=[]; file_records=[]
    for ix,(panel,truth_role,roles) in enumerate(PANELS):
        pair=pairs[truth_role]; td=Path(pair["truth_dir"]).resolve()
        if not td.is_absolute(): td=(tp.parent/td).resolve()
        pub=(ROOT/cfg["public_inputs"]/method/"512k").resolve()
        if dataset=="monet-dino-full": pub=(ROOT/cfg["public_inputs"]/method/("512k-v2" if method=="U2-d" else "512k-v1")/"references").resolve()
        rd=pub/panel; rc=rd/"reference.coordinates.f32.npy"; ri=rd/"reference.ids.npy"
        rcb,rib=binding(rc),binding(ri); rids=np.asarray(np.load(ri,mmap_mode="r",allow_pickle=False),dtype=np.int64); ridentity=array_sha256(rids)
        role_ids={r:binding(role_file(mp,manifest,"role_id_arrays",r)) for r in roles}
        role_sels={r:binding(role_file(mp,manifest,"role_arrays",r)) for r in roles}
        artifacts={"coordinate_receipt":ib,"query_coordinates":qb,"query_ids":qidb,"reference_coordinates":rcb,"reference_ids":rib,"source_ids_test_queries":qidb,"source_selector_test_queries":qselb,"source_verification_receipt":sib}
        for r in roles: artifacts[f"source_ids_{r}"]=role_ids[r]; artifacts[f"source_selector_{r}"]=role_sels[r]
        for key,name in [("truth_manifest","truth.json"),("truth_offsets","offsets.i64.npy"),("truth_ids","ids.i64.npy"),("truth_weights","weights.f64.npy"),("truth_eligible_counts","eligible-counts.i64.npy"),("truth_source_cutoff","source-cutoff.f32.npy")]: artifacts[key]=binding(td/name)
        ctxname=panel; grant=f"{dataset}-512k-{method}-test-{ctxname}"
        contexts.append({"artifacts":artifacts,"code":copy.deepcopy(code),"context":{"method":method,"reference_panel":panel,"training_size":0 if panel=="ref_heldout_1000000" else 524288},"dataset":dataset,"grant_id":grant,"purpose":"score"})
        spec=copy.deepcopy(templates[ix]); argv=spec["argv"]
        def setone(flag,value):
            inds=[i for i,x in enumerate(argv) if x=="--"+flag]
            if len(inds)!=1: raise ValueError(f"expected one --{flag}, got {len(inds)}")
            argv[inds[0]+1]=value
        out=ROOT/"scores-test-v2"/dataset/"512k"/method/"test-request-v2"/panel
        if out.exists(): raise FileExistsError(out)
        config=json.loads(argv[argv.index("--config")+1]); config.update({
            "coordinate_sha256":{"query":qb["sha256"],"reference":rcb["sha256"]},"dataset_id":dataset,
            "fit_complete_receipt":str(fp),"fit_complete_receipt_sha256":fb["sha256"],"fit_review_receipt":str(frp),"fit_review_sha256":frb["sha256"],
            "method":method,"projection_receipt":str(pp),"projection_receipt_sha256":pb["sha256"],"query_role":"test_queries","reference_panel":panel,
            "role_manifest_id":manifest["manifest_id"],"training_rows":524288,"truth_pair_receipt":str(tp),"truth_pair_receipt_sha256":tb["sha256"]})
        for flag,val in [("query-map",qcoord),("reference-map",rc),("query-ids",qid),("reference-ids",ri),("truth-dir",td),("out",out),
            ("query-identity",qidentity),("reference-identity",ridentity),("code-id",f"{dataset}-{method}-test-draft-v2"),
            ("config",json.dumps(config,sort_keys=True,separators=(",",":"))),("role-manifest",mp),("coordinate-receipt",ip),
            ("test-gate-grant",grant),("test-gate-path","PENDING_ROOT_GATE"),("test-gate-sha256","PENDING_ROOT_GATE_SHA"),("query-source-role","test_queries")]: setone(flag,str(val))
        # Remove the complete reference-role clause and recreate it as strict flag/value pairs.
        ri0=argv.index("--reference-source-role"); sm=argv.index("--source-metric")
        if ri0>=sm: raise ValueError("reference role flags must precede source metric")
        del argv[ri0:sm]
        sm=argv.index("--source-metric")
        argv[sm:sm]=sum((["--reference-source-role",r] for r in roles),[])
        spec["id"]=f"{dataset}-rowwise512k-{method}-test-{panel}-draft-v2"
        spec["scheduler_template"]["expected_output"]=str(out/"summary.json")
        specpath=ROOT/"jobs/drafts"/(spec["id"]+".json")
        built.append((specpath,spec)); names.append(spec["id"])
    req=copy.deepcopy(base_req); req.update({"dataset":dataset,"method":method,"training_rows":524288,"contexts":contexts,"spec_drafts":names,
        "role_manifest":mb,"role_audit":audit,"fit_receipt":fb,"fit_review":frb,"projection_receipt":pb,"inference_receipt":ib,"inference_job":ijb,
        "truth_receipt":tb,"source_search_receipt":sb,"test_query_ids":qidb,"test_query_selector":qselb,"status":"draft-awaiting-root-review",
        "execution_authorized":False,"request_version":2,
        "selection_policy":f"All three registered test panels for the already frozen {method} recipe; no test outcomes used to select the recipe or panel.",
        "root_action_requested":"Review exact saved UMAP test coordinates, source-role references, truth panels and code/artifact bindings; publish score grants only if all checks pass."})
    reqpath=ROOT/"jobs/drafts"/f"{dataset}-rowwise512k-{method}-test-score-request-v2.json"
    if reqpath.exists(): raise FileExistsError(reqpath)
    for p,spec in built: p.write_text(json.dumps(spec,indent=2,sort_keys=True)+"\n"); file_records.append(binding(p))
    reqpath.write_text(json.dumps(req,indent=2,sort_keys=True)+"\n"); file_records.append(binding(reqpath))
    return reqpath,file_records


def main():
    staged=[]
    for ds in ("jina-multilingual","monet-dino-full","monet-dino-pca768"):
        for method in ("U2-d","U2-n60"):
            rp,files=build(ds,method); staged.append({"dataset":ds,"method":method,"request":binding(rp),"files":files})
    index=ROOT/"reports/score-reviews/pilot-umap-sealed-score-request-inventory-v2.json"
    if index.exists(): raise FileExistsError(index)
    index.write_text(json.dumps({"schema":"pilot-umap-sealed-score-request-stage-v2","status":"draft-awaiting-root-review","staged":staged},indent=2,sort_keys=True)+"\n")
    print(json.dumps(binding(index),indent=2)); return 0

if __name__=="__main__": raise SystemExit(main())
