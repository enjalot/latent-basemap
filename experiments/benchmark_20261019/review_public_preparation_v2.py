"""Metadata-only admission review for the full-DINO 2M public role cache."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from unittest.mock import patch
from .publish_first_test_gate import binding, read, sha, write
from .schema import validate_manifest
from .source_store import open_verified_store
from . import stage_public_source_roles as producer

def review(root: Path, spec_path: Path) -> dict:
    job=read(spec_path); inputs=job["input_bindings"]; manifest_path=Path(inputs["role_manifest"]["path"]).resolve(); audit_path=Path(inputs["role_audit"]["path"]).resolve()
    out=root/"datasets/monet-dino-full/public-source-cache-rowwise2m-v1"; roles=["dev_queries","ref_heldout","proj_4m"]
    repo=Path(__file__).resolve().parents[2]; impl=repo/"experiments/benchmark_20261019/stage_public_source_roles.py"
    assert inputs["roles"]==roles and job["id"]=="monet-dino-full-public-source-cache-rowwise2m-v1"
    assert job["argv"]==[str(repo/".venv/bin/python"),"-m","experiments.benchmark_20261019.stage_public_source_roles","--manifest",str(manifest_path),"--role-audit",str(audit_path),"--role-audit-sha256",inputs["role_audit"]["sha256"],"--output-dir",str(out),"--roles",*roles,"--block-rows","8192"]
    assert (job["threads"],job["memory_gib"],job["disk_gib"],job["seconds"],job["gpu"],job["is_fit"],job.get("env"))==(4,16,16,900,False,False,{})
    assert job["expected_outputs"]==[str(out/"stage_receipt.json")]+[str(out/(r+s)) for r in roles for s in (".vectors.npy",".row_digests.v16.npy")]
    assert not out.exists() and Path(job["expected_outputs"][0]).parent==out
    for item in [v for v in inputs.values() if isinstance(v,dict) and "path" in v]: assert sha(item["path"])==item["sha256"]
    assert sha(impl)==inputs["implementation"]["sha256"]=="9018959980a4b53659d91aee8e625a3151a21d714db6000db0ea66dec6b1ede8"
    manifest=read(manifest_path); validate_manifest(manifest,require_verified=True)
    assert manifest["dataset_id"]=="monet-dino-full" and manifest["manifest_id"]==inputs["role_manifest"]["manifest_id"]
    assert sha(audit_path)==inputs["role_audit"]["sha256"]
    audit=read(audit_path); assert audit["status"]=="passed" and not audit["failures"] and audit["manifest_sha256"]==sha(manifest_path)
    expected={"dev_queries":4096,"ref_heldout":1000000,"proj_4m":4000000}
    assert {r:manifest["role_sizes"][r] for r in roles}==expected
    for r,n in expected.items():
        for group,key in (("role_arrays","role_array_sha256"),("role_id_arrays","role_id_sha256")):
            p=Path(manifest[group][r]); p=p if p.is_absolute() else manifest_path.parent/p
            assert sha(p)==manifest[key][r]
    source=manifest["source"]; assert source["shape"]==[103816750,1536] and source["dtype"]=="<f2"
    receipt=Path(inputs["full_source_digest_receipt"]["path"]); sidecar=Path(inputs["full_source_row_digests"]["path"])
    assert source["vector_receipt_path"]==str(receipt) and source["vector_receipt_sha256"]==sha(receipt)
    digest_receipt=read(receipt); assert digest_receipt["status"]=="complete"
    assert sha(sidecar)==inputs["full_source_row_digests"]["sha256"]
    with open_verified_store(source) as store: assert list(store.shape)==source["shape"] and store.dtype.str=="<f2"; identity=store.identity
    original_mkdir=Path.mkdir
    class StopBeforeAllocation(Exception): pass
    def no_output(self,*args,**kwargs):
        if self.resolve()==out.resolve(): raise StopBeforeAllocation()
        return original_mkdir(self,*args,**kwargs)
    with patch.object(Path,"mkdir",no_output):
        try: producer.stage_public_source_roles(manifest_path=manifest_path,role_audit_path=audit_path,role_audit_sha256=sha(audit_path),output_dir=out,roles=tuple(roles),block_rows=8192)
        except StopBeforeAllocation: pass
        else: raise AssertionError("stage producer did not reach its output boundary")
    assert not out.exists()
    rows=sum(expected.values()); vector_bytes=rows*1536*2; digest_bytes=rows*16
    return {"schema":"benchmark-manager-full-dino-public-cache-admission-v1","status":"admitted","failures":[],"job":binding(spec_path),"role_manifest":binding(manifest_path),"role_audit":binding(audit_path),"source_identity":identity,"source_digest_receipt":binding(receipt),"full_source_row_digests":binding(sidecar),"producer":binding(impl),"selected_public_rows":rows,"roles":expected,"vector_payload_bytes":vector_bytes,"row_digest_payload_bytes":digest_bytes,"projected_total_payload_bytes":vector_bytes+digest_bytes,"projected_gib":(vector_bytes+digest_bytes)/(1024**3),"resource_estimate":{"host_memory_gib":16,"disk_gib":16,"watchdog_seconds":900,"basis":"512K full-DINO staging measured318.42s, peak RSS1.03GB over2,052,672 rows; 2M stage reads same source store with 2.44x output, budget900s."},"output_directory_created":False,"source_vector_values_read":False,"test_values_read":False,"scope":"Exact original-dtype public dev/ref_heldout/proj_4m cache; row-digest checks happen during actual admitted stage execution."}

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument("--kind",choices=["cache"],required=True); p.add_argument("--root",type=Path,required=True); p.add_argument("--spec",type=Path,required=True); p.add_argument("--output",type=Path,required=True); a=p.parse_args(); assert not a.output.exists(); write(a.output,review(a.root,a.spec))
if __name__=="__main__": main()
