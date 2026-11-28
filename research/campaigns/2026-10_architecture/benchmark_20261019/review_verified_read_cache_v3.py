"""Metadata admission review for the MiniLM 2M public cache-search wrapper.

This reviewer keeps the frozen v2 execution wrapper and search producer. It
only checks the 2M cache contract and the separately admitted direct producer
configuration; it does not read test-role values or launch a search.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from .publish_first_test_gate import binding, read, sha, write


def _same_binding(record: dict) -> bool:
    return binding(record["path"]) == record


def review(root: Path, packet_path: Path, wrapper_job_path: Path,
           base_admission_path: Path, integration_job_path: Path,
           correction_path: Path, output: Path) -> dict:
    from . import projection_search, verified_read_cache_v2 as wrapper

    root = root.resolve()
    assert not output.exists(), "review output must be fresh"
    packet = read(packet_path)
    assert packet["schema"] == "benchmark-minilm2m-verified-read-cache-review-packet-v2"
    for key in ("base_spec", "base_job", "producer_spec", "wrapper_spec", "wrapper_job", "cache",
                "role_manifest", "role_audit", "test_job", "test_correction"):
        if key not in packet:
            raise ValueError(f"packet missing {key}")

    base_spec_record = packet["base_spec"]
    base_job_record = packet["base_job"]
    producer_record = packet["producer_spec"]
    wrapper_record = packet["wrapper_spec"]
    wrapper_job_record = packet["wrapper_job"]
    for record in (base_spec_record, base_job_record, producer_record, wrapper_record, wrapper_job_record):
        if not _same_binding(record):
            raise ValueError(f"staged artifact changed: {record['path']}")
    if Path(wrapper_job_record["path"]).resolve() != wrapper_job_path.resolve():
        raise ValueError("reviewer argument is not the wrapper job bound by the packet")
    base_spec = read(base_spec_record["path"])
    producer_spec = read(producer_record["path"])
    wrapper_spec = read(wrapper_record["path"])
    wrapper_producer_binding = wrapper_spec.get("producer_spec", {})
    if (wrapper_producer_binding.get("path") != producer_record["path"]
            or wrapper_producer_binding.get("sha256") != producer_record["sha256"]
            or wrapper_producer_binding.get("derived_from_path") != base_spec_record["path"]
            or wrapper_producer_binding.get("derived_from_sha256") != base_spec_record["sha256"]):
        raise ValueError("wrapper producer binding does not derive from the admitted direct base spec")
    expected_producer = dict(base_spec)
    expected_producer["output_dir"] = producer_spec.get("output_dir")
    if producer_spec != expected_producer:
        raise ValueError("cache producer config differs from direct base beyond output_dir")
    if Path(base_spec["output_dir"]).exists() or Path(producer_spec["output_dir"]).exists():
        raise FileExistsError("base or wrapper producer output already exists")

    base_job = read(base_job_record["path"])
    repo = Path(__file__).resolve().parents[2]
    if base_job["argv"] != ["/data/latent-basemap/cuml-env/bin/python",
                              str(repo / "experiments/benchmark_20261019/projection_search.py"),
                              str(base_spec_record["path"])]:
        raise ValueError("base job does not invoke the literal frozen producer")
    if (base_job["threads"], base_job["memory_gib"], base_job["disk_gib"],
            base_job["seconds"], base_job["gpu"], base_job["is_fit"]) != (4, 16, 3, 1800, True, False):
        raise ValueError("base job resource envelope differs from reviewed 2M direct-search packet")
    if base_job.get("env") or base_job.get("expected_outputs") != [
            str(Path(base_spec["output_dir"]) / "search_receipt.json")]:
        raise ValueError("base job environment/output contract changed")
    admission = read(base_admission_path)
    if Path(packet["base_source_search_admission"]["path"]).resolve() != base_admission_path.resolve():
        raise ValueError("base admission argument differs from the packet binding")
    if admission.get("status") != "admitted" or admission.get("failures"):
        raise ValueError("direct base source search has not been admitted")
    if admission.get("config") != base_spec_record:
        raise ValueError("base admission does not bind the exact direct source-search config")

    wrapper_job = read(wrapper_job_path)
    if wrapper_job["argv"] != ["/data/latent-basemap/cuml-env/bin/python", "-m",
                               "experiments.benchmark_20261019.verified_read_cache_v2",
                               str(wrapper_record["path"])]:
        raise ValueError("wrapper job does not invoke the pinned v2 cache consumer")
    if (wrapper_job["threads"], wrapper_job["memory_gib"], wrapper_job["disk_gib"],
            wrapper_job["seconds"], wrapper_job["gpu"], wrapper_job["is_fit"]) != (4, 16, 4, 1800, True, False):
        raise ValueError("wrapper job resource envelope differs from the reviewed 2M cache packet")
    if wrapper_job.get("env"):
        raise ValueError("wrapper job may not override execution environment")
    producer_out = Path(producer_spec["output_dir"])
    expected_outputs = [str(producer_out / "search_receipt.json"),
                        str(producer_out / "wrapper_receipt.json")]
    if wrapper_job.get("expected_outputs") != expected_outputs:
        raise ValueError("wrapper job outputs do not match frozen producer/wrapper receipts")

    # Verify the exact retained six-test integration receipt and its source snapshots.
    test_receipt = read(integration_job_path)
    if not _same_binding(packet["test_job"]) or Path(packet["test_job"]["path"]).resolve() != integration_job_path.resolve():
        raise ValueError("integration-test receipt differs from the packet binding")
    if not _same_binding(packet["test_correction"]) or Path(packet["test_correction"]["path"]).resolve() != correction_path.resolve():
        raise ValueError("integration-test correction differs from the packet binding")
    test_spec_path = Path(integration_job_path).parent / "spec.json"
    test_spec = read(test_spec_path)
    test_source = repo / "experiments/benchmark_20261019/tests/test_verified_read_cache_v2.py"
    if sha(test_source) != "363189eb7ddd6cd8db38afc05eded671c4593b03533c9d1ec27cf950dfd2d8be":
        # Correct spelling/hash is checked from the retained job snapshots below;
        # do not bless any changed test implementation.
        raise ValueError("retained six-test source differs from reviewed bytes")
    if test_receipt.get("status") != "complete" or test_receipt.get("returncode") != 0:
        raise ValueError("retained cache-wrapper integration tests did not pass")
    if test_spec.get("gpu") is not False or test_spec.get("env", {}).get(
            "LATENT_MINILM_PUBLIC_CACHE_REVIEW") != packet["cache"]["manager_review_path"]:
        raise ValueError("retained tests do not bind the reviewed full public cache")
    suite = ET.parse(test_receipt["expected_outputs"][0]).getroot().find("testsuite")
    if suite is None or int(suite.attrib.get("tests", -1)) != 6 or any(
            int(suite.attrib.get(k, 0)) for k in ("errors", "failures", "skipped")):
        raise ValueError("retained v2 cache integration suite is not six clean tests")
    if test_receipt.get("spec_sha256") != hashlib.sha256(
            json.dumps(test_spec, sort_keys=True).encode()).hexdigest():
        raise ValueError("retained integration test spec digest mismatch")

    retained = {
        str(test_source): sha(test_source),
        str(repo / "experiments/benchmark_20261019/native_fit.py"):
            "3c6f66ce30f4954e8eac3f1e08fb7024a537e76bd59550491e1149e219d8c99a",
        str(repo / "experiments/benchmark_20261019/verified_read_cache_v2.py"):
            "8c43cf8101363e2a3c6f6d2f360d14b471ec8ceb1175c2216396be9b1f4e06fd",
        str(repo / "experiments/benchmark_20261019/projection_search.py"):
            "b1445c3fbc489717dfaab62972ce2d1accefd1d74378ff8c723581415fca75aa",
    }
    for key in ("source_snapshot_before", "source_snapshot_after"):
        snapshot = read(test_receipt[key]["path"])
        if hashlib.sha256(json.dumps(snapshot["files"], sort_keys=True).encode()).hexdigest() != \
                test_receipt[key]["identity_sha256"]:
            raise ValueError("retained test source snapshot identity mismatch")
        for path, digest in retained.items():
            rel = str(Path(path).relative_to(repo))
            if snapshot["files"].get(rel) != digest or sha(path) != digest:
                raise ValueError(f"retained test snapshot has changed dependency: {rel}")
            if sha(root / "code/objects" / digest) != digest:
                raise ValueError(f"retained content-addressed object missing: {rel}")

    # This call checks the actual cache, manifest, source identity, and role
    # selectors without opening test selectors. It is also the exact verifier
    # used by the frozen execution adapter.
    producer_mod, producer_path, verified_spec, source_store_mod, source_spec, verified, _ = \
        wrapper.verify_packet(wrapper_record["path"], wrapper_spec)
    if producer_mod is not projection_search or Path(producer_mod.__file__).resolve() != \
            Path(wrapper_spec["producer"]["path"]).resolve():
        raise ValueError("wrapper resolved to a different numerical producer")
    manifest = verified["manifest"]
    if manifest.get("dataset_id") != "minilm-mix" or verified_spec.get("role_manifest_id") != \
            manifest.get("manifest_id") or verified_spec["roles"]["train"]["rows"] != 2_000_000:
        raise ValueError("wrong MiniLM 2M role manifest or training size")
    expected_roles = {"dev_queries": (4096, "dev_queries"),
                      "ref_heldout": (1_000_000, "ref_heldout"),
                      "projection": (4_000_000, "proj_4m")}
    if verified_spec["query_roles"] != ["dev_queries", "ref_heldout", "projection"]:
        raise ValueError("public query roles/order differ from the registered search recipe")
    for name, (count, role_name) in expected_roles.items():
        bound = verified_spec["roles"][name]
        if (int(bound["rows"]) != count or bound["manifest_role"] != role_name
                or verified["role_bindings"][role_name]["requested_rows"] != count):
            raise ValueError(f"wrong 2M public role binding: {name}")
    if wrapper_spec.get("cache_roles") != ["dev_queries", "ref_heldout", "proj_4m"]:
        raise ValueError("2M Mini cache must bind exact proj_4m without a prefix alias")
    if not Path(source_store_mod.__file__).is_file() or not source_spec:
        raise ValueError("verified source-store contract did not resolve")
    cache_review = read(packet["cache"]["manager_review_path"])
    if cache_review.get("status") != "passed":
        raise ValueError("Mini 2M all-row cache review is not accepted")
    correction = read(correction_path)
    if correction.get("status") != "passed":
        raise ValueError("retained test execution correction is not accepted")

    result = {
        "schema": "manager-minilm2m-verified-read-cache-review-v2",
        "status": "admitted",
        "failures": [],
        "reviewer": binding(__file__),
        "packet": binding(packet_path),
        "base_spec": binding(base_spec_record["path"]),
        "base_job": binding(base_job_record["path"]),
        "base_admission": binding(base_admission_path),
        "producer_spec": binding(producer_record["path"]),
        "wrapper_spec": binding(wrapper_record["path"]),
        "wrapper_job": binding(wrapper_job_path),
        "cache_review": binding(packet["cache"]["manager_review_path"]),
        "stage_receipt": binding(packet["cache"]["stage_receipt_path"]),
        "role_manifest": binding(packet["role_manifest"]["path"]),
        "role_audit": binding(packet["role_audit"]["path"]),
        "integration_test_job": binding(integration_job_path),
        "integration_test_count": 6,
        "correction_attestation": binding(correction_path),
        "producer": binding(projection_search.__file__),
        "training_rows": 2_000_000,
        "public_cache_rows": 5_004_096,
        "cache_roles": ["dev_queries", "ref_heldout", "proj_4m"],
        "test_role_values_read": False,
        "source_search_launched": False,
        "scope": "Metadata-only 2M Mini cache admission. Frozen v2 wrapper and projection_search remain unchanged; direct base config is separately admitted and cache producer differs only by output_dir.",
    }
    write(output, result)
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "packet", "wrapper-job", "base-job-admission",
                 "integration-job", "correction", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    result = review(a.root, a.packet, a.wrapper_job, a.base_job_admission,
                    a.integration_job, a.correction, a.output)
    print(json.dumps({"status": result["status"], "rows": result["public_cache_rows"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
