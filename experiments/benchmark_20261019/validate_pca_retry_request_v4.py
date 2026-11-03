"""Metadata-only validation for the replacement PCA U2-n60 union score request."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--request", required=True, type=Path)
    p.add_argument("--parent-request", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    request = read(args.request)
    parent = read(args.parent_request)
    assert request["schema"] == parent["schema"] == "benchmark-sealed-test-score-request-draft-v1"
    assert len(request["contexts"]) == len(request["spec_drafts"]) == 3
    assert [x["context"]["reference_panel"] for x in request["contexts"]] == [
        "ref-train-512k", "ref_heldout_1000000", "train_union_proj_3x"
    ]
    assert request["dataset"] == "monet-dino-pca768" and request["method"] == "U2-n60"
    assert request["training_rows"] == 524288

    allowed_request_keys = {
        "request_version", "status", "spec_drafts", "contexts", "supersedes_request", "retry_note"
    }
    for key in parent:
        if key not in allowed_request_keys:
            assert request[key] == parent[key], key
    for old, new in zip(parent["contexts"], request["contexts"]):
        assert {k: v for k, v in old.items() if k != "grant_id"} == {
            k: v for k, v in new.items() if k != "grant_id"
        }

    repo = Path(__file__).resolve().parents[2]
    drafts = []
    outputs = []
    for parent_name, name, panel in zip(
        parent["spec_drafts"], request["spec_drafts"],
        ("ref-train-512k", "ref_heldout_1000000", "train_union_proj_3x"),
    ):
        old_path = args.parent_request.parent / f"{parent_name}.json"
        new_path = args.request.parent / f"{name}.json"
        old, new = read(old_path), read(new_path)
        assert old["scheduler_template"]["threads"] == new["scheduler_template"]["threads"] == 1
        assert old["scheduler_template"]["memory_gib"] == new["scheduler_template"]["memory_gib"] == 2
        assert old["scheduler_template"]["gpu"] is new["scheduler_template"]["gpu"] is False
        a, b = old["argv"], new["argv"]
        assert a[:3] == b[:3]
        assert len(a[3:]) % 2 == len(b[3:]) % 2 == 0
        allowed_flags = {"--out", "--test-gate-path", "--test-gate-sha256", "--test-gate-grant"}
        normalized_a, normalized_b = a.copy(), b.copy()
        allowed_values = {
            "--out": "OUT",
            "--test-gate-path": "GATE",
            "--test-gate-sha256": "GATE_SHA",
            "--test-gate-grant": "GRANT",
        }
        for argv in (normalized_a, normalized_b):
            for flag, value in allowed_values.items():
                argv[argv.index(flag) + 1] = value
        assert normalized_a == normalized_b, panel
        assert new["id"] == name
        assert new["scheduler_template"]["expected_output"] == str(
            Path(new["argv"][new["argv"].index("--out") + 1]) / "summary.json"
        )
        out = Path(new["argv"][new["argv"].index("--out") + 1])
        campaign_scores = Path("/data2/latent-basemap-research/benchmark-20261019/scores-test-v2") / request["dataset"]
        assert out.resolve().is_relative_to(campaign_scores.resolve())
        assert not out.exists() and not Path(new["scheduler_template"]["expected_output"]).exists()
        config = json.loads(new["argv"][new["argv"].index("--config") + 1])
        assert config["reference_panel"] == panel
        assert config["dataset_id"] == request["dataset"]
        assert config["method"] == request["method"]
        assert config["training_rows"] == request["training_rows"]
        assert new["argv"][new["argv"].index("--test-gate-grant") + 1] == request["contexts"][len(drafts)]["grant_id"]
        drafts.append({"path": str(new_path), "sha256": sha(new_path), "id": new["id"]})
        outputs.append({"panel": panel, "path": new["scheduler_template"]["expected_output"], "absent": True})

    failed_path = Path(request["retry_note"]["interrupted_job_receipt"]["path"])
    failed = read(failed_path)
    assert sha(failed_path) == request["retry_note"]["interrupted_job_receipt"]["sha256"]
    assert failed["returncode"] == -15 and failed["status"] == "failed"
    assert failed["wall_seconds"] == 58.74293901398778
    assert request["retry_note"]["execute_only_panel"] == "train_union_proj_3x"
    result = {
        "schema": "pca-umap-retry-request-metadata-preflight-v1",
        "status": "passed",
        "request": {"path": str(args.request), "sha256": sha(args.request)},
        "parent_request": {"path": str(args.parent_request), "sha256": sha(args.parent_request)},
        "drafts": drafts,
        "outputs": outputs,
        "interrupted_receipt": {"path": str(failed_path), "sha256": sha(failed_path),
                                "wall_seconds": failed["wall_seconds"], "cpu_seconds": failed["cpu_seconds"]},
        "checked": {"three_context_standard_schema": True, "scientific_argv_unchanged": True,
                    "only_union_retry_executed": False, "source_vectors_read": False},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
