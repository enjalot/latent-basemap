"""Stage fresh OA4M N2 witnesses and machine-check the exact metadata diff."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
INV = ROOT / "reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v2.json"
OUT_DIR = ROOT / "jobs/specs/larger-sealed-scalar-witnesses-v4"
OUT_REPORT = ROOT / "reports/score-reviews/openalex4m-N2-witness-replacement-diff-v2.json"
TARGETS = ("ref_train_4m", "ref_heldout_1000000")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_new(path: Path, obj: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def norm(spec: dict) -> dict:
    value = copy.deepcopy(spec)
    value["id"] = "<ID>"
    value["expected_outputs"] = ["<OUTPUT>"]
    argv = value["argv"]
    positions = [i for i, x in enumerate(argv) if x == "--out"]
    if len(positions) != 1:
        raise ValueError("expected exactly one --out")
    argv[positions[0] + 1] = "<OUTPUT>"
    return value


def main() -> None:
    inv = json.loads(INV.read_text())
    rows = [x for x in inv["jobs"] if x["dataset_id"] == "openalex-denseon"
            and x["method"] == "N2" and x["training_rows"] == 4_000_000
            and x["query_role"] == "test_queries" and x["reference_panel"] in TARGETS]
    if {x["reference_panel"] for x in rows} != set(TARGETS):
        raise ValueError("expected precisely two OA4M N2 witness rows")
    records = []
    for row in rows:
        panel = row["reference_panel"]
        parent_path = Path(row["witness_spec"]["path"])
        if sha(parent_path) != row["witness_spec"]["sha256"]:
            raise ValueError(f"parent witness spec SHA mismatch: {parent_path}")
        parent = json.loads(parent_path.read_text())
        if parent["id"] != row["witness_spec"]["id"]:
            raise ValueError("parent witness ID mismatch")
        out = ROOT / "reports/score-reviews/larger-sealed-scalar-witnesses-v4/openalex-denseon/4000000/N2" / f"test_queries__{panel}.json"
        if out.exists():
            raise FileExistsError(out)
        new_id = f"openalex4m-N2-test-{panel}-v3-scalar-witness-v1"
        child = copy.deepcopy(parent)
        child["id"] = new_id
        positions = [i for i, v in enumerate(child["argv"]) if v == "--out"]
        if len(positions) != 1:
            raise ValueError("replacement must retain exactly one --out")
        child["argv"][positions[0] + 1] = str(out)
        child["expected_outputs"] = [str(out)]
        if norm(parent) != norm(child):
            raise AssertionError("scientific argv/resources changed beyond ID/output")
        child_path = OUT_DIR / f"{new_id}.job.json"
        write_new(child_path, child)
        score_summary = Path(row["score_summary"]["path"])
        if not score_summary.is_file():
            raise FileNotFoundError(score_summary)
        records.append({
            "dataset_id": row["dataset_id"], "method": row["method"],
            "training_rows": row["training_rows"], "query_role": row["query_role"],
            "reference_panel": panel,
            "parent_spec": {"path": str(parent_path), "id": parent["id"], "sha256": sha(parent_path)},
            "replacement_spec": {"path": str(child_path), "id": new_id, "sha256": sha(child_path)},
            "changed_fields_only": ["id", "argv[--out]", "expected_outputs"],
            "normalized_parent_sha256": hashlib.sha256(json.dumps(norm(parent), sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "normalized_replacement_sha256": hashlib.sha256(json.dumps(norm(child), sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "scientific_arguments_and_resources_equal": True,
            "expected_output": str(out), "expected_output_absent_at_staging": True,
            "score_spec": row["score_spec"],
            "score_summary": {"path": str(score_summary), "sha256": sha(score_summary)},
        })
    write_new(OUT_REPORT, {
        "schema": "openalex4m-N2-witness-replacement-diff-v2",
        "status": "staged-for-manager-review",
        "parent_inventory": {"path": str(INV), "sha256": sha(INV)},
        "normalization_rule": "Replace only spec.id, the value after argv --out, and expected_outputs with canonical placeholders before comparison.",
        "replacements": records,
    })
    print(json.dumps({"report": str(OUT_REPORT), "sha256": sha(OUT_REPORT), "replacements": records}, indent=2))


if __name__ == "__main__":
    main()
