"""Derive two fresh OA4M N2 witness specs, changing identity/output only."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
INV = ROOT / "reports/score-reviews/larger-sealed-scalar-witness-job-inventory-v2.json"
OUT_DIR = ROOT / "jobs/specs/larger-sealed-scalar-witnesses-v3"
OUT_REPORT = ROOT / "reports/score-reviews/openalex4m-N2-witness-replacement-diff-v1.json"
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


def main() -> None:
    inv = json.loads(INV.read_text())
    source_rows = [x for x in inv["jobs"] if x["dataset_id"] == "openalex-denseon"
                   and x["method"] == "N2" and x["training_rows"] == 4_000_000
                   and x["query_role"] == "test_queries" and x["reference_panel"] in TARGETS]
    if {x["reference_panel"] for x in source_rows} != set(TARGETS):
        raise ValueError("expected exactly the two authorized OA4M N2 witness entries")

    records = []
    for row in source_rows:
        panel = row["reference_panel"]
        parent_path = Path(row["witness_spec"]["path"])
        if sha(parent_path) != row["witness_spec"]["sha256"]:
            raise ValueError(f"parent witness spec hash mismatch: {parent_path}")
        parent = json.loads(parent_path.read_text())
        if parent["id"] != row["witness_spec"]["id"]:
            raise ValueError("parent witness id mismatch")
        output = ROOT / "reports/score-reviews/larger-sealed-scalar-witnesses-v3/openalex-denseon/4000000/N2" / f"test_queries__{panel}.json"
        if output.exists():
            raise FileExistsError(output)
        new_id = f"openalex4m-N2-test-{panel}-v2-scalar-witness-v1"
        child = copy.deepcopy(parent)
        child["id"] = new_id
        argv = child["argv"]
        indices = [i for i, v in enumerate(argv) if v == "--out"]
        if len(indices) != 1:
            raise ValueError("parent witness command must have exactly one --out")
        argv[indices[0] + 1] = str(output)
        child["expected_outputs"] = [str(output)]
        child_path = OUT_DIR / f"{new_id}.job.json"
        write_new(child_path, child)
        records.append({
            "dataset_id": row["dataset_id"], "method": row["method"],
            "training_rows": row["training_rows"], "query_role": row["query_role"],
            "reference_panel": panel,
            "parent_spec": {"path": str(parent_path), "sha256": sha(parent_path), "id": parent["id"]},
            "replacement_spec": {"path": str(child_path), "sha256": sha(child_path), "id": new_id},
            "changed_fields_only": ["id", "argv[--out]", "expected_outputs"],
            "scientific_arguments_identical": True,
            "resources_identical": True,
            "expected_output": str(output),
            "expected_output_absent_at_staging": not output.exists(),
            "score_spec": row["score_spec"],
            "score_summary": {"path": row["score_summary"]["path"], "sha256": sha(Path(row["score_summary"]["path"]))},
        })
    write_new(OUT_REPORT, {
        "schema": "openalex4m-N2-witness-replacement-diff-v1",
        "status": "staged-for-manager-review",
        "parent_inventory": {"path": str(INV), "sha256": sha(INV)},
        "replacements": records,
        "note": "Only scheduler identity and output destination fields differ from admitted witness specs; score summaries, inputs, implementation, and numerical command arguments are unchanged.",
    })
    print(json.dumps({"report": str(OUT_REPORT), "sha256": sha(OUT_REPORT), "specs": records}, indent=2))


if __name__ == "__main__":
    main()
