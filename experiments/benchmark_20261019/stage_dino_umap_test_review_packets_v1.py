"""Stage Full/PCA DINO UMAP sealed-score review packets after witnesses finish."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

R = Path("/data2/latent-basemap-research/benchmark-20261019")
WITNESS_IMPL = "61caf6f9376b80e48c8e68c9a839f43fd995ddc9b9ad3a84aaf1c0c8135a0d7c"
METHODS = ("U2-d", "U2-n60")
DATASETS = ("monet-dino-full", "monet-dino-pca768")
PANELS = ("ref-train-512k", "ref_heldout_1000000", "train_union_proj_3x")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict:
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def read(path: Path):
    return json.loads(Path(path).read_text())


def write_new(path: Path, value: dict) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def score_records(dataset: str, method: str, panel: str, retry_pub: Path | None):
    if dataset == "monet-dino-pca768" and method == "U2-n60" and panel == "train_union_proj_3x":
        if retry_pub is None:
            raise ValueError("PCA U2-n60 union must bind its replacement publication")
        pub_path = retry_pub
    else:
        pub_path = R / f"test-gates/{dataset}-rowwise512k-{method}-score-v2/publication.json"
    publication = read(pub_path)
    matched = []
    for jobref in publication["jobs"]:
        spec = read(Path(jobref["path"]))
        argv = spec["argv"]
        cfg = json.loads(argv[argv.index("--config") + 1])
        if cfg.get("reference_panel") == panel:
            out = Path(argv[argv.index("--out") + 1]) / "summary.json"
            receipt = R / "jobs" / spec["id"] / "receipt.json"
            matched.append((pub_path, jobref, spec, out, receipt))
    if len(matched) != 1:
        raise ValueError(f"expected one {dataset}/{method}/{panel} score under {pub_path}, got {len(matched)}")
    return matched[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--retry-publication", type=Path,
                   default=R / "test-gates/monet-dino-pca768-rowwise512k-U2-n60-score-retry-v4/publication.json")
    p.add_argument("--out-index", type=Path,
                   default=R / "reports/score-reviews/dino-umap-test-review-packet-index-v1.json")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = p.parse_args()
    inv_path = R / "reports/score-reviews/pilot-umap-sealed-witness-inventory-v1.json"
    witness_inv = read(inv_path)
    staged = []
    for dataset in args.datasets:
        for method in args.methods:
            witness_by_panel = {
                e["reference_panel"]: e for e in witness_inv["entries"]
                if e["dataset_id"] == dataset and e["method"] == method
            }
            if len(witness_by_panel) != 3:
                raise ValueError(f"missing witness plan for {dataset}/{method}")
            panel_inputs = []
            exec_entries = []
            publications: dict[str, list[dict]] = {}
            for panel in PANELS:
                pub_path, jobref, spec, summary, score_receipt = score_records(
                    dataset, method, panel, args.retry_publication
                )
                e = witness_by_panel[panel]
                if dataset == "monet-dino-pca768" and method == "U2-n60" and panel == "train_union_proj_3x":
                    witness_spec = R / "jobs/specs/monet-dino-pca768-rowwise512k-U2-n60-test-witness-retry-v4.job.json"
                    witness_job = read(witness_spec)
                    witness_id = witness_job["id"]
                    witness_output = Path(witness_job["expected_outputs"][0])
                else:
                    witness_spec = Path(e["witness_spec"])
                    witness_id = e["witness_job_id"]
                    witness_output = Path(e["witness_output"])
                witness_receipt = R / "jobs" / witness_id / "receipt.json"
                score_exec = read(score_receipt) if score_receipt.exists() else None
                witness_exec = read(witness_receipt) if witness_receipt.exists() else None
                if not summary.is_file() or not witness_output.is_file():
                    raise FileNotFoundError(f"score/witness output pending: {dataset}/{method}/{panel}")
                for label, rec, path in (("score", score_exec, score_receipt),
                                         ("witness", witness_exec, witness_receipt)):
                    if rec is None or rec.get("status") != "complete" or rec.get("returncode") != 0:
                        raise ValueError(f"{label} execution incomplete: {path}")
                arithmetic = R / f"reports/score-reviews/{dataset}-512k-{method}-test-{panel}-arithmetic-v1.json"
                panel_inputs.append({"summary": bind(summary), "witness": bind(witness_output),
                                     "arithmetic_output": str(arithmetic)})
                publications.setdefault(str(pub_path), []).append({
                    "query_role": "test_queries", "reference_panel": panel,
                    "score": {"id": spec["id"], "receipt_path": str(score_receipt),
                              "receipt_sha256": sha(score_receipt), "spec_path": jobref["path"],
                              "spec_sha256": jobref["sha256"], "summary_path": str(summary),
                              "summary_sha256": sha(summary)},
                    "witness": {"id": witness_id, "output_path": str(witness_output),
                                "output_sha256": sha(witness_output), "receipt_path": str(witness_receipt),
                                "receipt_sha256": sha(witness_receipt), "spec_path": str(witness_spec),
                                "spec_sha256": sha(witness_spec)},
                })

            bundle_output = R / f"reports/score-reviews/{dataset}-{method}-test-bundle-review-v1.json"
            bundle_input = R / f"reports/score-reviews/{dataset}-{method}-test-bundle-review-v1.inputs.json"
            write_new(bundle_input, {"campaign_root": str(R), "output": str(bundle_output),
                                     "reviewed_witness_implementation_sha256": [WITNESS_IMPL],
                                     "panels": panel_inputs})
            exec_packets = []
            for i, (publication_path, entries) in enumerate(sorted(publications.items()), 1):
                inventory = R / f"reports/score-reviews/{dataset}-{method}-test-score-execution-inventory-v1-pub{i}.json"
                request = R / f"reports/score-reviews/{dataset}-{method}-test-score-execution-request-v1-pub{i}.json"
                write_new(inventory, {"schema": "benchmark-score-execution-inventory-v1",
                                      "status": "complete", "dataset_id": dataset, "entries": entries})
                write_new(request, {"packets": [{"inventory": str(inventory),
                                                   "score_publication": publication_path,
                                                   "reviews": {method: {"arithmetic": str(bundle_output)}}}]})
                exec_packets.append({"publication": bind(Path(publication_path)),
                                     "inventory": bind(inventory), "request": bind(request),
                                     "panels": [e["reference_panel"] for e in entries]})
            staged.append({"dataset": dataset, "method": method, "panel_count": len(panel_inputs),
                           "bundle_input": bind(bundle_input), "bundle_output": str(bundle_output),
                           "execution_packets": exec_packets})
    write_new(args.out_index, {"schema": "dino-umap-test-review-packet-index-v1",
                               "status": "staged", "witness_inventory": bind(inv_path),
                               "methods": staged})
    print(json.dumps(bind(args.out_index), indent=2))


if __name__ == "__main__":
    main()
