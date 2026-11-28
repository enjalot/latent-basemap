"""Copy an admitted aggregate export into the local results page.

Only accepted JSON/CSV artifacts are read. The lightweight viewer keeps exact
values and evidence paths; it does not calculate estimates or intervals.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


def binding(path):
    path = Path(path)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def checked(record):
    assert binding(record["path"]) == record
    return json.loads(Path(record["path"]).read_text())


def publish(admission_path, destination, url_prefix, receipt_path):
    admission = json.loads(admission_path.read_text())
    assert admission["status"] == "passed" and not admission["failures"]
    reviewed = checked(admission["copy_review"])
    assert reviewed["status"] == "passed" and not reviewed["failures"]
    assert reviewed["export"] == admission["export"]
    data = checked(admission["export"])
    assert data["source_snapshot"] == admission["source_snapshot"]
    assert not destination.exists() and not receipt_path.exists()
    destination.mkdir(parents=True)
    copied = []
    for record in admission["artifacts"] + [admission["copy_review"], binding(admission_path)]:
        assert binding(record["path"]) == record
        target = destination / Path(record["path"]).name
        shutil.copyfile(record["path"], target)
        assert binding(target)["sha256"] == record["sha256"]
        copied.append({"source": record, "published": binding(target)})
    snapshot = json.loads((destination / "reviews-snapshot.json").read_text())
    viewer = {
        "schema": "benchmark-accepted-viewer-v1",
        "published_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_utc": snapshot["updated_utc"],
        "export_sha256": admission["export"]["sha256"],
        "source_snapshot_sha256": data["source_snapshot"]["sha256"],
        "score_rows": data["score_rows"],
        "intervals": [r for r in data["accepted_report_intervals"]
                      if r["cohort_dimension"] == "pooled" and r["cohort"] == "__all__"],
        "cells": data["matrix"]["cells"],
        "downloads": {name: url_prefix.rstrip("/") + "/" + name for name in
                      ("accepted-results.json", "accepted-scores.csv", "accepted-report-intervals.csv",
                       "evidence-inventory.json", "matrix-status.json", "reviews-snapshot.json")},
        "claim_policy": data["claim_policy"],
    }
    viewer_path = destination / "viewer.json"
    viewer_path.write_text(json.dumps(viewer, separators=(",", ":")))
    reread = json.loads(viewer_path.read_text())
    assert reread["score_rows"] == data["score_rows"]
    assert reread["cells"] == data["matrix"]["cells"]
    assert len(reread["score_rows"]) == reviewed["score_rows"]
    pointer = {"schema": "benchmark-accepted-pointer-v1", "viewer": url_prefix.rstrip("/") + "/viewer.json",
               "viewer_sha256": binding(viewer_path)["sha256"], "snapshot_utc": viewer["snapshot_utc"],
               "published_utc": viewer["published_utc"]}
    temp = destination.parent / "latest.json.tmp"
    temp.write_text(json.dumps(pointer, indent=2))
    temp.replace(destination.parent / "latest.json")
    result = {"status": "passed", "failures": [], "admission": binding(admission_path),
              "copied_artifacts": copied, "viewer": binding(viewer_path), "pointer": pointer,
              "score_rows": len(viewer["score_rows"]), "pooled_intervals": len(viewer["intervals"]),
              "registered_cells": len(viewer["cells"]), "estimates_recomputed": False}
    with receipt_path.open("x") as stream:
        json.dump(result, stream, indent=2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("admission", "destination", "receipt"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--url-prefix", required=True)
    args = parser.parse_args()
    result = publish(args.admission, args.destination, args.url_prefix, args.receipt)
    print(json.dumps({k: result[k] for k in ("status", "score_rows", "pooled_intervals", "registered_cells")}))
