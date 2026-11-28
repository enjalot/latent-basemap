"""Stage a fresh standard sealed-score request for the OA2M U2-n60 union retry.

Metadata only: the existing calculation, data and method lineage are copied
exactly. The root publisher decides whether to issue a new gate. Only the new
union operation is intended to execute; the other two contexts are included
because the standard publisher validates the complete three-panel request.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path("/data2/latent-basemap-research/benchmark-20261019")
METHOD = "U2-n60"
BASE = ROOT / "jobs/drafts/openalex-rowwise2m-U2-n60-test-score-request-v2.json"
OUT_DIR = ROOT / "jobs/drafts/openalex-rowwise2m-U2-n60-union-retry-v1"
REQUEST_OUT = OUT_DIR / "request-v1.json"
INDEX_OUT = ROOT / "reports/score-reviews/openalex2m-U2-n60-union-retry-staging-v1.json"
PANELS = (
    "ref_train_2m",
    "ref_heldout_1000000",
    "train_union_proj_3x_2m",
)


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


def arg_value(argv: list[str], flag: str) -> str:
    i = argv.index("--" + flag)
    return argv[i + 1]


def set_arg(argv: list[str], flag: str, value: str) -> None:
    name = "--" + flag
    positions = [i for i, item in enumerate(argv) if item == name]
    if len(positions) != 1:
        raise ValueError(f"expected one {name}; got {len(positions)}")
    argv[positions[0] + 1] = value


def main() -> None:
    base = json.loads(BASE.read_text())
    if base.get("method") != METHOD or base.get("training_rows") != 2_000_000:
        raise ValueError("unexpected parent request")
    if [c["context"]["reference_panel"] for c in base["contexts"]] != list(PANELS):
        raise ValueError("parent request panel order changed")

    contexts = []
    drafts = []
    entries = []
    old_names = dict(zip(PANELS, base["spec_drafts"], strict=True))
    for panel in PANELS:
        context = next(c for c in base["contexts"] if c["context"]["reference_panel"] == panel)
        context = copy.deepcopy(context)
        grant = f"openalex2m-U2-n60-test-{panel}-retry-v1"
        context["grant_id"] = grant
        contexts.append(context)

        old_path = ROOT / "jobs/drafts" / f"{old_names[panel]}.json"
        old = json.loads(old_path.read_text())
        draft = copy.deepcopy(old)
        draft_id = f"openalex-rowwise2m-U2-n60-test-{panel}-retry-v1"
        draft["id"] = draft_id
        draft["status"] = "draft-awaiting-root-gate"
        draft["context"] = copy.deepcopy(context["context"])
        argv = draft["argv"]
        set_arg(argv, "test-gate-grant", grant)
        set_arg(argv, "test-gate-path", "PENDING_ROOT_GATE")
        set_arg(argv, "test-gate-sha256", "PENDING_ROOT_GATE_SHA")
        set_arg(argv, "code-id", f"openalex-rowwise2m-U2-n60-test-retry-v1-{panel}")
        retry_out = ROOT / "scores-test-v2/openalex-denseon/2m/U2-n60/test-request-retry-v1" / panel
        if retry_out.exists():
            raise FileExistsError(retry_out)
        set_arg(argv, "out", str(retry_out))
        tmpl = draft["scheduler_template"]
        tmpl["expected_output"] = str(retry_out / "summary.json")
        # The two panels already have successful score outputs and are not to
        # be rerun. Their fresh drafts retain the ordinary watchdog; the one
        # timed-out union retry receives the specifically requested 3600s.
        tmpl["seconds"] = 3600 if panel == "train_union_proj_3x_2m" else 1800
        new_draft_path = OUT_DIR / f"{draft_id}.json"
        write_new(new_draft_path, draft)
        drafts.append(new_draft_path)
        entries.append({
            "panel": panel,
            "grant_id": grant,
            "draft": {"path": str(new_draft_path), "sha256": sha(new_draft_path)},
            "score_output": str(retry_out / "summary.json"),
            "watchdog_seconds": tmpl["seconds"],
            "execution_intent": "retry_union_only" if panel == "train_union_proj_3x_2m" else "publish_only_do_not_execute",
        })

    request = copy.deepcopy(base)
    request.update({
        "request_version": 3,
        "status": "draft-awaiting-root-review",
        "execution_authorized": False,
        "contexts": contexts,
        "spec_drafts": [p.stem for p in drafts],
        "root_action_requested": (
            "Review and publish fresh standard score grants for all three contexts; "
            "authorize execution only for the train_union_proj_3x_2m retry. "
            "The ref_train_2m and ref_heldout_1000000 contexts must not be rerun."
        ),
        "selection_policy": (
            "Retry only the previously timed-out train_union_proj_3x_2m panel using "
            "the unchanged accepted U2-n60 calculation and lineage; retain the two "
            "already-completed panel results without rerunning them."
        ),
        "retry_of": {
            "job_id": "openalex2m-U2-n60-test-train_union_proj_3x_2m-v1",
            "receipt_path": str(ROOT / "jobs/openalex2m-U2-n60-test-train_union_proj_3x_2m-v1/receipt.json"),
            "receipt_sha256": sha(ROOT / "jobs/openalex2m-U2-n60-test-train_union_proj_3x_2m-v1/receipt.json"),
            "reason": "1802.11s watchdog timeout; no summary output was produced",
        },
    })
    write_new(REQUEST_OUT, request)
    index = {
        "schema": "openalex2m-U2-n60-union-retry-staging-v1",
        "status": "draft-awaiting-root-review",
        "parent_request": {"path": str(BASE), "sha256": sha(BASE)},
        "request": {"path": str(REQUEST_OUT), "sha256": sha(REQUEST_OUT)},
        "entries": entries,
        "execution_authorized": False,
        "scientific_inputs_unchanged": True,
    }
    write_new(INDEX_OUT, index)
    print(json.dumps({"request": index["request"], "index": {"path": str(INDEX_OUT), "sha256": sha(INDEX_OUT)}}, indent=2))


if __name__ == "__main__":
    main()
