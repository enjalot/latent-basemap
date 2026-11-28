"""Score a jina multilingual ladder arm on the sealed multilingual eval-common (owner via overseer 2026-09-08).
CPU-projectable (score f_theta, NEVER Z), OFF-FLOCK. Reuses eval_common.recall_at_B/_project (tested); the only
change is the COHORT key = LANGUAGE (val_cohort.npy) and no T&C (no diagnostic sample in this seal — the decision
instrument here is per-LANGUAGE reception recall@15 at fixed B=250/2000, the coverage question).

Metrics: recall(k=15,B) = mean_q |H_15(q) ∩ M_B(q)| / 15 — H_15 = the val query's jina-768 15-NN among the balanced
reference (sealed truth); M_B = the B nearest REFERENCE map points to the query's PROJECTED coord. Per-LANGUAGE
cohort + worst-cohort + micro + query-bootstrap CI, both budgets. Saves per-query per-cohort recall arrays (.npz) so
the proportional-vs-balanced comparison is a PAIRED per-query diff later.

Usage: eval_common_multilingual.py --ckpt <model.pt> --label <arm> [--device cpu] [--out <json>]
"""
import argparse, json, time, os
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as EC

SEAL = Path("/data2/monet/eval-common-multilingual")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--label", default="arm")
    ap.add_argument("--device", default="cpu"); ap.add_argument("--out")
    a = ap.parse_args()
    ref_hd = np.asarray(np.load(SEAL / "ref_hd.f16.npy"), np.float32)
    val_hd = np.asarray(np.load(SEAL / "val_hd.f16.npy"), np.float32)
    truth_val = np.load(SEAL / "truth_val.npy")
    val_cohort = np.load(SEAL / "val_cohort.npy", allow_pickle=True)

    t0 = time.time()
    ref_coords = EC._project(a.ckpt, ref_hd, a.device)
    val_coords = EC._project(a.ckpt, val_hd, a.device)
    r = EC.recall_at_B(ref_coords, val_coords, truth_val, val_cohort)   # per-cohort keyed by language

    # persist per-query arrays for the paired arm-vs-arm diff, then strip from the JSON report
    perq = {f"B{B}": r[f"recall@k15_B{B}"]["_per_q"] for B in EC.BUDGETS}
    outdir = Path(a.ckpt).parent
    np.savez(outdir / "ml-eval-perq.npz", val_cohort=val_cohort.astype(str),
             **{k: v for k, v in perq.items()})
    for B in EC.BUDGETS:
        r[f"recall@k15_B{B}"].pop("_per_q", None)
    out = {"schema": "eval-common-multilingual-score-2026-09-09", "label": a.label, "seal": str(SEAL),
           "n_val": int(val_hd.shape[0]), "n_ref": int(ref_hd.shape[0]), "n_cohorts": int(len(set(val_cohort.tolist()))),
           **r, "score_wall_s": round(time.time() - t0, 1),
           "note": "per-LANGUAGE reception recall@15 at fixed B over the balanced multilingual reference (jina-768 "
                   "truth). f_theta scored, never Z. Coverage aim: does the balanced draw lift rare-lang cohorts "
                   "without EN paying >0.01 (paired per-query diff via ml-eval-perq.npz)."}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    else:
        (outdir / "ml-eval-score.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
