"""Rule B2 under three readings of "a val-selected intermediate or pre-head layer pair" (CPU only;
reuses results/b2.json and the per-query test arrays in results/b2_perq.npz; nothing refitted).

  frozen      any (layer, pooling) combination except the final-final pair (the freeze's selection)
  no-repool   as frozen, but a model's last block may enter only as its frozen final output (DINOv2
              12/cls); a re-pooled final block (DINOv2 12/mean) is neither intermediate nor pre-head
  literal     both layers intermediate or pre-head: DINOv2 {3, 6, 9}, SigLIP 2 {7..24, 27 pre-head},
              CLIP {3, 6, 9, 12 pre-head}; no final output on either side
The decision uses the most conservative reading whose outcome differs (the literal one), as the
campaign instructions require; all three are reported. Output: results/b2_readings.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402
from experiments.midlayer_bridge_20261126 import br_rules as R  # noqa: E402

TAG = "b2_readings"
FINAL_BLOCK = {"dinov2": "12/", "siglip2": "final/", "clip": "final/"}


def allowed(reading: str, model: str, key: str, fin: dict) -> bool:
    if reading == "frozen":
        return True
    if reading == "no-repool":
        if model == "dinov2" and key.startswith("12/"):
            return key == fin[model]
        return True
    if reading == "literal":
        if model == "dinov2":
            return not key.startswith("12/")
        return not key.startswith("final/")
    raise ValueError(reading)


def main() -> int:
    settings, sha = C.load_settings(TAG)
    b2 = C.read_result(C.OUT_ROOT / "results" / "b2.json", sha)
    pq = np.load(C.OUT_ROOT / "results" / "b2_perq.npz")
    fin = settings["b2"]["final_layer"]
    nb = int(settings["b2"]["n_boot"])
    refs = {"dinov2": "ref_dinov2_final", "siglip2": "ref_siglip2_final"}
    out = {}
    for reading in ("frozen", "no-repool", "literal"):
        per_pair = {}
        for a, b in settings["b2"]["rule_pairs"]:
            pn = f"{a}~{b}"
            per_pair[pn] = {}
            for s, sR in b2["seeds"].items():
                grid = sR["pairs"][pn]["grid"]
                cands = [c for c in grid if c != f"{fin[a]}|{fin[b]}" and allowed(reading, a, c.split("|")[0], fin) and allowed(reading, b, c.split("|")[1], fin)]
                sel = max(cands, key=lambda c: grid[c]["val"]["min_A400"])
                ka, kb = sel.split("|")
                guards = {}
                for m, k in ((a, ka), (b, kb)):
                    for rm, rkey in refs.items():
                        if rm == m:
                            continue
                        guards[f"{m}:{k} vs {rm}-final"] = (sR["spaces"][f"{m}/{k}"][rkey], sR["spaces"][f"{m}/{fin[m]}"][rkey])
                cand = {"dirs": {d: {"A400": pq[f"s{s}/{pn}/{sel}/{d}/A400"]} for d in ("ab", "ba")}}
                fnl = {"dirs": {d: {"A400": pq[f"s{s}/{pn}/{fin[a]}|{fin[b]}/{d}/A400"]} for d in ("ab", "ba")}}
                r = R.b2_seed(cand, fnl, guards, settings["b2"]["rule"], nb, int(s))
                r["selected"] = sel
                per_pair[pn][s] = r
        out[reading] = {"per_pair_seed": per_pair, "outcome": R.b2_rule(per_pair)}
        C.log(TAG, reading, json.dumps(out[reading]["outcome"]), {pn: [v["selected"] for v in d.values()] for pn, d in per_pair.items()})
    order = ["literal", "no-repool", "frozen"]
    decide = next(r for r in order)  # the most conservative reading decides
    out["deciding_reading"] = decide
    out["met"] = out[decide]["outcome"]["met"]
    out["readings_agree"] = len({out[r]["outcome"]["met"] for r in order}) == 1
    C.write_result(C.OUT_ROOT / "results" / "b2_readings.json", out, sha)
    C.log(TAG, f"deciding reading {decide}: met {out['met']}; readings agree {out['readings_agree']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
