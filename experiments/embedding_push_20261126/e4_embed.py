"""E4 inputs: Nomic v1.5 embeddings of the first 5,000,000 rows of FineWeb-Edu 120-token (production arm)
and 500-token chunks (favourable arm). fp16 memmaps under e4/<arm>/nomic.f16.npy, resumable.

Before use: round 1/5's Nomic contract (E0) and, for fw500, a row-alignment proof against round 1's
saved Nomic vectors (round 1's reference rows mapped into this campaign's row numbering).
  python -m experiments.embedding_push_20261126.e4_embed --arms fw120 fw500
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402
from experiments.embedding_push_20261126 import ep_data as D  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize  # noqa: E402

TAG = "e4_embed"
OUT = C.EP_ROOT / "e4"
EXPECTED = {"e4.nomic_embed.batch_size": 256, "e4.nomic_embed.call_rows": 65536, "e0.nomic.prefix": "search_document: ",
            "e0.nomic.max_seq_length": 512, "e0.nomic.dtype": "bfloat16", "e4.fw500.n_rows": 5000000, "e4.fw120.n_rows": 5000000}


def r1_to_first5m(S, r1_idx: np.ndarray) -> np.ndarray:
    """Round 1's FineWeb-500 row numbers (Qwen3-prefix order) -> this campaign's (shard order)."""
    from experiments.plato_20261126.p0_audit import list_fw500_aligned_shards
    r1 = list_fw500_aligned_shards(D.settings_r1())
    mine = {f"data-{s['i']:05d}-of-00099": s for s in D.fw_shards(S, "fw500", int(S["e4"]["fw500"]["n_rows"]))}
    out = np.full(len(r1_idx), -1, np.int64)
    for sh in r1:
        m = (r1_idx >= sh["start"]) & (r1_idx < sh["end"])
        if m.any() and sh["stem"] in mine:
            out[m] = mine[sh["stem"]]["start"] + (r1_idx[m] - sh["start"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=["fw120", "fw500"])
    a = ap.parse_args()
    S, sha = C.load_settings()
    C.assert_constants(S, EXPECTED, TAG)
    e0 = C.read_result(C.EP_ROOT / "e0" / "e0_audit.json", sha)
    if not e0.get("complete") or not e0["gate"]["e4_fw120"]:
        raise RuntimeError(f"HARD STOP: E0 gate for E4 not passed: {e0.get('missed_clauses')}")
    cl = e0["clauses"]
    if "fw500" in a.arms and not (cl["jina_median_line"] and cl["jina_per_row_alignment"] and cl["nomic_contract"]):
        raise RuntimeError("HARD STOP: fw500 row alignment not shown in E0")
    C.check_all(TAG)
    p = OUT / "embed_results.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        res.pop(kk, None)
    ec = S["e0"]["nomic"]; bs = int(S["e4"]["nomic_embed"]["batch_size"]); step = int(S["e4"]["nomic_embed"]["call_rows"])
    forecast_h = 0.45 * ("fw120" in a.arms) + 1.8 * ("fw500" in a.arms)
    with C.gpu_lease("ep-e4-embed", f"E4 Nomic v1.5 embeds of 5M rows: {a.arms}", vram_gb=16, job_timeout_s=3 * forecast_h * 3600):
        m = D.load_nomic(ec)
        for arm in a.arms:
            n = int(S["e4"][arm]["n_rows"])
            d = OUT / arm; C.assert_writable(d); d.mkdir(parents=True, exist_ok=True)
            final = d / "nomic.f16.npy"
            if final.exists() and res.get(arm, {}).get("complete"):
                C.log(TAG, f"{arm}: done"); continue
            shards = D.fw_shards(S, arm, n)
            part = d / "nomic.partial.f16.npy"; donef = d / "nomic.done.json"
            arr = np.lib.format.open_memmap(part, mode="r+" if part.exists() else "w+", dtype=np.float16, shape=(n, 768))
            done = int(json.loads(donef.read_text())["rows"]) if donef.exists() else 0
            t0 = time.monotonic(); r0 = done
            C.log(TAG, f"{arm}: {n:,} rows, resume at {done:,}")
            while done < n:
                e = min(n, done + step)
                v = D.st_encode(m, D.texts(shards, np.arange(done, e)), bs, ec["prefix"])
                arr[done:e] = v.astype(np.float16)
                done = e
                if (done // step) % 4 == 0 or done == n:
                    arr.flush(); donef.write_text(json.dumps({"rows": done}))
                C.heartbeat()
                el = time.monotonic() - t0
                C.log(TAG, f"{arm}: {done:,}/{n:,} ({(done - r0) / max(el, 1e-6):.0f} rows/s)")
                C.check_wall(); C.check_kernel_journal()
            arr.flush(); del arr
            os.replace(part, final)
            res[arm] = {"rows": n, "seconds": round(time.monotonic() - t0, 1), "rows_per_s": round((n - r0) / max(time.monotonic() - t0, 1e-6), 1),
                        "batch_size": bs, "complete": True}
            C.write_result(p, res, S, sha)
        del m
    # row-alignment proof for fw500: round 1's saved Nomic reference rows at the mapped row numbers
    if "fw500" in a.arms:
        spl = np.load(f"{S['assets']['r1_p0']}/splits_fw500.npz")
        sel = np.sort(np.random.default_rng(21).choice(len(spl["ref"]), 2000, replace=False))
        mine = r1_to_first5m(S, spl["ref"][sel])
        ok = mine >= 0
        new = l2_normalize(np.load(OUT / "fw500" / "nomic.f16.npy", mmap_mode="r")[mine[ok]].astype(np.float32))
        old = l2_normalize(np.load(f"{S['assets']['r1_p1']}/nomic_fw500/nomic_ref.f16.npy", mmap_mode="r")[sel[ok]].astype(np.float32))
        cs = (new * old).sum(1)
        res["fw500_alignment_vs_round1"] = {"rows": int(ok.sum()), "unmapped": int((~ok).sum()), "cos_min": float(cs.min()), "cos_median": float(np.median(cs)),
                                           "passed": bool(cs.min() >= 0.999 and (~ok).sum() == 0)}
        C.log(TAG, "alignment", json.dumps(res["fw500_alignment_vs_round1"]))
        C.write_result(p, res, S, sha)
        if not res["fw500_alignment_vs_round1"]["passed"]:
            raise RuntimeError("HARD STOP: new Nomic fw500 vectors do not reproduce round 1's at the mapped rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
