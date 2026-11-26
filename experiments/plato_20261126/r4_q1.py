"""Plato round 4, Q1: text the captioner did not write (measurement, conditional).

Step 1 (this machine only, nothing downloaded): scan every table/metadata file under /data2/monet
(and extra candidate paths passed on the command line) for text-like fields; join what exists to
the 100,000 held-out captioned images; count per source with a word-length distribution.
Step 2 runs only if >= 5,000 held-out rows have such text (not implemented here: it raises, so a
positive finding cannot silently fall through to the fallback).
Step 3 (fallback): round 3's room-name results (V2, both translators, three seeds) broken down by
name length (words) and by room size (members). Read from round 3's per-name arrays; no GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r4_common as R  # noqa: E402
from experiments.plato_20261126.plato_metrics import bootstrap_mean_ci  # noqa: E402

TAG = "r4_q1"
OUT = R.R4_ROOT / "q1"
MONET = Path("/data2/monet")
TEXT_RX = re.compile(r"(caption|text|alt|title|prompt|desc|tag|sentence|label|name)", re.I)
EXPECTED = {
    "r4.q1.min_rows_for_step2": 5000,
    "r4.q1.name_len_bins": [[1, 2], [3, 3], [4, 4], [5, 6], [7, 100]],
    "r4.q1.room_size_quantiles": 4,
    "stats.query_n_boot": 1000,
}
SKIP_DIRS = {"pool-20m-thumbs256"}  # image files only
# Per-row fields on disk whose writer is known (checked by opening the files, 2026-11-26). Any other
# text-like per-row field is a hard stop for inspection, never silently skipped.
KNOWN_AUTHORS = {
    "caption_florence-2-large": "Florence-2 (the captioner)",
    "cluster_name": "cluster label of a 1M-image UMAP (one label per cluster, not per image; writer not recorded on disk, title-case topic phrases)",
    "cluster_id": "integer cluster id (not text)",
    "sscd_cluster_id": "integer cluster id (not text)",
}


def scan(paths: list[Path]) -> dict:
    import pyarrow.parquet as pq
    found, n_files, by_ext = [], 0, {}
    seen_schemas: dict[str, list[str]] = {}
    for root in paths:
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in SKIP_DIRS]
            for fn in fns:
                p = Path(dp) / fn
                ext = p.suffix.lower()
                by_ext[ext] = by_ext.get(ext, 0) + 1
                n_files += 1
                try:
                    if ext == ".parquet":
                        names = pq.read_schema(p).names
                        key = ",".join(names)
                        seen_schemas.setdefault(key, []).append(str(p))
                        hits = [c for c in names if TEXT_RX.search(c)]
                        if hits:
                            found.append({"path": str(p), "kind": "parquet column", "fields": hits})
                    elif ext in (".json", ".jsonl") and p.stat().st_size < 64 * 1024 ** 2:
                        txt = p.read_text(errors="replace")
                        keys = set(re.findall(r'"([A-Za-z_][\w\-]*)"\s*:', txt))
                        hits = sorted(k for k in keys if TEXT_RX.search(k))
                        if hits:
                            found.append({"path": str(p), "kind": "json key", "fields": hits})
                    elif ext == ".npz":
                        z = np.load(p, allow_pickle=False)
                        hits = [k for k in z.files if TEXT_RX.search(k)]
                        if hits:
                            found.append({"path": str(p), "kind": "npz key", "fields": hits,
                                          "dtypes": {k: str(z[k].dtype) for k in hits}})
                    elif ext in (".csv", ".tsv", ".txt") and p.stat().st_size < 64 * 1024 ** 2:
                        head = p.read_text(errors="replace")[:4096].splitlines()[:1]
                        hits = [h for h in head if TEXT_RX.search(h)]
                        if hits:
                            found.append({"path": str(p), "kind": "text header", "fields": hits})
                except Exception as exc:  # recorded, never skipped silently
                    found.append({"path": str(p), "kind": "unreadable", "error": repr(exc)[:200]})
    schemas = {k: {"n_files": len(v), "example": v[0]} for k, v in seen_schemas.items()}
    return {"n_files": n_files, "by_ext": by_ext, "text_like": found, "parquet_schemas": schemas}


def heldout_urls(held) -> dict:
    """How many held-out rows have a source URL at all (URLs are not alt-text; counted, not used)."""
    import pyarrow.parquet as pq
    pool_rows = np.load(R.R1_ROOT / "cache" / "monet250k_pool20m_row_idx.i64.npy")
    sp = np.load(R.R1_ROOT / "p5_pre" / "monet250k_split.npz")
    rows = pool_rows[sp["test_idx"]]
    shard = np.load(MONET / "pool-20m" / "prov_shard_idx.npy", mmap_mode="r")[rows]
    local = np.load(MONET / "pool-20m" / "prov_local_row.npy", mmap_mode="r")[rows]
    has = np.zeros(len(rows), bool)
    for s in np.unique(shard):
        f = MONET / "pool-20m-urls" / "shards" / f"{int(s):04d}.parquet"
        if not f.exists():
            continue
        t = pq.read_table(f).to_pandas()
        if "url" not in t.columns:
            continue
        m = dict(zip(t["local_row"].to_numpy(), t["url"].to_numpy()))
        sel = np.flatnonzero(shard == s)
        has[sel] = [isinstance(m.get(int(l)), str) and len(m.get(int(l))) > 0 for l in local[sel]]
    src = held["source"].to_numpy()
    return {"n_with_url": int(has.sum()), "by_source": {s: {"n": int((src == s).sum()), "with_url": int(has[src == s].sum())} for s in np.unique(src)}}


def fallback(settings) -> dict:
    from experiments.plato_20261126.r3_map19 import MAP
    from experiments.plato_20261126.r3_v2 import load_world_names
    cfg = settings["r4"]["q1"]
    n_boot = int(settings["stats"]["query_n_boot"])
    n_map = len(np.load(MAP / "rows.npy", mmap_mode="r"))
    names, wl2, wcnt = load_world_names(n_map)
    z = np.load(R.R3_ROOT / "v2" / "v2_names_perq.npz")
    nw = np.array([len(n.split()) for n in names])
    size = wcnt.astype(np.int64)
    qs = np.quantile(size, np.linspace(0, 1, int(cfg["room_size_quantiles"]) + 1))
    size_bin = np.clip(np.searchsorted(qs[1:-1], size, side="right"), 0, int(cfg["room_size_quantiles"]) - 1)
    measures = ["world_room", "world_six", "e150_six", "l2_six"]
    tr = {t: [k.split("__")[0] for k in z.files if k.startswith(t + "-s") and k.endswith("__world_room")] for t in ("base", "aug")}
    out = {"n_names": len(names), "name_words": {"min": int(nw.min()), "median": float(np.median(nw)), "max": int(nw.max())},
           "room_size_quantile_edges": [float(x) for x in qs], "by_length": {}, "by_size": {}, "all": {}}
    groups = {"by_length": [(f"{a}-{b}" if a != b else f"{a}", (nw >= a) & (nw <= b)) for a, b in cfg["name_len_bins"]],
              "by_size": [(f"q{i + 1} ({int(qs[i])}-{int(qs[i + 1])} rows)", size_bin == i) for i in range(int(cfg["room_size_quantiles"]))]}
    for t, arms in tr.items():
        out["all"][t] = {m: [float(100 * z[f"{a}__{m}"].mean()) for a in sorted(arms)] for m in measures}
        for g, bins in groups.items():
            for label, mask in bins:
                rec = out[g].setdefault(label, {"n": int(mask.sum())})
                rec[t] = {m: [float(100 * z[f"{a}__{m}"][mask].mean()) for a in sorted(arms)] for m in measures}
    ctrl = [k.split("__")[0] for k in z.files if k.startswith("ctrl-shuffled-names") and k.endswith("__world_room")]
    out["control"] = {c: {m: float(100 * z[f"{c}__{m}"].mean()) for m in measures} for c in ctrl}
    # mass: share of map rows in the target (the named room / its six; the plurality map room's six)
    out["seeds_order"] = {t: sorted(a) for t, a in tr.items()}
    out["mass_share_by_size_world_room_pct"] = {label: float(100 * (wcnt[mask] / n_map).mean()) for label, mask in groups["by_size"]}
    _ = n_boot
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    settings, sha = R.load_r4_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    R.check_all(TAG)
    import pandas as pd
    t0 = time.monotonic()
    held = pd.read_parquet(OUT / "heldout_ids.parquet")
    pairs_cols = __import__("pyarrow.parquet", fromlist=["x"]).read_schema(MONET / "neomme-pairs-250k" / "pairs.parquet").names
    res = {"pairs_parquet_columns": pairs_cols, "heldout_by_source": held["source"].value_counts().to_dict()}
    res["scan"] = scan([MONET] + [Path(p) for p in a.extra])
    res["urls"] = heldout_urls(held)
    # A field counts as non-captioner text for held-out rows only if a file with such a field is keyed
    # by MONET ids / pool rows and covers held-out rows. The Florence caption column is the captioner's.
    import pyarrow.parquet as pq
    meta = json.loads(pq.read_schema(MONET / "neomme-pairs-250k" / "pairs.parquet").metadata[b"pandas"])
    res["pairs_pandas_metadata_columns"] = [c["name"] for c in meta["columns"]]
    res["pairs_metadata_columns_absent_from_file"] = [c for c in res["pairs_pandas_metadata_columns"] if c not in pairs_cols]
    # Per-row text candidates are table columns (parquet) and npz arrays; json keys are config/manifest keys.
    per_row = [f for f in res["scan"]["text_like"] if f["kind"] in ("parquet column", "npz key")]
    res["json_key_hits"] = [f for f in res["scan"]["text_like"] if f["kind"] == "json key"]
    res["unreadable"] = [f for f in res["scan"]["text_like"] if f["kind"] == "unreadable"]
    classified, unknown = [], []
    for f in per_row:
        for fld in f["fields"]:
            who = KNOWN_AUTHORS.get(fld)
            (classified if who else unknown).append({"path": f["path"], "field": fld, "written_by": who})
    res["per_row_text_fields"] = classified
    res["per_row_text_fields_unknown"] = unknown
    if res["unreadable"]:
        raise RuntimeError("unreadable files in the scan: " + json.dumps(res["unreadable"])[:2000])
    # cluster labels are text the captioner did not write (one per cluster); join them to held-out ids
    # through the perceptual hash in retrieval-storage/index.parquet and count.
    idx = pq.read_table(MONET / "retrieval-storage" / "index.parquet", columns=["hash_perceptual", "id"]).to_pandas()
    idx = idx[idx["id"].isin(set(held["id"]))]
    cl = {}
    res["cluster_label_not_joinable"] = [x["path"] for x in classified if x["field"] == "cluster_name" and not x["path"].endswith(".parquet")]
    for f in [x for x in classified if x["field"] == "cluster_name" and x["path"].endswith(".parquet")]:
        pts = pq.read_table(f["path"], columns=["hash_perceptual", "cluster_name"]).to_pandas()
        pts["hash_perceptual"] = [h.decode() if isinstance(h, bytes) else h for h in pts["hash_perceptual"]]  # stored as bytes there, str in index
        j = idx.merge(pts, on="hash_perceptual", how="inner").drop_duplicates("id")
        src = held.set_index("id").loc[j["id"], "source"]
        w = j["cluster_name"].str.split().str.len().to_numpy()
        cl[f["path"]] = {"ids": list(j["id"]), "n_heldout": int(len(j)), "by_source": src.value_counts().to_dict(),
                         "words": {"min": int(w.min()), "median": float(np.median(w)), "max": int(w.max())} if len(w) else None}
    res["cluster_label_join"] = cl
    n_cl = len(set().union(*[set()] + [set(v["ids"]) for v in cl.values()]))
    for v in cl.values():
        v.pop("ids")
    res["n_heldout_with_cluster_label"] = int(n_cl)
    res["n_heldout_with_noncaptioner_text"] = int(n_cl) if not unknown else None
    usable = unknown
    if res["n_heldout_with_noncaptioner_text"] is None:
        raise RuntimeError("text-like fields beyond the Florence caption were found; inspect them by hand before choosing step 2 or 3: "
                           + json.dumps(usable)[:3000])
    res["step"] = 2 if res["n_heldout_with_noncaptioner_text"] >= int(settings["r4"]["q1"]["min_rows_for_step2"]) else 3
    if res["step"] == 2:
        raise RuntimeError("step 2 required but not implemented")
    res["fallback"] = fallback(settings)
    res["wall_s"] = round(time.monotonic() - t0, 1)
    R.write_result(OUT / "q1_results.json", res, settings, sha)
    R.log(TAG, json.dumps({"step": res["step"], "n_files": res["scan"]["n_files"], "text_like": len(res["scan"]["text_like"]),
                           "with_url": res["urls"]["n_with_url"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
