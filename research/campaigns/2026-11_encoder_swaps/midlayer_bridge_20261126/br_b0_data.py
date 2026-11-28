"""B0.1 data provenance: frozen manifests and split indices (CPU only).

Writes under OUT_ROOT/data:
  wiki_entities_10k.parquet  (title, prompt, char_len)
  fw120_50k.parquet          (pool_pos, global_row, chunk_index, id, url, chunk_token_count, chunk_text)
  fw120_pairs.npz            (adjacent same-document pairs as pool positions)
  monet_pairs_50k.parquet    (pool_pos, pairs_row, id, source, caption_original, caption_florence_stripped)
  splits.npz                 (per seed and dataset: fit / val / test pool positions, 2K subsamples, guard rows)
  b0_data.json               (counts, checks, hashes)
"""
from __future__ import annotations

import io
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402

TAG = "b0_data"
D = C.OUT_ROOT / "data"
EXPECTED = {
    "data.wiki.n": 10000, "data.wiki.seed": 42, "data.wiki.min_chars": 2, "data.wiki.max_chars": 60,
    "data.wiki.exclude_prefixes": ["List of ", "Index of "], "data.wiki.exclude_contains": ["(disambiguation)"],
    "data.wiki.template": "The concept of {title}",
    "data.fw120.n": 50000, "data.fw120.r5_role": "ref", "data.fw120.guard_n_max": 5000,
    "data.monet.n": 50000,
    "splits.seeds": [42, 43, 44],
    "splits.wiki": {"fit": 6000, "val": 2000, "test": 2000, "grouping": "none (titles are unique)"},
    "splits.fw120.fit": 30000, "splits.fw120.val": 10000, "splits.fw120.test": 10000,
    "splits.monet": {"fit": 30000, "val": 10000, "test": 10000, "grouping": "none (one image per row)"},
    "splits.a1_subsample.n": 2000, "splits.a1_subsample.seed_offset": 1000,
}


def wiki(cfg: dict) -> dict:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    files = sorted(Path(cfg["dir"]).glob("*.parquet"))
    assert len(files) == int(cfg["n_shards"]), f"expected {cfg['n_shards']} shards, found {len(files)}"
    uniq: set[str] = set()
    rows = 0
    for i, f in enumerate(files):
        col = pq.read_table(f, columns=["title"])["title"]
        rows += len(col)
        uniq.update(x for x in pc.unique(col).to_pylist() if x)
        if i % 10 == 0:
            C.log(TAG, f"wiki shard {i}: {rows:,} rows, {len(uniq):,} unique titles")
    allt = sorted(uniq)
    keep = [t for t in allt if t.strip() and not any(t.startswith(p) for p in cfg["exclude_prefixes"])
            and not any(s in t for s in cfg["exclude_contains"]) and int(cfg["min_chars"]) <= len(t) <= int(cfg["max_chars"])]
    rng = np.random.default_rng(int(cfg["seed"]))
    sel = [keep[i] for i in rng.permutation(len(keep))[: int(cfg["n"])]]
    assert len(set(sel)) == len(sel) == int(cfg["n"])
    import pandas as pd
    df = pd.DataFrame({"title": sel, "prompt": [cfg["template"].format(title=t) for t in sel], "char_len": [len(t) for t in sel]})
    p = D / "wiki_entities_10k.parquet"
    C.assert_writable(p)
    df.to_parquet(p, index=False)
    return {"rows_scanned": rows, "unique_titles": len(allt), "eligible": len(keep), "selected": len(sel), "sha256": C.file_sha256(p)}


def fw120(cfg: dict) -> tuple[dict, "pd.DataFrame"]:
    import pandas as pd
    import pyarrow.parquet as pq
    z = np.load(cfg["r5_selection"])
    off = z["offsets"]
    ref = z["ref"][: int(cfg["n"])]
    assert np.all(np.diff(ref) > 0) and ref[-1] < off[1], "50K rows must be sorted and inside shard 0"
    t = pq.read_table(cfg["chunk_parquet"], columns=["chunk_index", "chunk_text", "chunk_token_count", "id", "url"]).take(ref)
    df = t.to_pandas()
    df.insert(0, "global_row", ref)
    df.insert(0, "pool_pos", np.arange(len(ref)))
    df["chunk_text"] = [x if (x and x.strip()) else " " for x in df["chunk_text"]]
    # saved round-5 vectors line up with the role order (asserted by shape here, by cosine in B0 checks)
    for k, p in cfg["saved"].items():
        a = np.load(p, mmap_mode="r")
        assert a.shape[0] == 2000000, f"{k} saved rows {a.shape}"
    p = D / "fw120_50k.parquet"
    C.assert_writable(p)
    df.to_parquet(p, index=False)
    # adjacent same-document pairs inside the pool
    key = {(i, int(c)): j for j, (i, c) in enumerate(zip(df["id"], df["chunk_index"]))}
    pa, pb = [], []
    for j, (i, c) in enumerate(zip(df["id"], df["chunk_index"])):
        k2 = key.get((i, int(c) + 1))
        if k2 is not None:
            pa.append(j)
            pb.append(k2)
    pa, pb = np.asarray(pa), np.asarray(pb)
    C.save_npz(D / "fw120_pairs.npz", a=pa, b=pb)
    return {"rows": int(len(df)), "documents": int(df["id"].nunique()), "adjacent_pairs": int(len(pa)),
            "rows_with_sibling": int(len(np.union1d(pa, pb))), "sha256": C.file_sha256(p),
            "global_row_range": [int(ref[0]), int(ref[-1])]}, df


def strip_florence(text: str | None, rx: re.Pattern) -> str:
    raw = (text or "").strip()
    if not raw:
        return " "
    cleaned, n = rx.subn("", raw, count=1)
    cleaned = cleaned.strip()
    out = cleaned if (n > 0 and cleaned) else raw
    return out[:3000]


def monet(cfg: dict) -> dict:
    import pandas as pd
    import pyarrow.parquet as pq
    from PIL import Image
    sc = np.load(cfg["r6_scored_rows"])
    sp = np.load(cfg["r1_split"])
    te_o = sc["te_o"]
    assert np.array_equal(sp["test_idx"][sc["te_pos"]], te_o) and np.all(np.diff(sc["te_pos"]) > 0)
    rows = te_o[: int(cfg["n"])]
    assert len(np.intersect1d(rows, sp["train_idx"])) == 0 and len(np.intersect1d(rows, sp["val_idx"])) == 0
    pairs = pq.read_table(cfg["pairs_parquet"], columns=["id", "caption_florence-2-large", "source"])
    caps = pq.read_table(cfg["captions_parquet"], columns=["id", "caption_original"])
    assert pairs["id"].to_pylist() == caps["id"].to_pylist(), "caption parquet not in pairs order"
    ids = pairs["id"].take(rows).to_pylist()
    orig = [" ".join(s.split()) if s is not None else "" for s in caps["caption_original"].take(rows).to_pylist()]
    assert all(len(s) > 0 for s in orig), "empty caption_original in the pool"
    rx = re.compile(cfg["florence_strip_regex"], flags=re.IGNORECASE)
    flo = [strip_florence(s, rx) for s in pairs["caption_florence-2-large"].take(rows).to_pylist()]
    src = pairs["source"].take(rows).to_pylist()
    # every image decodes
    th = pq.read_table(cfg["pairs_parquet"], columns=["thumbnail"])["thumbnail"]

    def _dec(i: int) -> tuple[int, int, int]:
        im = Image.open(io.BytesIO(th[int(i)].as_py())).convert("RGB")
        return im.size[0], im.size[1], 1

    t0 = time.monotonic()
    with ThreadPoolExecutor(8) as ex:
        sizes = list(ex.map(_dec, rows.tolist(), chunksize=256))
    C.log(TAG, f"decoded {len(sizes):,} thumbnails in {time.monotonic() - t0:.0f}s")
    ws = np.array([s[0] for s in sizes])
    hs = np.array([s[1] for s in sizes])
    df = pd.DataFrame({"pool_pos": np.arange(len(rows)), "pairs_row": rows, "id": ids, "source": src,
                       "caption_original": orig, "caption_florence_stripped": flo})
    p = D / "monet_pairs_50k.parquet"
    C.assert_writable(p)
    df.to_parquet(p, index=False)
    return {"rows": int(len(df)), "decoded": int(len(sizes)), "sizes": {f"{w}x{h}": int(((ws == w) & (hs == h)).sum()) for w, h in sorted(set(zip(ws.tolist(), hs.tolist())))},
            "median_words_original": float(np.median([len(s.split()) for s in orig])),
            "median_words_florence": float(np.median([len(s.split()) for s in flo])),
            "sources": {k: int(v) for k, v in pd.Series(src).value_counts().items()}, "sha256": C.file_sha256(p)}


def splits(settings: dict, fw_df) -> dict:
    sp = settings["splits"]
    out: dict[str, np.ndarray] = {}
    info: dict = {}
    pa = np.load(D / "fw120_pairs.npz")
    sib: dict[int, list[int]] = {}
    for a, b in zip(pa["a"].tolist(), pa["b"].tolist()):
        sib.setdefault(a, []).append(b)
        sib.setdefault(b, []).append(a)
    docs = fw_df["id"].to_numpy()
    uniq_docs, inv = np.unique(docs, return_inverse=True)
    for s in sp["seeds"]:
        rng = np.random.default_rng(s)
        p = rng.permutation(10000)
        out[f"wiki_{s}_fit"], out[f"wiki_{s}_val"], out[f"wiki_{s}_test"] = np.sort(p[:6000]), np.sort(p[6000:8000]), np.sort(p[8000:])
        p = rng.permutation(50000)
        out[f"monet_{s}_fit"], out[f"monet_{s}_val"], out[f"monet_{s}_test"] = np.sort(p[:30000]), np.sort(p[30000:40000]), np.sort(p[40000:])
        # fw120 grouped by document
        dperm = np.random.default_rng(s).permutation(len(uniq_docs))
        rank = np.empty(len(uniq_docs), np.int64)
        rank[dperm] = np.arange(len(uniq_docs))
        order = np.lexsort((np.arange(len(docs)), rank[inv]))  # rows ordered by permuted document, then position
        fit, val, test = np.sort(order[:30000]), np.sort(order[30000:40000]), np.sort(order[40000:])
        out[f"fw_{s}_fit"], out[f"fw_{s}_val"], out[f"fw_{s}_test"] = fit, val, test
        straddle = int(len(set(docs[fit]) & set(docs[val])) + len(set(docs[val]) & set(docs[test])) + len(set(docs[fit]) & set(docs[test])))
        # guard rows: test rows with an adjacent sibling in test (pool positions within the test pool)
        tpos = {int(r): j for j, r in enumerate(test.tolist())}
        cand = [r for r in test.tolist() if any(x in tpos for x in sib.get(r, []))]
        g_rng = np.random.default_rng(s + 2000)
        cand = np.asarray(cand)
        if len(cand) > int(settings["data"]["fw120"]["guard_n_max"]):
            cand = np.sort(g_rng.choice(cand, int(settings["data"]["fw120"]["guard_n_max"]), replace=False))
        out[f"fw_{s}_guard"] = cand
        # val-pool guard rows (used only to report; rules use test)
        a1 = np.random.default_rng(s + int(sp["a1_subsample"]["seed_offset"]))
        out[f"fw_{s}_test2k"] = np.sort(a1.choice(test, int(sp["a1_subsample"]["n"]), replace=False))
        out[f"fw_{s}_val2k"] = np.sort(a1.choice(val, int(sp["a1_subsample"]["n"]), replace=False))
        for ds in ("wiki", "monet", "fw"):
            f, v, t = out[f"{ds}_{s}_fit"], out[f"{ds}_{s}_val"], out[f"{ds}_{s}_test"]
            assert len(np.intersect1d(f, v)) == 0 and len(np.intersect1d(f, t)) == 0 and len(np.intersect1d(v, t)) == 0
        info[str(s)] = {"fw_docs_straddling_boundaries": straddle, "fw_guard_rows": int(len(cand)),
                        "fw_guard_candidates_before_cap": int(sum(1 for r in test.tolist() if any(x in tpos for x in sib.get(r, []))))}
    C.save_npz(D / "splits.npz", **out)
    return info


def main() -> int:
    C.setup_env()
    settings, sha = C.load_settings(TAG)
    C.assert_constants(settings, EXPECTED, TAG)
    C.check_all(TAG)
    D.mkdir(parents=True, exist_ok=True)
    res = {}
    t0 = time.monotonic()
    res["fw120"], fw_df = fw120(settings["data"]["fw120"])
    C.log(TAG, "fw120", json.dumps(res["fw120"]))
    res["monet"] = monet(settings["data"]["monet"])
    C.log(TAG, "monet", json.dumps(res["monet"])[:1000])
    res["wiki"] = wiki(settings["data"]["wiki"])
    C.log(TAG, "wiki", json.dumps(res["wiki"]))
    res["splits"] = splits(settings, fw_df)
    C.log(TAG, "splits", json.dumps(res["splits"]))
    res["wall_s"] = round(time.monotonic() - t0, 1)
    C.write_result(D / "b0_data.json", res, sha)
    C.log(TAG, "done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
