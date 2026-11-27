"""Plato round 5, R1(d) inputs: 2M FineWeb-Edu 120-token rows in four encoders.

1. Selection: shards whose saved MiniLM row count equals the chunk file's row count; a seeded
   permutation of their rows gives disjoint query / anchor / reference roles (asserted).
2. MiniLM: the saved embeddings (/data/embeddings, raw float32) are used only after a row-for-row
   proof: the chunk text at a row number re-embedded with all-MiniLM-L6-v2 must reach cos >= 0.999
   with the saved vector at the same row number (head and tail of every used shard and a random
   sample of selected rows). The same check against the saved vector one row later must fail
   (control: the check can fail).
3. Contracts for re-embedding encoders with saved vectors elsewhere: Nomic (round 1's settings vs
   round 1's FineWeb-500 cache), Jina (round 1's pinned loader vs round 1's FineWeb-500 check rows
   and round 1's P3a 120-token cache). bge-small has no saved vectors on this machine.
4. bge-small, Nomic, Jina embed every selected row; fp16 memmaps under the round-5 folder.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r5_common as R  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize  # noqa: E402

TAG = "r5_embed"
OUT = R.R5_ROOT / "fw120"
EXPECTED = {
    "r5.fw120.shards": [0, 1, 2],
    "r5.fw120.selection_seed": 20261126,
    "r5.fw120.n_ref": 2000000,
    "r5.fw120.n_query": 4096,
    "r5.fw120.n_anchor": 25000,
    "r5.fw120.alignment_proof": {"per_shard_head": 64, "per_shard_tail": 64, "random_selected": 512, "cos_min": 0.999,
                                 "reading": "row-for-row: re-embed the chunk text at those row numbers with all-MiniLM-L6-v2 (sentence-transformers, fp32, max_seq_length 256, normalised) and compare with the saved vector at the same row number; every row must reach the line"},
    "r5.fw120.store_dtype": "float16",
    "r5.fw120.batch_size": {"bge": 512, "nomic": 256, "jina": 128},
    "r5.fw120.encoders.jina.rope_theta": 250000.0,
    "r5.fw120.encoders.nomic.prefix": "search_document: ",
    "r5.fw120.encoders.bge.dtype": "float32",
}
ROLES = ("query", "anchor", "ref")


def shard_paths(cfg, i):
    return (os.path.join(cfg["emb_dir"], f"data-{i:05d}-of-00099.npy"), os.path.join(cfg["chunk_dir"], f"data-{i:05d}-of-00099.parquet"))


def saved_minilm(cfg, i):
    p, _ = shard_paths(cfg, i)
    nb = os.path.getsize(p)
    if nb % (384 * 4):
        raise RuntimeError(f"saved MiniLM shard {i} is not a whole number of 384-d float32 rows")
    return np.memmap(p, dtype=np.float32, mode="r", shape=(nb // 1536, 384))


def select(cfg):
    import pyarrow.parquet as pq
    p = OUT / "selection.npz"
    counts = []
    for i in cfg["shards"]:
        _, cp = shard_paths(cfg, i)
        n_emb = os.path.getsize(shard_paths(cfg, i)[0]) / 1536
        n_txt = pq.ParquetFile(cp).metadata.num_rows
        if n_emb != n_txt:
            raise RuntimeError(f"shard {i}: saved rows {n_emb} != chunk rows {n_txt}")
        counts.append(int(n_txt))
    off = np.concatenate([[0], np.cumsum(counts)])
    if not p.exists():
        rng = np.random.default_rng(int(cfg["selection_seed"]))
        perm = rng.permutation(int(off[-1]))
        nq, na, nr = int(cfg["n_query"]), int(cfg["n_anchor"]), int(cfg["n_ref"])
        sel = {"query": np.sort(perm[:nq]), "anchor": np.sort(perm[nq:nq + na]), "ref": np.sort(perm[nq + na:nq + na + nr])}
        R.save_npz(p, **sel, offsets=off, shards=np.asarray(cfg["shards"]))
    z = np.load(p)
    sel = {r: z[r] for r in ROLES}
    assert np.array_equal(z["offsets"], off)
    allr = np.concatenate([sel[r] for r in ROLES])
    assert len(np.unique(allr)) == len(allr), "roles overlap"
    assert len(np.intersect1d(sel["query"], sel["ref"])) == 0 and len(np.intersect1d(sel["query"], sel["anchor"])) == 0
    return sel, off, counts


def gather_texts(cfg, glob_idx, off):
    import pyarrow.parquet as pq
    out = [None] * len(glob_idx)
    for j, i in enumerate(cfg["shards"]):
        m = np.flatnonzero((glob_idx >= off[j]) & (glob_idx < off[j + 1]))
        if len(m) == 0:
            continue
        col = pq.read_table(shard_paths(cfg, i)[1], columns=[cfg["text_column"]])[cfg["text_column"]]
        loc = glob_idx[m] - off[j]
        for o, r in zip(m.tolist(), loc.tolist()):
            t = col[r].as_py()
            out[o] = t if (t and t.strip()) else " "
    assert all(t is not None for t in out)
    return out


def gather_saved(cfg, glob_idx, off):
    out = np.empty((len(glob_idx), 384), np.float32)
    for j, i in enumerate(cfg["shards"]):
        m = np.flatnonzero((glob_idx >= off[j]) & (glob_idx < off[j + 1]))
        if len(m):
            out[m] = saved_minilm(cfg, i)[glob_idx[m] - off[j]]
    return out


def main() -> int:
    import torch
    from sentence_transformers import SentenceTransformer
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r5_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg = settings["r5"]["fw120"]
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    sel, off, counts = select(cfg)
    res_p = OUT / "embed_results.json"
    res = json.loads(res_p.read_text()) if res_p.exists() else {}
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        res.pop(kk, None)
    res["selection"] = {"shards": cfg["shards"], "shard_rows": counts, **{f"n_{r}": int(len(sel[r])) for r in ROLES}}
    R.log(TAG, json.dumps(res["selection"]))
    glob = np.concatenate([sel[r] for r in ROLES])
    sizes = [len(sel[r]) for r in ROLES]
    R.log(TAG, f"reading {len(glob):,} texts")
    texts = gather_texts(cfg, glob, off)
    R.log(TAG, "texts read")
    # saved MiniLM (fp16 copy for the round; proof below decides whether it is used)
    for r, a, b in zip(ROLES, np.cumsum([0] + sizes[:-1]), np.cumsum(sizes)):
        p = OUT / f"minilm_{r}.f16.npy"
        if not p.exists():
            R.save_npy(p, l2_normalize(gather_saved(cfg, glob[a:b], off)).astype(np.float16))
    rng = np.random.default_rng(7)
    with R.gpu_lease("r5-embed", "round 5: fw120 alignment proof, contracts, bge/nomic/jina 2.03M embeds", vram_gb=16):
        # ---- MiniLM row-for-row proof
        ap = cfg["alignment_proof"]
        rows = []
        for j, i in enumerate(cfg["shards"]):
            n = counts[j]
            rows += [off[j] + x for x in range(ap["per_shard_head"])] + [off[j] + x for x in range(n - ap["per_shard_tail"], n)]
        rows += rng.choice(glob, size=int(ap["random_selected"]), replace=False).tolist()
        rows = np.asarray(rows, np.int64)
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda", local_files_only=True)
        m.max_seq_length = 256
        tx = gather_texts(cfg, rows, off)
        re_m = l2_normalize(np.asarray(m.encode(tx, batch_size=256, normalize_embeddings=True, show_progress_bar=False), np.float32))
        sv = l2_normalize(gather_saved(cfg, rows, off))
        cos = (re_m * sv).sum(1)
        nxt = np.minimum(rows + 1, off[-1] - 1)
        cos_shift = (re_m * l2_normalize(gather_saved(cfg, nxt, off))).sum(1)
        res["minilm_alignment_proof"] = {
            "rows_checked": int(len(rows)), "cos_min": float(cos.min()), "cos_median": float(np.median(cos)),
            "per_shard_min": {str(i): float(cos[np.isin(rows, np.arange(off[j], off[j + 1]))].min()) for j, i in enumerate(cfg["shards"])},
            "control_next_row_cos_median": float(np.median(cos_shift)), "control_next_row_cos_max": float(cos_shift.max()),
            "control_next_row_share_meeting_line": float((cos_shift >= ap["cos_min"]).mean()),
            "line": ap["cos_min"], "passed": bool(cos.min() >= ap["cos_min"]),
            "control_fails": bool((cos_shift >= ap["cos_min"]).mean() < 0.5),
            "max_seq_length": 256, "max_seq_reading": "sentence-transformers default for all-MiniLM-L6-v2",
        }
        R.log(TAG, "MiniLM proof", json.dumps(res["minilm_alignment_proof"]))
        R.write_result(res_p, res, settings, sha)
        if not res["minilm_alignment_proof"]["passed"]:
            raise RuntimeError("HARD STOP: saved MiniLM embeddings do not line up row for row with the chunk files")
        del m
        torch.cuda.empty_cache()
        # ---- encoders
        from experiments.plato_20261126.p0_audit import gather_fw500_texts, jina_contract_check, list_fw500_aligned_shards, load_jina_pinned
        enc_cfg = cfg["encoders"]
        for enc in ("bge", "nomic", "jina"):
            R.check_all(TAG)
            ec = enc_cfg[enc]
            done = all((OUT / f"{enc}_{r}.f16.npy").exists() for r in ROLES)
            if done and enc in res.get("embedded", {}):
                R.log(TAG, f"{enc}: cached")
                continue
            if enc == "bge":
                model = SentenceTransformer(ec["model"], device="cuda", local_files_only=True)
                model.max_seq_length = int(ec["max_seq_length"])
                prefix = ""
                res.setdefault("contracts", {})["bge"] = {"checked": False, "reason": ec["check"]}
            elif enc == "nomic":
                try:
                    import einops  # noqa: F401
                except ImportError:
                    for cand in ("/data/venvs/latent-scope/lib/python3.12/site-packages", "/data/venvs/latent-data-modal/lib/python3.12/site-packages"):
                        if os.path.isdir(os.path.join(cand, "einops")) and cand not in sys.path:
                            sys.path.append(cand)
                            break
                model = SentenceTransformer(ec["model"], device="cuda", trust_remote_code=True,
                                            model_kwargs={"torch_dtype": torch.bfloat16}, local_files_only=True)
                model.max_seq_length = int(ec["max_seq_length"])
                prefix = ec["prefix"]
                shards = list_fw500_aligned_shards(settings)
                spl = np.load(R.R1_ROOT / "p0" / "splits_fw500.npz")
                qi = spl["query"][:256]
                tq = [prefix + t for t in gather_fw500_texts(shards, qi)]
                re_n = l2_normalize(np.asarray(model.encode(tq, batch_size=256, normalize_embeddings=True, show_progress_bar=False), np.float32))
                saved = l2_normalize(np.load(R.R1_ROOT / "p1" / "nomic_fw500" / "nomic_query.f16.npy")[:256].astype(np.float32))
                c = (re_n * saved).sum(1)
                res.setdefault("contracts", {})["nomic"] = {"rows": 256, "against": "round 1 nomic_fw500/nomic_query (first 256)",
                                                            "cos_min": float(c.min()), "cos_median": float(np.median(c)), "passed": bool(c.min() >= 0.999)}
            else:
                model = load_jina_pinned("cuda")
                chk = jina_contract_check(model, settings)  # raises below 0.999
                z = np.load(R.R1_ROOT / "cache" / "p3a_fw120_200k_selection.npz")
                rows3 = z["sel"][:256].astype(np.int64)
                import pyarrow.parquet as pq
                col = pq.read_table(json.loads((R.R1_ROOT / "cache" / "p3a_fw120_200k_meta.json").read_text())["source_parquet"],
                                    columns=["chunk_text"])["chunk_text"]
                t3 = [col[int(i)].as_py() or " " for i in rows3]
                t3 = [t if t.strip() else " " for t in t3]
                re_j = l2_normalize(np.asarray(model.encode(t3, batch_size=128, normalize_embeddings=True, show_progress_bar=False), np.float32))
                saved = l2_normalize(np.load(R.R1_ROOT / "cache" / "p3a_fw120_200k_jina_r250k.f16.npy", mmap_mode="r")[:256].astype(np.float32))
                c = (re_j * saved).sum(1)
                prefix = ""
                res.setdefault("contracts", {})["jina"] = {"fw500_contract": chk, "fw120_rows": 256, "against": "round 1 P3a 120-token Jina cache (first 256)",
                                                           "cos_min": float(c.min()), "cos_median": float(np.median(c)),
                                                           "passed": bool(c.min() >= 0.999 and chk["min_cos"] >= 0.999)}
            R.write_result(res_p, res, settings, sha)
            if enc != "bge" and not res["contracts"][enc]["passed"]:
                R.log(TAG, f"{enc}: contract check FAILED; arm skipped (no fallback)", json.dumps(res["contracts"][enc]))
                res.setdefault("skipped", {})[enc] = "contract check below 0.999"
                del model
                torch.cuda.empty_cache()
                continue
            R.log(TAG, f"{enc}: contract", json.dumps(res["contracts"][enc]))
            bs = int(cfg["batch_size"][enc])
            te = time.monotonic()
            for r, a, b in zip(ROLES, np.cumsum([0] + sizes[:-1]), np.cumsum(sizes)):
                p = OUT / f"{enc}_{r}.f16.npy"
                if p.exists():
                    continue
                tmp = OUT / f"{enc}_{r}.partial.f16.npy"
                R.assert_writable(tmp)
                arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(int(b - a), int(ec["dim"])))
                step = 65536
                for s in range(int(a), int(b), step):
                    e = min(int(b), s + step)
                    v = model.encode([prefix + t for t in texts[s:e]], batch_size=bs, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False)
                    arr[s - a:e - a] = l2_normalize(np.asarray(v, np.float32)).astype(np.float16)
                    if ((s - a) // step) % 8 == 7:
                        arr.flush()
                    R.heartbeat("r5-embed")
                    el = time.monotonic() - te
                    R.log(TAG, f"{enc} {r}: {e - a:,}/{b - a:,} rows, {el:.0f}s since start of {enc}")
                arr.flush(); del arr
                os.replace(tmp, p)
            res.setdefault("embedded", {})[enc] = {"seconds": round(time.monotonic() - te, 1), "rows": int(sum(sizes)),
                                                   "rows_per_s": round(sum(sizes) / (time.monotonic() - te), 1), "batch_size": bs}
            R.write_result(res_p, res, settings, sha)
            del model
            torch.cuda.empty_cache()
    res["wall_s"] = round(time.monotonic() - t0, 1)
    R.write_result(res_p, res, settings, sha)
    R.log(TAG, "done", json.dumps(res.get("embedded")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
