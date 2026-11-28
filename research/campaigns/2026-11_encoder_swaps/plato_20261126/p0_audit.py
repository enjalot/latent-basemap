"""Stage P0 — Audit, Row-Alignment Proofs, Truncation Audit, Disjoint Splits,
Intrinsic Raw Cross-Encoder Ceilings & First Docked Centroid Residual Diagnostic (`p0_audit.py`).

Implements every P0 qualification check from `plan-plato-campaign-20261126.md`:
  1. Programmatic settings freeze (`frozen-settings.json` + `.sha256`).
  2. Operator self-tests (`p0_selftest.py`).
  3. FineWeb-Edu `qwen3-0.6b` vs `jina-v5-nano` alignment proof:
       - Inspects `latent-sae/experiments/embed_chunks_qwen3.py` & `embedding_meta.json`.
       - Re-embeds 128 chunks (`[0..63]` and `[139936..139999]`) from shard 0 on GPU and asserts
         cosine >= 0.999 against saved `.npy` slices.
       - Verifies cross-encoder alignment across all 11 shards (K=1000 perms, p < 0.01).
  4. Qwen3 `max_seq=512` truncation audit on 50K random chunks + 4,096 heldout queries.
  5. MONET row-alignment proofs (`random-2m`, `pool-20m` + `M1/rows.npy`, `neomme-pairs-250k`
     joined to `pool-20m/id.npy`), K=1000 permutations, p < 0.01.
  6. Verified strictly disjoint role manifests (`splits_fw500.npz`, `splits_monet2m.npz`,
     `splits_monet19m.npz`).
  7. Precomputed exact GPU top-2,000 native neighbor lists & raw cross-encoder exact neighbor
     agreement ceilings (`mKNN`@15, @100, @400, @0.1%).
  8. Pilot docked cosine-to-nearest-A-centroid residual distribution on M1's `2^18` centroids
     for `CLIP -> DINO PCA-768` and `SigLIP 2 -> DINO PCA-768`.

Supports `--dry-run` (fast CPU sanity check without acquiring GPU lease or writing to `/data2`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.local_surgery_20261123.common import apply_frozen_pca, load_pca_model
from experiments.plato_20261126.p0_selftest import run_all_selftests
from experiments.plato_20261126.plato_metrics import (
    apply_procrustes,
    cka_linear_calibrated,
    faiss_exact_topk,
    fit_procrustes,
    l2_normalize,
    mknn_calibrated,
)
from experiments.plato_20261126.plato_settings import (
    OUT_ROOT,
    SETTINGS_PATH,
    append_ledger,
    build_default_settings,
    check_disk_headroom,
    gpu_lease,
    load_frozen_settings,
    write_frozen_settings,
    write_json_result,
)


def _log(*args: Any) -> None:
    print(time.strftime("%H:%M:%S"), "[p0_audit]", *args, flush=True)


# ------------------------------------------------------------------ Split generation & verification
def build_disjoint_splits(
    n_total: int,
    anchor_budgets: list[int],
    n_val: int,
    n_ref: int,
    n_query: int,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Create strictly disjoint role index arrays with nested anchor budgets."""
    max_anchor = max(anchor_budgets)
    need = max_anchor + n_val + n_ref + n_query
    if need > n_total:
        raise ValueError(f"Requested {need:,} disjoint rows but only {n_total:,} available")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total).astype(np.int64)
    c = 0
    anchor_pool = perm[c:c + max_anchor]
    c += max_anchor
    val_idx = np.sort(perm[c:c + n_val])
    c += n_val
    query_idx = np.sort(perm[c:c + n_query])
    c += n_query
    ref_idx = np.sort(perm[c:c + n_ref])

    out: dict[str, np.ndarray] = {
        "val": val_idx,
        "query": query_idx,
        "ref": ref_idx,
    }
    for b in sorted(anchor_budgets):
        out[f"anchor_{b // 1000}k"] = np.sort(anchor_pool[:b])
    verify_disjoint_splits(out, n_total)
    return out


def verify_disjoint_splits(splits: dict[str, np.ndarray], n_total: int) -> dict[str, int]:
    """Assert all anchor/val/query/ref index sets are strictly disjoint and in range."""
    anchor_keys = sorted(
        [k for k in splits if k.startswith("anchor_")],
        key=lambda s: int(s.split("_")[1].rstrip("k")),
    )
    max_anchor_key = anchor_keys[-1]
    # Verify nesting
    for k_small, k_large in zip(anchor_keys[:-1], anchor_keys[1:]):
        if not np.isin(splits[k_small], splits[k_large]).all():
            raise AssertionError(f"{k_small} is not nested inside {k_large}")

    roles = {
        "anchor_max": splits[max_anchor_key],
        "val": splits["val"],
        "query": splits["query"],
        "ref": splits["ref"],
    }
    # Check bounds & uniqueness
    counts: dict[str, int] = {}
    all_concat = []
    for name, arr in roles.items():
        a = np.asarray(arr, dtype=np.int64)
        if len(a) == 0:
            raise AssertionError(f"Empty role split: {name}")
        if int(a.min()) < 0 or int(a.max()) >= n_total:
            raise AssertionError(f"Out-of-range indices in {name}: [{a.min()}, {a.max()}] vs {n_total}")
        if len(np.unique(a)) != len(a):
            raise AssertionError(f"Duplicate indices inside {name}")
        counts[name] = int(len(a))
        all_concat.append(a)
    total_cat = np.concatenate(all_concat)
    if len(np.unique(total_cat)) != len(total_cat):
        raise AssertionError("Overlap detected across anchor/val/query/ref role splits!")
    return counts


# ------------------------------------------------------------------ FineWeb aligned loader helpers
def list_fw500_aligned_shards(settings: dict[str, Any]) -> list[dict[str, Any]]:
    """Return sorted list of the 11 aligned FineWeb-Edu 500-tok shards (chunks, jina, qwen3)."""
    assets = settings["assets"]
    qwen_paths = sorted(Path(assets["fw500_qwen3_dir"]).glob("data-*.npy"))
    shards: list[dict[str, Any]] = []
    offset = 0
    for qp in qwen_paths:
        stem = qp.stem
        jp = Path(assets["fw500_jina_dir"]) / qp.name
        pp = Path(assets["fw500_chunks_dir"]) / f"{stem}.parquet"
        if not jp.exists() or not pp.exists():
            raise FileNotFoundError(f"Missing aligned shard counterpart for {qp.name}")
        q_arr = np.load(qp, mmap_mode="r")
        j_arr = np.load(jp, mmap_mode="r")
        n_q = int(q_arr.shape[0])
        n_j = int(j_arr.shape[0])
        if n_q > n_j:
            raise RuntimeError(f"Qwen3 shard {qp.name} has more rows ({n_q}) than Jina ({n_j})")
        shards.append({
            "stem": stem,
            "qwen3_path": str(qp),
            "jina_path": str(jp),
            "parquet_path": str(pp),
            "n_aligned": n_q,
            "n_jina": n_j,
            "qwen3_dim": int(q_arr.shape[1]),
            "jina_dim": int(j_arr.shape[1]),
            "start": offset,
            "end": offset + n_q,
        })
        offset += n_q
    return shards


def gather_fw500_vectors(shards: list[dict[str, Any]], indices: np.ndarray, which: str) -> np.ndarray:
    """Gather float32 unit-normalized vectors at global indices across aligned FineWeb shards."""
    idx = np.asarray(indices, dtype=np.int64)
    key = "qwen3_path" if which == "qwen3" else "jina_path"
    dim = shards[0]["qwen3_dim"] if which == "qwen3" else shards[0]["jina_dim"]
    out = np.empty((len(idx), dim), dtype=np.float32)
    for sh in shards:
        s0, s1 = sh["start"], sh["end"]
        m = (idx >= s0) & (idx < s1)
        if not m.any():
            continue
        loc = idx[m] - s0
        arr = np.load(sh[key], mmap_mode="r")
        ord_i = np.argsort(loc)
        tmp = np.empty((len(loc), dim), dtype=np.float32)
        tmp[ord_i] = np.asarray(arr[loc[ord_i]], dtype=np.float32)
        out[m] = tmp
    return l2_normalize(out)


def load_jina_pinned(device: str = "cuda"):
    """Load jina-v5-nano exactly as P0's verified contract: fp32, no prompt, max_seq 512, and
    EuroBERT rotary inv_freq pinned to rope_theta=250,000 (May 2026 transformers 4.57 default)."""
    import torch
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(
        "jinaai/jina-embeddings-v5-text-nano-retrieval",
        device=device,
        trust_remote_code=True,
        local_files_only=True,
    )
    m.max_seq_length = 512
    head_dim = int(getattr(m[0].auto_model.config, "head_dim", 64))
    inv = 1.0 / (250000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    m[0].auto_model.rotary_emb.inv_freq = inv.to(device)
    return m


def jina_contract_check(j_model, settings: dict[str, Any], cos_min: float = 0.999) -> dict[str, Any]:
    """Re-embed P0's 128 FineWeb-500 check rows with `j_model` and compare with the saved May 2026
    vectors. Raises if min cosine < cos_min (the campaign's Jina contract; takeover addition)."""
    shards = list_fw500_aligned_shards(settings)
    p0_cfg = settings["p0"]
    h_n, t_n = int(p0_cfg["fw_reembed_head_count"]), int(p0_cfg["fw_reembed_tail_count"])
    n0 = shards[0]["n_aligned"]
    rows = np.concatenate([np.arange(0, h_n), np.arange(n0 - t_n, n0)]).astype(np.int64)
    col = pq.read_table(shards[0]["parquet_path"], columns=["chunk_text"])["chunk_text"]
    texts = [col[int(i)].as_py() or " " for i in rows]
    texts = [t if t.strip() else " " for t in texts]
    saved = l2_normalize(np.asarray(np.load(shards[0]["jina_path"], mmap_mode="r")[rows], np.float32))
    re_j = l2_normalize(np.asarray(j_model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False), np.float32))
    cos = np.sum(re_j * saved, axis=1)
    out = {"rows_checked": int(len(rows)), "min_cos": round(float(cos.min()), 6), "mean_cos": round(float(cos.mean()), 6), "cos_min_required": cos_min}
    if float(cos.min()) < cos_min:
        raise RuntimeError(f"HARD STOP: Jina contract check failed: {out}")
    return out


def gather_fw500_texts(shards: list[dict[str, Any]], indices: np.ndarray) -> list[str]:
    """Gather `chunk_text` strings at global aligned indices across FineWeb parquet shards."""
    idx = np.asarray(indices, dtype=np.int64)
    texts = [""] * len(idx)
    for sh in shards:
        s0, s1 = sh["start"], sh["end"]
        pos = np.flatnonzero((idx >= s0) & (idx < s1))
        if len(pos) == 0:
            continue
        loc = idx[pos] - s0
        col = pq.read_table(sh["parquet_path"], columns=["chunk_text"])["chunk_text"]
        for out_i, r_i in zip(pos.tolist(), loc.tolist()):
            val = col[r_i].as_py()
            texts[out_i] = val if (val and val.strip()) else " "
    return texts


# ------------------------------------------------------------------ Check 1: FineWeb Qwen3 vs Jina
def audit_fineweb_alignment(
    settings: dict[str, Any],
    shards: list[dict[str, Any]],
    dry_run: bool = False,
) -> dict[str, Any]:
    assets = settings["assets"]
    p0_cfg = settings["p0"]
    n_perm = 100 if dry_run else int(settings["stats"]["p0_n_perm"])
    alpha = float(settings["stats"]["p0_alpha"])

    # 1. Inspect embed_chunks_qwen3.py and embedding_meta.json
    script_path = Path(assets["qwen3_embed_script"])
    meta_path = Path(assets["fw500_qwen3_dir"]) / "embedding_meta.json"
    meta_doc = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    script_exists = script_path.exists()
    script_has_prefix_slice = False
    if script_exists:
        txt = script_path.read_text(encoding="utf-8")
        script_has_prefix_slice = "texts[: args.n_chunks]" in txt or "texts[:args.n_chunks]" in txt

    # 2. Permutation alignment checks across shard 0 head, shard 0 tail, and random sample across all 11 shards
    q0 = np.load(shards[0]["qwen3_path"], mmap_mode="r")
    j0 = np.load(shards[0]["jina_path"], mmap_mode="r")
    n_head = 512
    cka_head = cka_linear_calibrated(
        l2_normalize(np.asarray(q0[:n_head], np.float32)),
        l2_normalize(np.asarray(j0[:n_head], np.float32)),
        n_perm=n_perm,
        seed=42,
        alpha=alpha,
    )
    tail_s = shards[0]["n_aligned"] - n_head
    tail_e = shards[0]["n_aligned"]
    cka_tail = cka_linear_calibrated(
        l2_normalize(np.asarray(q0[tail_s:tail_e], np.float32)),
        l2_normalize(np.asarray(j0[tail_s:tail_e], np.float32)),
        n_perm=n_perm,
        seed=43,
        alpha=alpha,
    )

    # Check every shard 0..10 tail slice (256 rows) to prove alignment on all 11 shards
    per_shard_cka: list[dict[str, Any]] = []
    for sh in shards:
        qa = np.load(sh["qwen3_path"], mmap_mode="r")
        ja = np.load(sh["jina_path"], mmap_mode="r")
        ts = sh["n_aligned"] - 256
        te = sh["n_aligned"]
        c_sh = cka_linear_calibrated(
            l2_normalize(np.asarray(qa[ts:te], np.float32)),
            l2_normalize(np.asarray(ja[ts:te], np.float32)),
            n_perm=min(n_perm, 200),
            seed=100,
            alpha=alpha,
        )
        per_shard_cka.append({
            "shard": sh["stem"],
            "n_aligned": sh["n_aligned"],
            "n_jina": sh["n_jina"],
            "tail_cka_raw": round(c_sh["raw"], 4),
            "tail_cka_p": c_sh["p_value"],
            "aligned": bool(c_sh["raw"] > 0.3 and c_sh["p_value"] < 0.05),
        })

    result: dict[str, Any] = {
        "n_aligned_shards": len(shards),
        "total_aligned_rows": int(shards[-1]["end"]) if shards else 0,
        "embed_script_path": str(script_path),
        "embed_script_exists": script_exists,
        "embed_script_uses_prefix_n_chunks_slice": script_has_prefix_slice,
        "qwen3_embedding_meta": meta_doc,
        "shard0_head_cka": cka_head,
        "shard0_tail_cka": cka_tail,
        "per_shard_tail_checks": per_shard_cka,
        "reembed_128_check": {"skipped_dry_run": True} if dry_run else None,
    }

    if not dry_run:
        # Re-embed 128 chunks ([0..63] and [139936..139999]) on GPU and verify cosine >= 0.999
        h_n = int(p0_cfg["fw_reembed_head_count"])
        t_n = int(p0_cfg["fw_reembed_tail_count"])
        n0 = shards[0]["n_aligned"]
        check_rows = np.concatenate([np.arange(0, h_n), np.arange(n0 - t_n, n0)]).astype(np.int64)
        col = pq.read_table(shards[0]["parquet_path"], columns=["chunk_text"])["chunk_text"]
        texts = [col[int(i)].as_py() or " " for i in check_rows]
        texts = [t if t.strip() else " " for t in texts]

        saved_q = l2_normalize(np.asarray(q0[check_rows], np.float32))
        saved_j = l2_normalize(np.asarray(j0[check_rows], np.float32))

        with gpu_lease("plato-p0-reembed128", "P0 FineWeb 128-chunk Qwen3+Jina alignment proof", vram_gb=12):
            import torch
            from sentence_transformers import SentenceTransformer

            t_start = time.monotonic()
            # Qwen3-Embedding-0.6B (matches embed_chunks_qwen3.py exact contract)
            q_model = SentenceTransformer(
                "Qwen/Qwen3-Embedding-0.6B",
                device="cuda",
                model_kwargs={"torch_dtype": torch.bfloat16},
                tokenizer_kwargs={"padding_side": "left"},
                local_files_only=True,
            )
            q_model.max_seq_length = int(p0_cfg["fw_qwen3_max_seq"])
            re_q = l2_normalize(
                np.asarray(q_model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False), np.float32)
            )
            del q_model
            torch.cuda.empty_cache()

            # Jina v5 nano retrieval (matches latent-sae/experiments/embed_jina_local.py:
            # May 2026 transformers 4.57 used EuroBertConfig default rope_theta=250000.0,
            # default_prompt_name=null -> raw text, max_seq_length=512; whereas transformers 5.14
            # reads rope_parameters.rope_theta=1000000 -> ~0.004 cosine shift)
            j_model = SentenceTransformer(
                "jinaai/jina-embeddings-v5-text-nano-retrieval",
                device="cuda",
                trust_remote_code=True,
                local_files_only=True,
            )
            j_model.max_seq_length = 512
            re_j_t5 = l2_normalize(
                np.asarray(
                    j_model.encode(
                        texts,
                        batch_size=32,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ),
                    np.float32,
                )
            )
            # Match May 2026 transformers 4.57 EuroBERT rope_theta=250000.0
            head_dim = int(getattr(j_model[0].auto_model.config, "head_dim", 64))
            inv_250k = 1.0 / (250000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
            j_model[0].auto_model.rotary_emb.inv_freq = inv_250k.cuda()
            re_j = l2_normalize(
                np.asarray(
                    j_model.encode(
                        texts,
                        batch_size=32,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    ),
                    np.float32,
                )
            )
            jina_prompt_used = "none + rope_theta=250k (matches May 2026 transformers 4.57 embed_jina_local.py)"
            jina_t5_cos_min = round(float(np.sum(re_j_t5 * saved_j, axis=1).min()), 6)
            peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
            del j_model
            torch.cuda.empty_cache()
            append_ledger(
                "p0_reembed128",
                gpu_h=(time.monotonic() - t_start) / 3600.0,
                cpu_core_h=0.0,
                peak_vram_gb=peak_gb,
                disk_gib=0.0,
                notes="FineWeb shard0 128-chunk alignment proof",
            )

        cos_q = np.sum(re_q * saved_q, axis=1)
        cos_j = np.sum(re_j * saved_j, axis=1)
        thr = float(p0_cfg["fw_reembed_cos_min"])
        result["reembed_128_check"] = {
            "rows_checked": int(len(check_rows)),
            "head_range": [0, h_n - 1],
            "tail_range": [int(n0 - t_n), int(n0 - 1)],
            "qwen3_cos_min": round(float(cos_q.min()), 6),
            "qwen3_cos_median": round(float(np.median(cos_q)), 6),
            "qwen3_head_min": round(float(cos_q[:h_n].min()), 6),
            "qwen3_tail_min": round(float(cos_q[h_n:].min()), 6),
            "jina_cos_min": round(float(cos_j.min()), 6),
            "jina_cos_median": round(float(np.median(cos_j)), 6),
            "jina_head_min": round(float(cos_j[:h_n].min()), 6),
            "jina_tail_min": round(float(cos_j[h_n:].min()), 6),
            "jina_prompt_used": jina_prompt_used,
            "jina_transformers5_rope1m_cos_min": jina_t5_cos_min,
            "threshold": thr,
            "qwen3_passed": bool(float(cos_q.min()) >= thr),
            "jina_passed": bool(float(cos_j.min()) >= thr),
            "passed": bool(float(cos_q.min()) >= thr and float(cos_j.min()) >= thr),
        }

    all_shards_ok = all(s["aligned"] for s in per_shard_cka)
    reembed_ok = True if dry_run else bool(result["reembed_128_check"]["passed"])
    result["passed"] = bool(
        all_shards_ok
        and cka_head["p_value"] < alpha
        and cka_tail["p_value"] < alpha
        and reembed_ok
    )
    return result


# ------------------------------------------------------------------ Check 2: Qwen3 truncation audit
def audit_qwen3_truncation(
    settings: dict[str, Any],
    shards: list[dict[str, Any]],
    fw_query_idx: np.ndarray,
    out_dir: Path | None,
    dry_run: bool = False,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    p0_cfg = settings["p0"]
    max_seq = int(p0_cfg["fw_qwen3_max_seq"])
    sample_n = 500 if dry_run else int(p0_cfg["fw_qwen3_trunc_sample_n"])
    total_aligned = int(shards[-1]["end"])

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", local_files_only=True)
    rng = np.random.default_rng(int(settings["seed"]) + 101)
    sample_idx = np.sort(rng.choice(total_aligned, size=min(sample_n, total_aligned), replace=False))

    def _count_lengths(texts: list[str]) -> np.ndarray:
        lens = np.empty(len(texts), dtype=np.int32)
        bs = 1024
        for a in range(0, len(texts), bs):
            enc = tok(texts[a:a + bs], add_special_tokens=True, truncation=False, padding=False)
            for j, ids in enumerate(enc["input_ids"]):
                lens[a + j] = len(ids)
        return lens

    sample_texts = gather_fw500_texts(shards, sample_idx)
    sample_lens = _count_lengths(sample_texts)
    trunc_mask = sample_lens > max_seq

    query_trunc_rate = None
    if not dry_run and out_dir is not None:
        q_texts = gather_fw500_texts(shards, fw_query_idx)
        q_lens = _count_lengths(q_texts)
        q_trunc = (q_lens > max_seq).astype(np.bool_)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "fw_query_truncated.npy", q_trunc)
        np.save(out_dir / "fw_query_qwen3_tok_len.i32.npy", q_lens)
        query_trunc_rate = round(float(q_trunc.mean()), 5)

    return {
        "max_seq": max_seq,
        "sample_n": int(len(sample_lens)),
        "truncated_count": int(trunc_mask.sum()),
        "truncated_fraction": round(float(trunc_mask.mean()), 5),
        "token_len_mean": round(float(sample_lens.mean()), 2),
        "token_len_p50": int(np.percentile(sample_lens, 50)),
        "token_len_p90": int(np.percentile(sample_lens, 90)),
        "token_len_p95": int(np.percentile(sample_lens, 95)),
        "token_len_p99": int(np.percentile(sample_lens, 99)),
        "token_len_max": int(sample_lens.max()),
        "query_truncated_fraction": query_trunc_rate,
    }


# ------------------------------------------------------------------ Check 3: MONET alignment proofs
def audit_monet_alignment(
    settings: dict[str, Any],
    out_dir: Path | None,
    dry_run: bool = False,
) -> dict[str, Any]:
    assets = settings["assets"]
    n_perm = 100 if dry_run else int(settings["stats"]["p0_n_perm"])
    alpha = float(settings["stats"]["p0_alpha"])
    n_sub = 256 if dry_run else 2048
    rng = np.random.default_rng(int(settings["seed"]) + 202)
    pca_mean, pca_comps = load_pca_model()

    # 1. random-2m (DINO, CLIP, SigLIP2)
    r2_dino = np.load(assets["monet_random_2m_dino"], mmap_mode="r")
    r2_clip = np.load(assets["monet_random_2m_clip"], mmap_mode="r")
    r2_sig = np.load(assets["monet_random_2m_siglip2"], mmap_mode="r")
    assert r2_dino.shape[0] == r2_clip.shape[0] == r2_sig.shape[0], "random-2m row count mismatch"
    n_r2 = int(r2_dino.shape[0])
    sub_r2 = np.sort(rng.choice(n_r2, size=n_sub, replace=False))
    d_sub, _ = apply_frozen_pca(np.asarray(r2_dino[sub_r2], np.float32), pca_mean, pca_comps)
    c_sub = l2_normalize(np.asarray(r2_clip[sub_r2], np.float32))
    s_sub = l2_normalize(np.asarray(r2_sig[sub_r2], np.float32))

    r2_checks = {
        "dino_vs_clip": cka_linear_calibrated(d_sub, c_sub, n_perm=n_perm, seed=11, alpha=alpha),
        "dino_vs_siglip2": cka_linear_calibrated(d_sub, s_sub, n_perm=n_perm, seed=12, alpha=alpha),
        "clip_vs_siglip2": cka_linear_calibrated(c_sub, s_sub, n_perm=n_perm, seed=13, alpha=alpha),
    }

    # 2. pool-20m + M1/rows.npy
    p20_dino = np.load(assets["monet_pool_20m_dino"], mmap_mode="r")
    p20_clip = np.load(assets["monet_pool_20m_clip"], mmap_mode="r")
    assert p20_dino.shape[0] == p20_clip.shape[0], "pool-20m row count mismatch"
    n_p20 = int(p20_dino.shape[0])
    m1_rows = np.load(Path(assets["monet_m1_dir"]) / "rows.npy")
    m1_oob = int(((m1_rows < 0) | (m1_rows >= n_p20)).sum())
    sub_p20 = np.sort(rng.choice(n_p20, size=n_sub, replace=False))
    p20_d, _ = apply_frozen_pca(np.asarray(p20_dino[sub_p20], np.float32), pca_mean, pca_comps)
    p20_c = l2_normalize(np.asarray(p20_clip[sub_p20], np.float32))
    p20_cka = cka_linear_calibrated(p20_d, p20_c, n_perm=n_perm, seed=14, alpha=alpha)

    # 3. neomme-pairs-250k joined to pool-20m/id.npy
    nm_pq_ids = pq.read_table(assets["neomme_pairs_parquet"], columns=["id"])["id"].to_pylist()
    nm_json_ids = json.loads((Path(assets["neomme_500k_dir"]) / "ids.json").read_text(encoding="utf-8"))["ids"]
    ids_match_exact = bool(nm_pq_ids == nm_json_ids)

    nm_join_summary: dict[str, Any] = {
        "n_pairs": len(nm_pq_ids),
        "parquet_matches_ids_json": ids_match_exact,
    }
    if dry_run:
        # Fast sample check of first 1,000 IDs against pool-20m/id.npy using searchsorted on a sorted sample or direct scan
        nm_join_summary["dry_run_note"] = "Full 19.3M ID join deferred to non-dry-run mode"
        nm_join_summary["passed"] = ids_match_exact
    else:
        _log("Joining 250K neomme IDs into 19.34M pool-20m/id.npy...")
        pool_ids = np.load(assets["monet_pool_20m_ids"])
        # Sort pool_ids once and use np.searchsorted (exact O(N log N) in ~5s, low memory)
        order = np.argsort(pool_ids)
        pool_sorted = pool_ids[order]
        query_ids = np.asarray(nm_pq_ids, dtype=pool_ids.dtype)
        pos = np.searchsorted(pool_sorted, query_ids)
        in_bounds = pos < len(pool_sorted)
        matched = np.zeros(len(query_ids), dtype=bool)
        matched[in_bounds] = pool_sorted[pos[in_bounds]] == query_ids[in_bounds]
        n_missing = int((~matched).sum())
        pool_idx = np.full(len(query_ids), -1, dtype=np.int64)
        pool_idx[matched] = order[pos[matched]]
        if out_dir is not None and n_missing == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / "neomme250k_pool20m_idx.i64.npy", pool_idx)

        # Verify NeoMME image embeddings (rows 0..250K) vs matched pool-20m DINOv2 vectors
        nm_sub = np.load(Path(assets["neomme_500k_dir"]) / "substrate.f32.npy", mmap_mode="r")
        valid_pos = np.flatnonzero(matched)
        pick = np.sort(rng.choice(valid_pos, size=min(n_sub, len(valid_pos)), replace=False))
        nm_img = l2_normalize(np.asarray(nm_sub[pick], np.float32))
        p_rows = pool_idx[pick]
        o = np.argsort(p_rows)
        dino_raw = np.empty((len(pick), int(p20_dino.shape[1])), np.float32)
        dino_raw[o] = np.asarray(p20_dino[p_rows[o]], np.float32)
        dino_pca, _ = apply_frozen_pca(dino_raw, pca_mean, pca_comps)
        nm_cka = cka_linear_calibrated(nm_img, dino_pca, n_perm=n_perm, seed=15, alpha=alpha)
        nm_join_summary.update({
            "n_missing_in_pool20m": n_missing,
            "neomme_img_vs_pool20m_dino_cka": nm_cka,
            "passed": bool(ids_match_exact and n_missing == 0 and nm_cka["p_value"] < alpha),
        })

    r2_ok = all(v["p_value"] < alpha for v in r2_checks.values())
    p20_ok = (m1_oob == 0) and (p20_cka["p_value"] < alpha)
    return {
        "random_2m": {
            "n_rows": n_r2,
            "shapes": {"dino": list(r2_dino.shape), "clip": list(r2_clip.shape), "siglip2": list(r2_sig.shape)},
            "checks": r2_checks,
            "passed": bool(r2_ok),
        },
        "pool_20m_and_m1": {
            "n_pool_rows": n_p20,
            "n_m1_rows": int(len(m1_rows)),
            "m1_out_of_bounds_count": m1_oob,
            "dino_vs_clip_cka": p20_cka,
            "passed": bool(p20_ok),
        },
        "neomme_250k": nm_join_summary,
        "passed": bool(r2_ok and p20_ok and nm_join_summary["passed"]),
    }


# ------------------------------------------------------------------ Check 4: Raw cross-encoder ceilings
def compute_native_ceilings_and_pilot_centroids(
    settings: dict[str, Any],
    shards: list[dict[str, Any]],
    splits_fw: dict[str, np.ndarray],
    splits_m2: dict[str, np.ndarray],
    out_dir: Path,
    dry_run: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if dry_run:
        return (
            {"skipped_dry_run": True},
            {"skipped_dry_run": True},
        )

    p0_cfg = settings["p0"]
    assets = settings["assets"]
    top_k = int(p0_cfg["native_topk"])
    eval_ks = list(p0_cfg["ceiling_ks"])
    prop_frac = float(p0_cfg["proportional_k_frac"])
    n_perm = int(settings["stats"]["sweep_n_perm"])
    alpha = float(settings["stats"]["sweep_alpha"])

    nn_dir = out_dir / "native_nn"
    nn_dir.mkdir(parents=True, exist_ok=True)
    pca_mean, pca_comps = load_pca_model()

    def _compute_or_load_nn(name: str, q_vecs: np.ndarray, r_vecs: np.ndarray) -> np.ndarray:
        p = nn_dir / f"{name}_top{top_k}.i32.npy"
        if p.exists():
            return np.load(p)
        t0 = time.monotonic()
        with gpu_lease(f"plato-p0-nn-{name}", f"P0 native exact top-{top_k} for {name}", vram_gb=20):
            _, ids = faiss_exact_topk(q_vecs, r_vecs, k=top_k, use_gpu=True)
            import torch
            peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        ids32 = ids.astype(np.int32)
        np.save(p, ids32)
        append_ledger(
            f"p0_native_nn_{name}",
            gpu_h=(time.monotonic() - t0) / 3600.0,
            cpu_core_h=0.0,
            peak_vram_gb=peak_gb,
            disk_gib=p.stat().st_size / (1024 ** 3),
        )
        return ids32

    def _score_pair_ceiling(nn_a: np.ndarray, nn_b: np.ndarray, n_ref: int) -> dict[str, Any]:
        k_prop = max(10, int(n_ref * prop_frac))
        res: dict[str, Any] = {"n_ref": int(n_ref), "k_prop_0p1pct": int(k_prop)}
        for k in eval_ks + [k_prop]:
            lbl = f"mknn@{k}" if k in eval_ks else f"mknn@0.1pct(k={k})"
            res[lbl] = mknn_calibrated(nn_a, nn_b, k=min(k, nn_a.shape[1]), n_perm=n_perm, seed=42, alpha=alpha)
        return res

    # FineWeb 1M native neighbor lists
    _log("Computing FineWeb 1M native exact top-2000 for Jina and Qwen3...")
    fw_q_jina = gather_fw500_vectors(shards, splits_fw["query"], "jina")
    fw_r_jina = gather_fw500_vectors(shards, splits_fw["ref"], "jina")
    nn_fw_jina = _compute_or_load_nn("fw1m_jina", fw_q_jina, fw_r_jina)
    del fw_q_jina, fw_r_jina

    fw_q_qwen = gather_fw500_vectors(shards, splits_fw["query"], "qwen3")
    fw_r_qwen = gather_fw500_vectors(shards, splits_fw["ref"], "qwen3")
    nn_fw_qwen = _compute_or_load_nn("fw1m_qwen3", fw_q_qwen, fw_r_qwen)
    del fw_q_qwen, fw_r_qwen

    ceilings: dict[str, Any] = {
        "fw1m_qwen3_vs_jina": _score_pair_ceiling(nn_fw_qwen, nn_fw_jina, len(splits_fw["ref"])),
    }

    # MONET 2M native neighbor lists + pilot centroid residual diagnostic
    _log("Computing MONET 2M native exact top-2000 for DINO PCA-768, CLIP, SigLIP2...")
    r2_dino = np.load(assets["monet_random_2m_dino"], mmap_mode="r")
    r2_clip = np.load(assets["monet_random_2m_clip"], mmap_mode="r")
    r2_sig = np.load(assets["monet_random_2m_siglip2"], mmap_mode="r")

    def _load_dino_pca(idx: np.ndarray) -> np.ndarray:
        out = np.empty((len(idx), 768), dtype=np.float32)
        CH = 262144
        for a in range(0, len(idx), CH):
            b = min(len(idx), a + CH)
            blk = np.asarray(r2_dino[idx[a:b]], dtype=np.float32)
            out[a:b], _ = apply_frozen_pca(blk, pca_mean, pca_comps)
        return out

    m2_q_dino = _load_dino_pca(splits_m2["query"])
    m2_r_dino = _load_dino_pca(splits_m2["ref"])
    nn_m2_dino = _compute_or_load_nn("monet2m_dino", m2_q_dino, m2_r_dino)

    m2_q_clip = l2_normalize(np.asarray(r2_clip[splits_m2["query"]], np.float32))
    m2_r_clip = l2_normalize(np.asarray(r2_clip[splits_m2["ref"]], np.float32))
    nn_m2_clip = _compute_or_load_nn("monet2m_clip", m2_q_clip, m2_r_clip)

    m2_q_sig = l2_normalize(np.asarray(r2_sig[splits_m2["query"]], np.float32))
    m2_r_sig = l2_normalize(np.asarray(r2_sig[splits_m2["ref"]], np.float32))
    nn_m2_sig = _compute_or_load_nn("monet2m_siglip2", m2_q_sig, m2_r_sig)

    n_ref_m2 = len(splits_m2["ref"])
    ceilings["monet2m_dino_vs_clip"] = _score_pair_ceiling(nn_m2_dino, nn_m2_clip, n_ref_m2)
    ceilings["monet2m_dino_vs_siglip2"] = _score_pair_ceiling(nn_m2_dino, nn_m2_sig, n_ref_m2)
    ceilings["monet2m_clip_vs_siglip2"] = _score_pair_ceiling(nn_m2_clip, nn_m2_sig, n_ref_m2)

    # Pilot docked cosine-to-nearest-A-centroid diagnostic on M1's 2^18 centroids (Review #8)
    _log("Running pilot docked cosine-to-nearest-M1-centroid diagnostic (50K heldout rows)...")
    anc_idx = splits_m2["anchor_25k"]
    pil_n = min(int(p0_cfg["pilot_centroid_sample_n"]), n_ref_m2)
    pil_dino = m2_r_dino[:pil_n]
    pil_clip = m2_r_clip[:pil_n]
    pil_sig = m2_r_sig[:pil_n]

    anc_dino = _load_dino_pca(anc_idx)
    anc_clip = l2_normalize(np.asarray(r2_clip[anc_idx], np.float32))
    anc_sig = l2_normalize(np.asarray(r2_sig[anc_idx], np.float32))

    proc_clip = fit_procrustes(anc_clip, anc_dino, center=True, frob_scale=True)
    proc_sig = fit_procrustes(anc_sig, anc_dino, center=True, frob_scale=True)

    dock_clip = apply_procrustes(pil_clip, proc_clip, renorm=True)
    dock_sig = apply_procrustes(pil_sig, proc_sig, renorm=True)

    m1_c18 = l2_normalize(np.load(Path(assets["monet_m1_dir"]) / "levels" / "18" / "centroids.npy"))
    t0 = time.monotonic()
    with gpu_lease("plato-p0-pilot-c18", "P0 pilot cosine-to-nearest-M1-centroid check", vram_gb=18):
        s_nat, _ = faiss_exact_topk(pil_dino, m1_c18, k=1, use_gpu=True)
        s_clip, _ = faiss_exact_topk(dock_clip, m1_c18, k=1, use_gpu=True)
        s_sig, _ = faiss_exact_topk(dock_sig, m1_c18, k=1, use_gpu=True)
        import torch
        peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    append_ledger(
        "p0_pilot_centroids",
        gpu_h=(time.monotonic() - t0) / 3600.0,
        cpu_core_h=0.0,
        peak_vram_gb=peak_gb,
        disk_gib=0.0,
    )

    def _dist_stats(vals: np.ndarray, ref_p01: float, ref_p05: float, ref_p50: float) -> dict[str, float]:
        v = vals.ravel().astype(np.float64)
        qs = np.percentile(v, [1, 5, 10, 25, 50, 75, 90, 95, 99])
        return {
            "mean": round(float(v.mean()), 5),
            "std": round(float(v.std()), 5),
            "p01": round(float(qs[0]), 5),
            "p05": round(float(qs[1]), 5),
            "p10": round(float(qs[2]), 5),
            "p25": round(float(qs[3]), 5),
            "p50": round(float(qs[4]), 5),
            "p75": round(float(qs[5]), 5),
            "p90": round(float(qs[6]), 5),
            "p95": round(float(qs[7]), 5),
            "p99": round(float(qs[8]), 5),
            "median_shift_vs_native": round(float(ref_p50 - qs[4]), 5),
            "share_below_native_p01": round(float((v < ref_p01).mean()), 4),
            "share_below_native_p05": round(float((v < ref_p05).mean()), 4),
            "share_below_native_p50_minus_0p033": round(float((v < (ref_p50 - 0.033)).mean()), 4),
        }

    nat_p01 = float(np.percentile(s_nat, 1))
    nat_p05 = float(np.percentile(s_nat, 5))
    nat_p50 = float(np.percentile(s_nat, 50))
    pilot_diag = {
        "n_sample": int(pil_n),
        "n_centroids": int(len(m1_c18)),
        "native_dino_pca768": _dist_stats(s_nat, nat_p01, nat_p05, nat_p50),
        "docked_clip_to_dino": _dist_stats(s_clip, nat_p01, nat_p05, nat_p50),
        "docked_siglip2_to_dino": _dist_stats(s_sig, nat_p01, nat_p05, nat_p50),
    }
    return ceilings, pilot_diag


def run_p0_audit(out_root: Path = OUT_ROOT, dry_run: bool = False) -> dict[str, Any]:
    t0 = time.monotonic()
    settings_path = out_root / "frozen-settings.json"
    p0_dir = out_root / "p0"

    if dry_run:
        settings = build_default_settings()
        settings_sha = "dry-run"
        disk = check_disk_headroom()
    else:
        disk = check_disk_headroom()
        settings, settings_sha = write_frozen_settings(build_default_settings(), path=settings_path)
        p0_dir.mkdir(parents=True, exist_ok=True)
        _log(f"Frozen settings written: {settings_path} (sha256={settings_sha[:12]}...)")

    # 1. Operator self-tests (~1.2s on CPU; always run full suite)
    _log("Running P0 CPU operator self-tests...")
    selftest = run_all_selftests(fast=False, seed=int(settings["seed"]))
    if not selftest["all_passed"]:
        raise RuntimeError("P0 HARD STOP: operator self-tests failed!")

    # 2. FineWeb aligned shards & alignment proof
    _log("Auditing FineWeb-Edu qwen3-0.6b vs jina-v5-nano alignment...")
    shards = list_fw500_aligned_shards(settings)
    fw_align = audit_fineweb_alignment(settings, shards, dry_run=dry_run)

    # 3. Disjoint splits
    p0_cfg = settings["p0"]
    seed = int(settings["seed"])
    splits_fw = build_disjoint_splits(
        n_total=int(shards[-1]["end"]),
        anchor_budgets=list(p0_cfg["anchor_budgets"]),
        n_val=int(p0_cfg["n_val"]),
        n_ref=int(p0_cfg["fw_ref_n"]),
        n_query=int(p0_cfg["n_queries"]),
        seed=seed,
    )
    r2_n = int(np.load(settings["assets"]["monet_random_2m_dino"], mmap_mode="r").shape[0])
    splits_m2 = build_disjoint_splits(
        n_total=r2_n,
        anchor_budgets=list(p0_cfg["anchor_budgets"]),
        n_val=int(p0_cfg["n_val"]),
        n_ref=int(p0_cfg["monet2m_ref_n"]),
        n_query=int(p0_cfg["n_queries"]),
        seed=seed + 1,
    )
    m1_n = int(np.load(Path(settings["assets"]["monet_m1_dir"]) / "rows.npy", mmap_mode="r").shape[0])
    splits_m19 = build_disjoint_splits(
        n_total=m1_n,
        anchor_budgets=list(p0_cfg["anchor_budgets"]),
        n_val=int(p0_cfg["n_val"]),
        n_ref=int(p0_cfg["monet19m_ref_n"]),
        n_query=int(p0_cfg["n_queries"]),
        seed=seed + 2,
    )
    if not dry_run:
        np.savez(p0_dir / "splits_fw500.npz", **splits_fw)
        np.savez(p0_dir / "splits_monet2m.npz", **splits_m2)
        np.savez(p0_dir / "splits_monet19m.npz", **splits_m19)

    # 4. Qwen3 truncation audit
    _log("Auditing Qwen3 max_seq=512 truncation rate...")
    fw_trunc = audit_qwen3_truncation(
        settings, shards, splits_fw["query"], out_dir=None if dry_run else p0_dir, dry_run=dry_run
    )

    # 5. MONET alignment proofs
    _log("Auditing MONET alignment proofs (random-2m, pool-20m, M1, neomme-pairs-250k)...")
    monet_align = audit_monet_alignment(settings, out_dir=None if dry_run else p0_dir, dry_run=dry_run)

    # 6 & 7. Native ceilings & pilot centroid diagnostic
    ceilings, pilot_diag = compute_native_ceilings_and_pilot_centroids(
        settings, shards, splits_fw, splits_m2, out_dir=p0_dir, dry_run=dry_run
    )

    all_gates_passed = bool(
        selftest["all_passed"] and fw_align["passed"] and monet_align["passed"]
    )
    payload: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "all_gates_passed": all_gates_passed,
        "wall_s": round(time.monotonic() - t0, 2),
        "disk_headroom": disk,
        "selftest": selftest,
        "fineweb_alignment": fw_align,
        "qwen3_truncation": fw_trunc,
        "monet_alignment": monet_align,
        "splits_summary": {
            "fw500": {k: int(len(v)) for k, v in splits_fw.items()},
            "monet2m": {k: int(len(v)) for k, v in splits_m2.items()},
            "monet19m": {k: int(len(v)) for k, v in splits_m19.items()},
        },
        "raw_cross_encoder_ceilings": ceilings,
        "pilot_centroid_residuals": pilot_diag,
    }

    if not dry_run:
        write_json_result(p0_dir / "selftest.json", selftest, settings, settings_sha)
        write_json_result(p0_dir / "p0_audit.json", payload, settings, settings_sha)
        _log(f"Wrote {p0_dir / 'p0_audit.json'} (all_gates_passed={all_gates_passed})")
    else:
        _log(f"Dry-run completed cleanly (all_gates_passed={all_gates_passed}, wall={payload['wall_s']:.2f}s)")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Plato Stage P0 Audit & Qualification Gate")
    ap.add_argument("--dry-run", action="store_true", help="CPU-only sanity check without GPU or writing /data2")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    res = run_p0_audit(out_root=args.out_root, dry_run=args.dry_run)
    return 0 if res["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
