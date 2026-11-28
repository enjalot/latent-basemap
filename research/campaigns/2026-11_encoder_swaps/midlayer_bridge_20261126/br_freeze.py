"""Build frozen-settings.json (+ .sha256 sidecar) before B0. Re-running with an unchanged document
is a no-op; any change is written as an amendment with its diff printed and archived.

Usage: python br_freeze.py            (initial freeze; refuses to overwrite a different freeze)
       python br_freeze.py --amend "reason"   (only from code paths that record why)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.midlayer_bridge_20261126 import br_common as C  # noqa: E402

PLATO = "/data2/latent-basemap-research/plato-20261126"
R2_SETTINGS = f"{PLATO}-r2/frozen-settings.json"


def r2_translator_constants() -> dict:
    d = json.loads(Path(R2_SETTINGS).read_text())["r2"]["t1"]
    keep = ["width", "n_blocks", "lr", "batch_size", "max_steps", "max_epochs", "eval_every", "patience_evals", "val_k",
            "weight_decay", "chosen_loss", "amp_dtype", "ridge_alphas"]
    return {k: d[k] for k in keep}


def build() -> dict:
    sha_r2 = Path(R2_SETTINGS + ".sha256").read_text().split()[0]
    models = {
        # role: base LLMs (B1), embedding-tuned causal backbone, final-pooled baselines, vision, VLM
        "qwen25": {"repo": "Qwen/Qwen2.5-1.5B", "revision": "8faed761d45a263340a0528343f099c05c9a4323", "kind": "causal_lm",
                   "n_layers": 28, "hidden": 1536, "dtype": "bfloat16", "fetched": True},
        "smollm2": {"repo": "HuggingFaceTB/SmolLM2-1.7B", "revision": "effd688a12921b4cc83e3312b6feb579f70f9c71", "kind": "causal_lm",
                    "n_layers": 24, "hidden": 2048, "dtype": "bfloat16", "fetched": True},
        "olmo2": {"repo": "allenai/OLMo-2-0425-1B", "revision": "a1847dff35000b4271fa70afc5db10fd29fedbdf", "kind": "causal_lm",
                  "n_layers": 16, "hidden": 2048, "dtype": "bfloat16", "fetched": True,
                  "fallback": {"repo": "EleutherAI/pythia-2.8b", "revision": "2a259cdd96a4beb1cdf467512e3904197345f6a9",
                               "rule": "used only if allenai/OLMo-2-0425-1B fails to resolve or download (pre-registered in the plan)"}},
        "qwen3emb": {"repo": "Qwen/Qwen3-Embedding-0.6B", "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3", "kind": "causal_embed",
                     "n_layers": 28, "hidden": 1024, "dtype": "bfloat16", "fetched": False,
                     "contract": "round 1 document contract: bf16, left padding, max length 512, last-token pooling of the final (normed) hidden state, L2, no prompt"},
        "jina": {"repo": "jinaai/jina-embeddings-v5-text-nano-retrieval", "revision": "ac5d898c8d382b17167c33e5c8af644a3519b47d", "kind": "saved_embedding",
                 "dim": 768, "dtype": "float32", "rope_theta": 250000.0, "max_seq_length": 512, "fetched": False},
        "nomic": {"repo": "nomic-ai/nomic-embed-text-v1.5", "revision": "e9b6763023c676ca8431644204f50c2b100d9aab", "kind": "saved_embedding",
                  "dim": 768, "dtype": "bfloat16", "prefix": "search_document: ", "max_seq_length": 512, "fetched": False},
        "dinov2": {"repo": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415", "kind": "vit",
                   "n_layers": 12, "hidden": 768, "dtype": "bfloat16", "fetched": True},
        "siglip2": {"repo": "google/siglip2-so400m-patch16-256", "revision": "e8708ab72d125807e45b36fb7d4e0aacbb59f379", "kind": "vit",
                    "n_layers": 27, "hidden": 1152, "dtype": "bfloat16", "fetched": False},
        "clip": {"repo": "openai/clip-vit-base-patch32", "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", "kind": "vit",
                 "n_layers": 12, "hidden": 768, "proj_dim": 512, "dtype": "bfloat16", "fetched": False},
        "qwen25vl": {"repo": "Qwen/Qwen2.5-VL-3B-Instruct", "revision": "66285546d2b821cf421d4f5eb2576359d3770cd3", "kind": "vlm",
                     "n_layers": 36, "hidden": 2048, "dtype": "bfloat16", "fetched": True},
    }
    doc = {
        "campaign": C.CAMPAIGN,
        "version": 1,
        "plan": "/home/enjalot/code/latent-labs/guides/plan-midlayer-bridge-20261126.md (body + Launch Amendments A1-A5)",
        "paths": {"out_root": str(C.OUT_ROOT), "code_root": str(C.CODE_ROOT), "pages_root": str(C.PAGES_ROOT),
                  "coordination_file": str(C.COORD), "read_only": list(C.READ_ONLY_PREFIXES)},
        "limits": {"gpu_stage_hours_max": 5.0, "cpu_core_hours_max": 30.0, "disk_new_gib_max": 35.0, "hf_cache_new_gib_max": 22.0,
                   "wall_clock_hours_max": 10.0, "min_data2_free_gib": 150.0, "min_data_free_gib": 100.0, "vram_cap_gib": 26,
                   "min_gpu_free_gib": 1.0, "max_cpu_threads": 8, "silence_kill_min": 20, "timeout_factor": 3.0,
                   "lease_wait_cap_h": 8.0, "foreign_proc_min_mib": 1024,
                   "foreign_proc_reading": "a CUDA process holding < 1024 MiB is a resident service (superwords recall server, 512 MiB at launch), not a GPU job"},
        "models": models,
        "hf_cache_before_gib": 61.0,
        "data": {
            "wiki": {"dir": "/data/chunks/wikipedia-en-chunked-120/train", "n_shards": 41, "n": 10000, "seed": 42,
                     "exclude_prefixes": ["List of ", "Index of "], "exclude_contains": ["(disambiguation)"],
                     "min_chars": 2, "max_chars": 60, "template": "The concept of {title}",
                     "selection": "unique non-empty titles over all 41 shards, sorted, filtered, permuted with default_rng(42), first 10,000"},
            "fw120": {"r5_selection": f"{PLATO}-r5/fw120/selection.npz", "r5_role": "ref", "n": 50000,
                      "chunk_parquet": "/data/chunks/fineweb-edu-sample-10BT-chunked-120/train/data-00000-of-00099.parquet",
                      "saved": {"jina": f"{PLATO}-r5/fw120/jina_ref.f16.npy", "nomic": f"{PLATO}-r5/fw120/nomic_ref.f16.npy"},
                      "selection": "first 50,000 rows of round 5's sorted reference role (global rows of shards 0-2; all fall in shard 0)",
                      "guard_pairs": "adjacent chunk_index pairs sharing the same id inside the 50K pool",
                      "guard_n_max": 5000},
            "monet": {"pairs_parquet": "/data2/monet/neomme-pairs-250k/pairs.parquet",
                      "captions_parquet": f"{PLATO}-captions/caption_original_250k.parquet",
                      "r6_scored_rows": f"{PLATO}-r6/h1/scored_rows.npz", "r1_split": f"{PLATO}/p5_pre/monet250k_split.npz",
                      "n": 50000, "selection": "first 50,000 of round 6's te_o (round 1 P5-pre held-out rows with a non-empty normalised caption_original, held-out order)",
                      "normalise_original": "' '.join(s.split())",
                      "florence_strip_regex": r"^\s*(?:(?:the|this)\s+(?:image|photo|photograph|picture|illustration|drawing|painting)\s+(?:shows|depicts|features|captures|displays|presents|portrays|is\s+of)\s+|in\s+this\s+(?:image|photo|photograph|picture),?\s*(?:we\s+(?:can\s+)?see\s+)?)",
                      "florence_strip_flags": "IGNORECASE, count=1, then strip; unstripped if nothing remains; [:3000] (round 1/3 convention)",
                      "saved": {"qwen3_florence": f"{PLATO}/cache/monet250k_captions_stripped_qwen3.f16.npy",
                                "qwen3_original": f"{PLATO}-r6/h1/qwen3_orig.npz",
                                "dino_pca768": f"{PLATO}/cache/monet250k_dino_pca768.f16.npy",
                                "siglip2_img_test100k": f"{PLATO}/cache/monet250k_siglip2_stripped_test100k_img.f16.npy",
                                "siglip2_txt_florence_test100k": f"{PLATO}/cache/monet250k_siglip2_stripped_test100k_txt.f16.npy",
                                "siglip2_txt_original": f"{PLATO}-r6/h1/siglip_orig_txt.npz"}},
        },
        "splits": {"seeds": [42, 43, 44],
                   "wiki": {"fit": 6000, "val": 2000, "test": 2000, "grouping": "none (titles are unique)"},
                   "fw120": {"fit": 30000, "val": 10000, "test": 10000,
                             "grouping": "by document id: documents permuted by the split seed and assigned whole in order fit, val, test; the one document straddling a boundary is cut (exact sizes)"},
                   "monet": {"fit": 30000, "val": 10000, "test": 10000, "grouping": "none (one image per row)"},
                   "a1_subsample": {"n": 2000, "seed_offset": 1000,
                                    "reading": "chunk test pool and chunk val pool each subsampled to 2,000 rows with default_rng(seed + 1000) for the two-by-two (A1)"}},
        "b0": {"repro_cos_min": 0.999, "repro_rows": 128,
               "qwen3_repro": ["128 FineWeb-500 rows (round 1 check rows: shard 0 head 64 + tail 64) vs /data/embeddings/...-qwen3-0.6b",
                               "128 MONET original captions (first 128 of the 50K pool) vs round 6 qwen3_orig.npz"],
               "jina_repro": "first 128 rows of the 50K fw120 pool vs round 5 jina_ref (fp32, rope_theta 250,000, max_seq 512, no prompt)",
               "nomic_repro": "first 128 rows of the 50K fw120 pool vs round 5 nomic_ref (bf16, 'search_document: ', max_seq 512)",
               "siglip2_repro": "first 128 rows of the MONET 50K pool, final-projected image vectors vs round 1 test100k cache (measurement: SigLIP 2 is not in the rule's list; reported)",
               "unit_test_dim": 1024, "procrustes_tol": 1e-4, "smoke_n": 2000},
        "extract": {"layer_index_rule": "l = floor(f * L + 0.5); hidden_states[l] (hidden_states[0] = embeddings; hidden_states[L] is after the final norm in HF)",
                    "text_max_len": 512, "padding_side": "left", "batch_tokens_target": 65536,
                    "mean_pool": "attention-masked mean over non-special tokens (special_tokens_mask from the tokenizer)",
                    "last_token": "state at the final non-pad position (left padding: position -1)",
                    "add_special_tokens": "tokenizer default (BOS added only if the tokenizer adds it)",
                    "store_dtype": "float16", "llm_chunk_text": "chunk_text as stored, ' ' if empty"},
        "b1": {"depth_fracs": [0.15, 0.35, 0.5, 0.75, 1.0], "doshi_fracs": [0.35, 0.5],
               "poolings": ["entity_last", "chunk_last", "chunk_mean"],
               "cross_family_pairs": [["qwen25", "smollm2"], ["qwen25", "olmo2"], ["smollm2", "olmo2"]],
               "within_family_pairs": [["qwen25", "qwen3emb"]],
               "final_baselines": [["jina", "nomic"], ["jina", "qwen3emb_final"], ["nomic", "qwen3emb_final"]],
               "qwen3emb_final": "Qwen3-Embedding's own embedding = last token of the final normed hidden state (f = 1.00, chunk_last), verified in B0",
               "ks_chunk": [15, 100, 400], "ks_entity": [15, 100], "mknn_k": 15, "mknn_pct_k_chunk": 100, "mknn_pct_k_entity": 20,
               "ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0], "whitened_eps": 1e-3, "rank": 256,
               "doshi_alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
               "primary_map": "centred-L2 Procrustes (fit-split mean of raw states subtracted, L2-normalised, then Procrustes)",
               "n_boot": 1000,
               "guard": {"k": 15, "ratio_min": 0.70, "reference": "jina",
                         "reading": "same-document recall@15 among test-pool chunks whose adjacent same-document sibling is also in the test pool (up to 5,000, fixed seed per split); hit if any adjacent sibling is in the row's own 15 nearest test-pool rows"},
               "rule": {"min_gain_vs_final_pts": 5.0, "max_rank256_loss_pts": 2.0, "guard_ratio_min": 0.70, "min_pairs": 2,
                        "reading": "chunk_mean, 10K test pool, Procrustes A@400. A pair passes if one internal depth f < 1 (same f on both models; raw or Doshi) meets all three clauses on every split seed: (1) in BOTH directions A@400 minus the same pair's f = 1.00 A@400 >= 5.0 pts with the paired-bootstrap 95% CI above zero, AND in both directions A@400 above the best final-pooled baseline value (max over the three baselines and both their directions) with the paired CI above zero; (2) in both directions rank-256 A@400 minus full A@400 >= -2.0 pts; (3) both models' same-document recall@15 at that layer >= 0.70 x Jina's on the same rows. Rule met if >= 2 of the 3 cross-family pairs pass."},
               "a1": {"pool_n": 2000, "ks": [15, 100], "mknn_pct_k": 20, "headline_metric": "Procrustes A@100 (min over directions)",
                      "peak": "internal raw depth (f < 1) with the best val Procrustes A@100 (min over directions) on the 2,000-row val pool, chosen per pair, per pooling and per split seed",
                      "pooling_gap_pts": 10.0},
               "controls": {"shuffled": "test rows of model B permuted (default_rng(seed + 7)) before docking and mKNN",
                            "length_only": "16-d polynomial of (char_len, qwen25 token_len, mean_word_len), z-scored on fit rows, + N(0, 0.01) noise; two noise seeds (11, 12) form the pair ctrl-length-a / ctrl-length-b",
                            "length_noise": 0.01, "length_seeds": [11, 12]}},
        "b2": {"layers": {"dinov2": [3, 6, 9, 12], "siglip2": [7, 13, 19, 24, 27, "final"], "clip": [3, 6, 9, 12, "final"]},
               "poolings": {"dinov2": ["cls", "mean"], "siglip2": ["mean"], "clip": ["cls"]},
               "layer_notes": {"dinov2": "3, 6, 9: hidden_states[l] (pre final layernorm); 12: last_hidden_state (after layernorm; CLS = DINOv2's standard output)",
                               "siglip2": "7..24: hidden_states[l] mean over patches; 27: last_hidden_state (post_layernorm) mean over patches = pre attention-pool head; final: pooler_output (attention-pool head, 1152-d) = get_image_features",
                               "clip": "3, 6, 9: hidden_states[l] CLS; 12: pooler_output (post_layernorm CLS, 768-d, before the projection); final: image_embeds (512-d)"},
               "pairs": [["dinov2", "siglip2"], ["dinov2", "clip"], ["clip", "siglip2"]],
               "rule_pairs": [["dinov2", "siglip2"], ["dinov2", "clip"]],
               "final_layer": {"dinov2": "12/cls", "siglip2": "final/mean", "clip": "final/cls"},
               "ks": [15, 100, 400], "mknn_k": 15, "mknn_pct_k": 100, "n_boot": 1000,
               "selection": "every (layer, pooling) of model A x every (layer) of model B excluding the final-final pair; selected on the 10K val pool by Procrustes A@400 (min over directions), per split seed",
               "rule": {"min_gain_pts": 10.0, "guard_ratio_min": 0.75,
                        "reading": "for DINOv2-SigLIP 2 or DINOv2-CLIP, on every split seed: the val-selected non-final layer pair beats the final pair (12/cls with final) in Procrustes A@400 by >= 10.0 pts in BOTH directions with the paired CI above zero; guard (conservative 'and' reading of the plan's 'or'): each selected layer's mKNN@1% against each reference final layer of the OTHER model families (DINOv2 final, SigLIP 2 final) >= 0.75 x the same model's final layer's value against that reference"}},
        "b3": {"pool_eval": "10K test images + 10K test captions (N = 20K ambient pool)", "k_opp": 15, "recall_ks": [1, 10, 50], "n_boot": 1000,
               "captions": ["original", "florence"], "rule_caption": "original",
               "baseline_p5_linear": "Qwen3-Embedding caption vectors (saved) -> DINOv2 PCA-768 image vectors (saved, round 1) ridge-rescaled, lambda on val (p5_pre alphas)",
               "ref_translator": {"source_settings": R2_SETTINGS, "source_sha256": sha_r2, "constants": r2_translator_constants(),
                                  "budget_key": "100000", "loss": "cos", "seed": "split seed",
                                  "reading": "round 2's translator (ridge start + zero-initialised residual MLP, output renormalised) refitted on this fit split: Qwen3 caption -> DINOv2 PCA-768, cos loss, early stopping on val nn15 (round 2 ValProbe)"},
               "ref_siglip2": "native SigLIP 2 image and text vectors (saved), raw and fit-centred per modality",
               "b3a": {"text_model": "qwen25", "text_fracs": [0.35, 0.5, 0.75], "text_pooling": "mean",
                       "image_candidates": {"dinov2": ["3/cls", "3/mean", "6/cls", "6/mean", "9/cls", "9/mean", "12/cls", "12/mean"],
                                            "siglip2": ["7/mean", "13/mean", "19/mean", "24/mean", "27/mean"]},
                       "maps": ["procrustes", "ridge"],
                       "selection": "on the val pool (10K + 10K), per split seed and caption type, the (text layer, image layer, map) maximising min((opp15 - base_opp15) / 5 pts, R@10 / (2 x base R@10)) where base = baseline-p5-linear on the same val pool",
                       "rule": {"min_opp_gain_pts": 5.0, "min_recall10_ratio": 2.0,
                                "reading": "caption_original, every split seed: selected arm's test opp-share@15 minus baseline's >= 5.0 pts with paired CI above zero AND test symmetric R@10 >= 2 x baseline's"}},
               "b3b": {"vlm_fracs": [0.25, 0.45, 0.65, 0.85], "image_prompt": "Describe this image.",
                       "template": "Qwen2.5-VL chat template with its default system prompt, add_generation_prompt=True, for both modalities (image + prompt; caption alone as the user text)",
                       "image_poolings": ["vis_mean", "last"], "text_poolings": ["mean", "last"],
                       "min_pixels": 100352, "max_pixels": 153664, "image_pixels_reading": "min_pixels = 128*28*28, max_pixels = 196*28*28: a 384x384 thumbnail resizes to 392x392 = 14 x 14 = 196 merged visual tokens",
                       "arms": ["zero (per-modality fit-split centring only)", "procrustes (image->text, fit split)"],
                       "selection": "zero-translation arm: (layer, image pooling, text pooling) chosen on the val pool per split seed and caption type, maximising min((opp15 - base_opp15) / 5 pts, R@10 / base R@10)",
                       "full_pool_check": "selected zero-translation arm also scored on all 50K + 50K pairs (fit-split means)",
                       "rule": {"min_opp_gain_pts": 5.0, "min_recall10_ratio": 1.0,
                                "reading": "A2: caption_original, every split seed: selected zero-translation arm's test opp-share@15 minus baseline's >= 5.0 pts with paired CI above zero AND test symmetric R@10 >= baseline's. Absolute thresholds (15%, 10%) reported, not used.",
                                "absolute_reported": {"opp15": 0.15, "recall10": 0.10}}}},
        "b4": {"run_only_if": "B1 or B2 met", "k_fine": 2048, "map_seeds": [42, 43, 44]},
        "readings": [
            "Docking direction: every pair is scored in both directions; rule clauses require both directions (conservative).",
            "Pools: A@k and mKNN are leave-one-out within the test pool (the row itself is excluded from both lists).",
            "fw120 splits are grouped by document so a chunk's adjacent siblings share its split; this is what makes the same-document guard countable inside a 10K test pool.",
            "Qwen3-Embedding f = 1.00 chunk_last is its embedding output; Qwen3 caption vectors for B3 are the saved round 1/6 vectors.",
            "Wall clock 10 h (A5); lease waiting time is booked separately and not counted toward job timeouts.",
        ],
    }
    return doc


def main() -> int:
    amend = "--amend" in sys.argv
    doc = build()
    if C.SETTINGS.exists():
        C.verify_settings_file()
        old = json.loads(C.SETTINGS.read_text())
        if C.canonical_bytes(old) == C.canonical_bytes(doc):
            print("freeze unchanged", C.verify_settings_file())
            return 0
        if not amend:
            print("\n".join(C.settings_diff(old, doc)))
            raise SystemExit("a different freeze exists; amendments need --amend 'reason'")
        reason = sys.argv[sys.argv.index("--amend") + 1]
        sha = C.write_settings(doc, reason)
    else:
        sha = C.write_settings(doc, "initial freeze before B0")
    print("frozen", sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
