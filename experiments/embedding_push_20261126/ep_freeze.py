"""Build frozen-settings.json (+ .sha256) for the Embedding Push campaign by code, before E0.

The decision rules are the plan's with the owner's Launch Amendments (A1-A6) applied; every
interpretation the executor made is written next to the constant it fixes ("reading" keys).
Usage: python -m experiments.embedding_push_20261126.ep_freeze [--amend key=json ... --reason "..."]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.embedding_push_20261126 import ep_common as C  # noqa: E402

MAP_BUILDER = {"k_coarse": 2048, "emeans_epochs": 5, "fine_seed_offset": 1000, "chain_K": 15, "chain_rfrac": 0.45,
               "umap": {"n_components": 3, "n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "init": "spectral"},
               "placement": "place_rows_ms10 on the 15 nearest fine centroids (exact float32, TF32 off)",
               "reading": "round 1's quick recipe as round 5's builder (r5_r1.build_map): e-means levels, cuML UMAP top on the coarse centroids, chain step for fine positions; NOT the production trained top network"}

U3_RULE = {"min_ratio": 0.90, "min_room_kept_150": 0.75, "continuity_room_kept_150": 0.80, "max_median_move_radii": 1.0,
           "reading": "A1: decision line kept150 >= 0.75 (owner); the 0.80 reading printed beside it; ratio = arm's B-truth score over the best of three native-B seeds; worst of three map-A seeds decides"}


def initial() -> dict:
    return {
        "campaign": "embedding-push-20261126",
        "plan": "/home/enjalot/code/latent-labs/guides/plan-embedding-push-20261126.md (with its Launch Amendments A1-A6)",
        "limits": {"gpu_stage_hours": C.GPU_BUDGET_H, "cpu_core_hours": C.CPU_BUDGET_H, "wall_clock_hours": C.WALL_LIMIT_H,
                   "disk_gib": C.DISK_CAP_GIB, "hf_cache_gib": C.HF_CACHE_CAP_GIB, "vram_cap_gib": C.GPU_CAP_GIB,
                   "cpu_threads": C.CPU_THREADS, "min_data2_free_gib": 150.0, "min_data_free_gib": 100.0,
                   "job_timeout_factor": 3.0, "silence_kill_min": 20},
        "assets": {
            "random2m_dino": "/data2/monet/random-2m/dino-substrate.f32.npy",
            "random2m_clip": "/data2/monet/random-2m/clip-substrate.f32.npy",
            "random2m_siglip": "/data2/monet/siglip-random-2m/substrate.f32.npy",
            "random2m_manifest": "/data2/monet/random-2m/manifest.json",
            "pca768_model": "/data2/monet/random-dino-6m/pca768-model.npz",
            "thumbs_dir": "/data2/monet/pool-20m-thumbs256/shards",
            "pool20m_manifest": "/data2/monet/pool-20m/manifest.json",
            "pool20m_ids": "/data2/monet/pool-20m/id.npy",
            "pairs_parquet": "/data2/monet/neomme-pairs-250k/pairs.parquet",
            "captions_parquet": "/data2/latent-basemap-research/plato-20261126-captions/caption_original_250k.parquet",
            "r1_cache": "/data2/latent-basemap-research/plato-20261126/cache",
            "r1_p0": "/data2/latent-basemap-research/plato-20261126/p0",
            "r1_p1": "/data2/latent-basemap-research/plato-20261126/p1",
            "r1_p5_split": "/data2/latent-basemap-research/plato-20261126/p5_pre/monet250k_split.npz",
            "r5_maps": "/data2/latent-basemap-research/plato-20261126-r5/maps",
            "r5_r1": "/data2/latent-basemap-research/plato-20261126-r5/r1",
            "r6_h1": "/data2/latent-basemap-research/plato-20261126-r6/h1",
            "r6_settings": "/data2/latent-basemap-research/plato-20261126-r6/frozen-settings.json",
            "r7_root": "/data2/latent-basemap-research/plato-20261126-r7",
            "fw500_chunks": "/data/chunks/fineweb-edu-sample-10BT-chunked-500/train",
            "fw500_jina": "/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-v5-nano/train",
            "fw500_colbert": "/data/embeddings/fineweb-edu-sample-10BT-chunked-500-jina-colbert-v2/train",
            "fw120_chunks": "/data/chunks/fineweb-edu-sample-10BT-chunked-120/train",
            "fw120_minilm": "/data/embeddings/fineweb-edu-sample-10BT-chunked-120-all-MiniLM-L6-v2/train",
            "surgery_frozen": "/data2/latent-basemap-research/local-surgery-20261123/frozen-settings-final.json",
            "dinov2_giant_dir": "/data2/latent-basemap-research/local-surgery-20261123/s0/models/dinov2-giant",
        },
        "map_builder": MAP_BUILDER,
        "common": {"map_seeds": [42, 43, 44], "ks": [15, 100, 400], "room_ks": [150, 2000], "truth_k": 400,
                   "shuffle_seed": 8128, "n_boot": 1000, "anchor_n": 25000,
                   "reading_native_denominator": "best of the three native-B seeds (conservative), as rounds 3-7"},
        "u3_rule": U3_RULE,
        "e0": {
            "jina": {"rows": 128, "median_cos_min": 0.999, "min_cos_min": 0.995, "rope_theta": 250000.0, "dtype": "float32",
                     "max_seq_length": 512, "seed": 11,
                     "reading": "128 rows spread over the first 5,000,000 fw500 rows; plus round 1's 128-row contract (jina_contract_check, min 0.999); control: the saved vector one row later must fail"},
            "minilm": {"per_shard_head": 64, "per_shard_tail": 64, "random_rows": 512, "cos_min": 0.999, "max_seq_length": 256, "seed": 12,
                       "reading": "round 5's row-for-row proof on every fw120 shard the first 5,000,000 rows touch"},
            "nomic": {"rows": 256, "cos_min": 0.999, "model": "nomic-ai/nomic-embed-text-v1.5", "dtype": "bfloat16",
                      "max_seq_length": 512, "prefix": "search_document: ",
                      "reading": "round 1/5 contract: re-embed 256 of round 1's FineWeb-500 query rows, compare with round 1's saved Nomic cache, cos >= 0.999 per row"},
            "thumbs": {"sample_rows": 1000, "seed": 13, "clip_model": "openai/clip-vit-base-patch32", "siglip_rows": 256,
                       "siglip_cos_min": 0.999, "nn_k": 15, "clip_selfcos_reembed_line": 0.97,
                       "reading": "row -> thumbnail by random-2m shard idx == thumb shard idx, local row (the recipe that built siglip-random-2m); SigLIP 2 re-embedded on the same thumbnails must reproduce siglip-random-2m (same input) at >= 0.999 (row-alignment proof, control = next row); CLIP-B/32 and DINOv2-g thumbnails vs stored full-resolution vectors are drift measurements"},
            "pairs": {"pca_check_rows": 2000, "pca_max_abs": 2e-3},
            "flatness": {"n_queries": 1000, "seed": 14, "pilot_k": 4096, "pilot_rows": 262144, "flat_line": 0.25,
                         "reading": "the map's rule (place_rows_ms10) weights the 15 placement centroids by rank, 1/(r+1), not by similarity; the rank-weight ratio is 15 for every query by construction and is printed. What can be flat is the similarity profile: flat if the median top1-minus-top15 cosine gap of SigLIP text queries is below flat_line times that of image queries. A temperature on similarities cannot change this rule's top-15 lists or its rank weights, so the temperature variant would be the same placement; if flat, this is said and no no-op variant is run"},
            "smoke": {"n": 10000, "dim": 32, "k_fine": 256, "seed": 15},
        },
        "e1": {
            "n_query": 10000, "query_seed": 20261126, "k_fine": 65536, "k_coarse": 2048,
            "w_grid": [0.0, 0.25, 0.5, 0.75, 1.0], "w_three_seeds": [0.0, 0.5, 1.0], "w_seed42_only": [0.25, 0.75],
            "candidate_w": [0.25, 0.5, 0.75],
            "centering": {"image": "per modality: subtract the mean over the map's reference rows, then L2 (x_dino after the production PCA-768 and L2)",
                          "text": "SigLIP text minus the mean of the same text type over the fit split (caption_original: SigLIP text of the fit rows' original captions; florence: round 1's mu_txt on the fit split), then L2",
                          "reading": "plan: 'mean-centered per modality before L2-norm'; frozen before E0 ran; uncentered cone statistics reported in E0"},
            "truth": {"primary": "raw (uncentered) encoder space: L2(PCA768(DINOv2)) and L2(SigLIP 2), as rounds 1-6",
                      "secondary": "centered space the map is built in (printed)"},
            "balance": {"reading": "best balance point on seed 42 = the candidate w maximising min(B100 ratio on DINOv2 truth, B100 ratio on SigLIP 2 truth), ratios against the best of three seeds of w=1 and w=0; ties to 0.5; if it is 0.25 or 0.75, seeds 43 and 44 are run there"},
            "pca": {"dim": 768, "fit_rows": 500000, "seed": 16,
                    "text_slice": "SigLIP slice of each fine centroid of the PCA map = L2 mean of its members' x_siglip (members = nearest fine centroid in the PCA space); stored beside the map, so query-time bytes equal the fused map's slices"},
            "text": {"types": ["orig", "florence"], "expected_rows": 83100, "rooms": [150, 2000],
                     "word_bins": [[1, 4], [5, 10], [11, 25], [26, 100000]],
                     "source_groups": {"LAION": ["laion"], "COYO": ["coyo"], "CC12M": ["cc12m"], "generated prompts": ["synthetic-z-image", "synthetic-flux-schnell", "synthetic-flux-klein"]}},
            "rule": {"min_b100_ratio": 0.85, "flag_b15_ratio": 0.75, "min_six150_orig_pct": 70.0,
                     "reading": "some w in {0.25, 0.5, 0.75}, every one of three map seeds: B100 ratio >= 0.85 on DINOv2 truth AND on SigLIP 2 truth (ratios over the best seed of w=1 resp. w=0) AND caption_original six-room share at 150 rooms >= 70.0%"},
            "fusion_worth": {"text_within_pts": 2.0,
                             "reading": "A2: fused beats w=0 on DINOv2-truth B100 by more than the seed spread (fused worst seed minus w=0 best seed > the larger of the two arms' max-minus-min over seeds) while its worst-seed caption_original six-room share is within 2 points of w=0's best seed"},
            "baselines": {"translator": "round 6 mixed-trained (mixed_cos_s42/43/44.pt) on caption_original Qwen3 vectors, output centered like x_dino, placed on the w=1 maps",
                          "retrieve": "SigLIP 2 (raw cosine) top-1 among the 100,000 held-out images (round 6's restricted gallery), the hit image's placed position on each map",
                          "reading": "fused minus baseline reported with paired bootstrap CIs: fused worst seed vs the baseline's best (seed x translator)"},
            "controls": {"shuffled_fusion_w": 0.5, "shuffled_fusion_seed": 8128, "random_text_seed": 8129},
            "fp16_bytes": 2,
        },
        "e4": {
            "fw500": {"n_rows": 5000000, "n_query": 10000, "query_seed": 20261127, "k_fine": 131072, "k_coarse": 2048,
                      "A": "jina", "B": "nomic", "jina_store": "saved fp16 shards (/data/embeddings), first 5,000,000 rows in shard order",
                      "reading": "map rows = the first 5,000,000 rows minus the 10,000 query rows; anchors = 25,000 map rows"},
            "fw120": {"n_rows": 5000000, "n_query": 10000, "query_seed": 20261128, "k_fine": 65536, "k_coarse": 2048,
                      "A": "minilm", "B": "nomic",
                      "reading": "A3 production arm: saved all-MiniLM-L6-v2 (after round 5's row-for-row proof) as the frozen map, Nomic v1.5 embedded on the same rows; ~76 rows per centroid"},
            "nomic_embed": {"batch_size": 256, "call_rows": 65536, "store": "float16"},
            "e4b": {"pair": "nomic_onto_jina", "row_set": "round 1 fw1m (1,000,000 reference rows, 4,096 queries)",
                    "a_maps": {"42": "plato-20261126/p1/frozen_jina1m_map", "43": "plato-20261126-r5/maps/fw1m_jina_s43", "44": "plato-20261126-r5/maps/fw1m_jina_s44"},
                    "same_dist": {"n": 100000, "shards": [10, 11], "seed": 20261129},
                    "topical": {"withheld_frac": 0.20, "seed": 20261130},
                    "score_arrivals_n": 10000, "familiar_probe_n": 10000, "native_k_fine": 32768,
                    "ctrl_seed": 8130,
                    "reading": "B = Nomic instead of the plan's Qwen3: the frozen local-surgery code allocates its new-centroid buffers as 768-d (r4_core.apply_arrival_r4), so 1024-d Qwen3 arrivals cannot pass through it unmodified; Nomic onto Jina (768-d) is the other 500-token pair that passed round 3/5. Arrivals' Nomic vectors come from E4a's embedding of the first 5,000,000 rows. Same-distribution arrivals: 100,000 rows of fw500 shards 10-11 in no round-1 role. New territory: round 2's topical split (rows whose nearest coarse centroid of map A is in a random 20% of the coarse centroids are withheld from the map; the map is cut by dropping those coarse centroids and the fine centroids nearest them), per map seed"},
            "rule": {"arrival_min_ratio": 0.90, "existing_max_loss_pts": 0.5, "same_dist_max_on_new": 0.05,
                     "reading": "A3: E4 met for an arm if, worst of three seeds, its E4a meets U3 (kept150 >= 0.75) AND E4b: same-distribution and new-territory arrivals >= 0.90 of native B15 and B100, pre-existing rows lose <= 0.5 pts at 15 and 100 for both batches, and <= 5% of same-distribution arrivals end on newly minted centroids. E4b runs on 500-token maps only (as planned), so the production arm's surgery clause is the 500-token evidence; flagged"},
            "e4c": {"jaccard_line": 0.80, "shift_line_radii": 0.25, "exemplars_k": 10, "exemplar_line": 0.5},
            "trained_top_extra": {"min_gpu_h_left": 0.7},
        },
        "e3": {
            "stayer_max_move_radii": 0.5, "jumper_min_move_radii": 1.0, "diagnostics": [1, 5, 6],
            "optional_diagnostics": [2, 3, 4], "reading_examples": {"fw500": 15, "fw120": 15, "seed": 31, "excerpt_chars": 200},
            "colbert_max_rows": 50000, "auroc_seed": 32,
            "reading": "A5: diagnostics 1, 5 and 6 and the reading aid; 2-4 only if time remains. Jumpers/stayers per configuration and map-A seed 42 from saved keep-fine coordinates (no new maps, no new embeddings)",
        },
        "e2": {
            "n_map": 500000, "n_query": 10000, "k_fine": 16384, "k_coarse": 2048, "batch": 128,
            "models": {"dinov2_base": {"hf": "facebook/dinov2-base", "dim": 768, "dtype": "bfloat16", "pool": "CLS (last_hidden_state[:,0]) L2"},
                       "dinov2_giant": {"path": "local-surgery s0/models/dinov2-giant", "dim": 1536, "dtype": "bfloat16", "pool": "CLS L2 (s0_embed.py preprocessing)"},
                       "clip_b32": {"hf": "openai/clip-vit-base-patch32", "dim": 512, "dtype": "float16", "pool": "get_image_features L2"},
                       "clip_l14": {"hf": "openai/clip-vit-large-patch14", "dim": 768, "dtype": "float16", "pool": "get_image_features L2"}},
            "pairs": [["dinov2_giant", "dinov2_base"], ["clip_l14", "clip_b32"]],
            "impl_check_rows": 64, "impl_cos_min": 0.999,
            "reading": "A4: both DINOv2 models and both CLIP models embedded from the same 256px thumbnails on the first 500,000 random-2m rows (map) plus the next 10,000 (queries); stored-vector pairs (DINOv2-B thumbnails vs stored ViT-g; CLIP-L thumbnails vs stored B/32) are a labelled extra. No saved vectors exist for any encoder on these thumbnails except SigLIP 2, so the 0.999 reproduction line is applied to the implementation (our preprocessing + forward vs the Hugging Face processor on the same thumbnails); agreement with the stored full-resolution vectors is reported as drift (E0). E2 is decided on the thumbnail-matched arms",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--amend", nargs="*", default=None, help="dotted.key=<json>")
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    if a.amend is None:
        if C.SETTINGS.exists():
            raise SystemExit("freeze exists; use --amend")
        C.write_settings(initial(), "initial freeze (before E0)")
        return 0
    doc, _ = C.load_settings()
    new = copy.deepcopy(doc)
    for kv in a.amend:
        k, v = kv.split("=", 1)
        cur = new
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = json.loads(v)
    if not a.reason:
        raise SystemExit("an amendment needs --reason")
    C.write_settings(new, a.reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
