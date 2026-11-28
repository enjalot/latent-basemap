"""Build round 5's frozen settings by code from round 4's final freeze and print the diff.

  python r5_freeze.py initial
  python r5_freeze.py amend --set KEY=JSON ... --reason TEXT
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r5_common as R  # noqa: E402

FW120_EMB = "/data/embeddings/fineweb-edu-sample-10BT-chunked-120-all-MiniLM-L6-v2/train"
FW120_CHUNKS = "/data/chunks/fineweb-edu-sample-10BT-chunked-120/train"


def r5_block(r4_sha: str) -> dict:
    return {
        "round4_final_settings_sha256": r4_sha,
        "plan": "/home/enjalot/code/latent-labs/guides/plan-plato-round5-20261126.md",
        "out_root": str(R.R5_ROOT),
        "r1": {
            "method": "keep-fine = round 3 U3 `transfer` / round 4 L1 `keep-fine` (r3_u3.transfer_centroids, r4_l1.place), unchanged",
            "ks": [15, 100, 400],
            "room_ks": [150, 2000],
            "native_seeds": [42, 43, 44],
            "native_denominator": "max over the three native-B maps (round 3's)",
            "a_map_seeds": [42, 43, 44],
            "a_map_seed_reading": "conservative: every configuration is run on frozen maps A of seeds 42, 43 and 44 where they exist or are built here, and the worst seed decides; the plan's single-seed reading (seed 42) is printed beside it",
            "shuffle_seed": 8128,
            "controls": "ctrl-keep-fine (kept membership permuted across reference rows, shuffle_seed; on the first A seed) must fail; native-aligned (B's native maps aligned to A by Umeyama on the first 25,000 anchor rows) must fail stability",
            "rule_min_ratio": 0.90,
            "rule_min_room_kept_150": 0.80,
            "rule_max_median_move_radii": 1.0,
            "rule_d_min_pairs": 5,
            "rule": "recipe if keep-fine meets the U3 rule (every clause, every A seed) in every configuration of a, b and c and in at least 5 of the 6 directed pairs of d; e reported against the same lines without entering the rule",
            "map_builder": {"k_coarse": 2048, "k_fine": 32768, "emeans_epochs": 5, "fine_seed_offset": 1000,
                            "umap": {"n_components": 3, "n_neighbors": 15, "min_dist": 0.1, "metric": "cosine", "init": "spectral"},
                            "chain_rfrac": 0.45, "chain_K": 15,
                            "recipe": "round 1's build_or_load_chained_3d_map with the chain step through r4_l1.chain (12 single-threaded workers, equality tested in round 4); counts k_c = min(2048, max(64, n/64)), k_f = min(32768, max(2 k_c, n/16))"},
            "truth_k": 400,
            "configs": {
                "a": {"pairs": [["jina_onto_qwen3", "qwen3", "jina"], ["jina_onto_nomic", "nomic", "jina"]],
                      "data": "fw1m (round 1 splits)", "A_maps": "round 1 native_{A}_map_s{42,43,44}",
                      "native_B": "jina: round 1 frozen_jina1m_map (seed 42) and round 5 jina maps seeds 43, 44 (built here, config b)"},
                "b": {"pairs": [["qwen3_onto_jina", "jina", "qwen3"], ["nomic_onto_jina", "jina", "nomic"]],
                      "data": "fw1m (round 1 splits)", "A_maps": "seed 42 = round 1 frozen_jina1m_map; seeds 43, 44 built here on the same rows",
                      "native_B": "round 1 native_{B}_map_s{42,43,44}"},
                "c": {"pairs": [["qwen3_onto_jina_all", "jina", "qwen3"]],
                      "data": "fwall: every aligned FineWeb-Edu 500-token row except round 1's 4,096 query rows (reference); queries = round 1's query rows; anchors = round 1's anchor_25k rows (inside the reference)",
                      "A_maps": "jina maps on fwall, seeds 42, 43, 44 (built here)", "native_B": "qwen3 maps on fwall, seeds 42, 43, 44 (built here)"},
                "d": {"pairs": [["bge_onto_minilm", "minilm", "bge"], ["minilm_onto_bge", "bge", "minilm"],
                                ["nomic_onto_minilm", "minilm", "nomic"], ["jina_onto_minilm", "minilm", "jina"],
                                ["minilm_onto_nomic", "nomic", "minilm"], ["minilm_onto_jina", "jina", "minilm"]],
                      "data": "fw120: 2,000,000 reference + 4,096 query + 25,000 anchor rows of FineWeb-Edu 120-token chunks",
                      "A_maps": "native maps of every encoder on fw120, seeds 42, 43, 44 (built here)", "native_B": "the same maps"},
                "e": {"chain": ["jina", "qwen3", "nomic"], "data": "fw1m",
                      "second_swap_membership": "each reference row's nearest step-1 centroid by its Qwen3 vector (the map as it stands after the first swap); positions kept; vectors = normalised means of members' Nomic vectors",
                      "scored": "quality against Nomic's native maps; stability against the original Jina layout (and against the intermediate Qwen3 layout, measurement)",
                      "beside": "single swap nomic_onto_jina on the same A seed",
                      "A_maps": "jina maps seeds 42, 43, 44 (as b)"},
            },
        },
        "fw120": {
            "emb_dir": FW120_EMB,
            "chunk_dir": FW120_CHUNKS,
            "emb_format": "raw float32 memmap, 384 columns, no header (row count = bytes / 1536)",
            "shards": [0, 1, 2],
            "shard_exclusion_reason": "shards whose saved row count differs from the chunk file's row count are never used (shard 37 has a fractional row count)",
            "selection_seed": 20261126,
            "n_ref": 2000000,
            "n_query": 4096,
            "n_anchor": 25000,
            "text_column": "chunk_text",
            "alignment_proof": {"per_shard_head": 64, "per_shard_tail": 64, "random_selected": 512, "cos_min": 0.999,
                                "reading": "row-for-row: re-embed the chunk text at those row numbers with all-MiniLM-L6-v2 (sentence-transformers, fp32, max_seq_length 256, normalised) and compare with the saved vector at the same row number; every row must reach the line"},
            "encoders": {
                "minilm": {"model": "sentence-transformers/all-MiniLM-L6-v2", "dim": 384, "source": "saved (/data/embeddings), after the alignment proof"},
                "bge": {"model": "BAAI/bge-small-en-v1.5", "dim": 384, "dtype": "float32", "prefix": "", "max_seq_length": 512,
                        "check": "no saved bge-small embeddings exist on this machine (searched /data/embeddings, round 1-4 caches); no cosine check possible"},
                "nomic": {"model": "nomic-ai/nomic-embed-text-v1.5", "dim": 768, "dtype": "bfloat16", "prefix": "search_document: ", "max_seq_length": 512,
                          "check": "round 1's settings (ensure_nomic_fw500); re-embed 256 of round 1's FineWeb-500 query rows and compare with round 1's saved nomic_query cache, cos >= 0.999 per row"},
                "jina": {"model": "jinaai/jina-embeddings-v5-text-nano-retrieval", "dim": 768, "dtype": "float32", "rope_theta": 250000.0, "prefix": "", "max_seq_length": 512,
                         "check": "round 1's load_jina_pinned + jina_contract_check (128 FineWeb-500 rows vs saved) and 256 rows of round 1's P3a 120-token Jina cache (same text, same settings), cos >= 0.999 per row"},
            },
            "store_dtype": "float16",
            "batch_size": {"bge": 512, "nomic": 256, "jina": 128},
        },
        "r2": {
            "neighbor_k": 15,
            "neighbor_frac_pool": 0.01,
            "ami_k": 32768,
            "ami_k_reading": "a fixed 32,768 for every pair (the fine count of every map except DINOv2's M1, whose fine level is 262,144); comparable across pairs",
            "ami_seeds": [42, 43],
            "ami_reading": "round 1's P2 ratio: mean cross-encoder AMI over the 2x2 seed pairs over the mean same-encoder AMI of the two seeds (compute_ari_ami, permutation E[MI] at this K)",
            "emeans_epochs": 5,
            "cka_n": 100000,
            "cka_seed": 0,
            "reading": "description, not a fitted threshold: about a dozen pairs",
        },
        "k1": {
            "pools": {"fit": "the 100,000 fit pairs (round 1 P5-pre train split)", "outside": "every pair outside the 100,000 held-out pairs (train + val + remaining)"},
            "ks": [15, 50],
            "primary": {"pool": "fit", "k": 15},
            "primary_reason": "pre-registered before results: the fit pool is the data the translator was trained on (fair comparison), k = 15 is round 3's retrieve k; other variants are measurements so they are not extra chances",
            "vote_weight": "cosine similarity of the fit caption to the query in Qwen3 space; a room's score = summed weights of the neighbours whose images lie in it (round 4 Q2's vote rule)",
            "levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
            "tops": [1, 3],
            "landing_room": "the top-voted room (caption-knn has no landing point); six-room = that room is the image's room or one of its five nearest (V1's definition)",
            "rule_margin_points": 2.0,
            "rule_reading": "caption-knn (primary variant) minus translate-place, six-room share, full captions, at both levels, against every translate-place seed: point difference >= 2.0 and paired 1,000-resample bootstrap CI lower bound > 0",
            "combination": "rooms alternated [ck1, tr1, ck2, tr2, ck3, tr3], duplicates skipped, capped at three; tr = round 4 Q2 votes of the plain translator (per seed); combination scored for top-1, top-3 and list-in-six-set",
            "lines": {"v1_e150_six": 80.0, "v1_l2_six": 50.0, "q2_e150_top3": 85.0, "q2_l2_top3": 65.0},
            "controls": ["shuffled caption-to-image pairing of the fit pool (seed 8128)", "three largest rooms by mass"],
            "shuffle_seed": 8128,
            "names_target": "round 3's: the map room holding most of the named room's rows",
        },
    }


def _set(doc: dict, dotted: str, value) -> None:
    cur = doc
    parts = dotted.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["initial", "amend"])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    if a.mode == "initial":
        if R.R5_SETTINGS.exists():
            raise SystemExit("round-5 freeze exists; use amend")
        r4, r4_sha = R.load_round4_final()
        doc = copy.deepcopy(r4)
        doc["version"] = "plato-r5-20261126"
        doc["limits"]["gpu_stage_hours_max"] = R.GPU_BUDGET_H
        doc["limits"]["cpu_core_hours_max"] = R.CPU_BUDGET_H
        doc["limits"]["disk_new_gib_max"] = R.DISK_CAP_GIB
        doc["limits"]["wall_clock_hours_max"] = R.WALL_LIMIT_H
        doc["r5"] = r5_block(r4_sha)
        if not R.R5_START_FILE.exists():
            R.assert_writable(R.R5_START_FILE)
            R.R5_START_FILE.write_text(json.dumps({"start_epoch": float(sys.argv[2]) if len(sys.argv) > 2 else time.time()}) + "\n")
        R.write_r5_settings(doc, reason=f"initial round-5 freeze built from round 4 final {r4_sha}")
        return 0
    if not a.reason:
        raise SystemExit("--reason required")
    doc, _ = R.load_r5_settings()
    for kv in a.set:
        k, v = kv.split("=", 1)
        _set(doc, k, json.loads(v))
    R.write_r5_settings(doc, reason=a.reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
