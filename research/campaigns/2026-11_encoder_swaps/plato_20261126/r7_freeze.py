"""Build round 7's frozen settings by code from round 5's freeze and print the diff.

  python r7_freeze.py initial [start_epoch]
  python r7_freeze.py amend --set KEY=JSON ... --reason TEXT
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r7_common as R  # noqa: E402


def r7_block(r5_sha: str) -> dict:
    return {
        "round5_settings_sha256": r5_sha,
        "plan": "/home/enjalot/code/latent-labs/guides/plan-plato-round7-20261126.md",
        "out_root": str(R.R7_ROOT),
        "method_keep_fine": "round 3 U3 `transfer` = round 4/5 `keep-fine` (r3_u3.transfer_centroids, r4_l1.place), unchanged",
        "ks": [15, 100, 400],
        "room_ks": [150, 2000],
        "native_seeds": [42, 43, 44],
        "a_map_seeds": [42, 43, 44],
        "native_denominator": "max over the three native-B maps (rounds 3 and 5)",
        "shuffle_seed": 8128,
        "truth_k": 400,
        "rule_min_ratio": 0.90,
        "rule_min_room_kept_150": 0.80,
        "rule_max_median_move_radii": 1.0,
        "m1": {
            "type": "measurement, no rule",
            "subset_seed": 20261127,
            "subset_n": 1000000,
            "subset_reading": "a seeded random 1,000,000 of round 5's 2,000,000 fw120 reference rows (sorted); queries (4,096) and anchors (25,000) unchanged; exact truth recomputed against the subset",
            "map_builder": "round 5's builder unchanged (r5.r1.map_builder); at 1M rows its counts give k_c = 2048, k_f = 32768, the same centroid counts as the 500-token 1M maps",
            "configs": [
                ["jina_onto_nomic", "nomic", "jina", "fw120"], ["nomic_onto_jina", "jina", "nomic", "fw120"],
                ["jina_onto_nomic", "nomic", "jina", "fw120_1m"], ["nomic_onto_jina", "jina", "nomic", "fw120_1m"],
                ["minilm_onto_bge", "bge", "minilm", "fw120_1m"], ["bge_onto_minilm", "minilm", "bge", "fw120_1m"],
            ],
            "beside": "round 5's rows: jina_onto_nomic (a) and nomic_onto_jina (b) on fw1m 500-token; minilm_onto_bge and bge_onto_minilm (d) on fw120 2M",
            "controls": "ctrl-keep-fine (membership permuted, shuffle_seed, first A seed) and the untouched A map; native-aligned not run (no rule in M1)",
            "describe_pairs": ["bge_onto_minilm", "minilm_onto_bge", "jina_onto_minilm", "minilm_onto_nomic", "minilm_onto_jina"],
            "describe_reference_pairs": ["nomic_onto_minilm", "qwen3_onto_jina"],
            "describe_room_k": 150,
            "describe_flags": {
                "small_centroid": "old fine centroid's member count <= the row-weighted 25th percentile of member counts on that map",
                "near_border": "distance to the room's edge (distance to the bisector plane between the nearest and second-nearest room centre, in A's 3D layout) divided by the room's radius <= its row-weighted 25th percentile",
                "nn_changed": "the row's nearest transferred centroid in the new encoder (top-1 by cosine) is not its old fine centroid",
                "top_rooms": "the row's old room is among the 10% of rooms (15 of 150) with the highest share of rows changing room",
            },
            "flag_quantile": 0.25,
            "top_room_frac": 0.10,
        },
        "m2": {
            "type": "decision test (rule M2)",
            "arm": "keep-fine-local(m): each existing row's 15 placement centroids are the 15 most similar (new-encoder cosine) among the m transferred centroids nearest on the map (3D, kept centroids' positions) to its old fine centroid, that centroid included; then the map's rule (place_rows_ms10). New rows (queries) placed as keep-fine, unconfined.",
            "m_grid": [15, 50, 150, 500],
            "select_config": "qwen3_onto_jina (fw1m, A = Jina maps seeds 42, 43, 44)",
            "select_tol": 0.01,
            "select_reading": "smallest m with |ratio(local) - ratio(keep-fine)| <= 0.01 at k = 15 and at k = 100 on every one of the three A seeds (absolute difference: the stricter reading of 'within'); the one-sided reading (shortfall <= 0.01) is printed beside; if no m qualifies, m = the largest of the grid and the criterion is recorded as not met",
            "m_frozen": None,
            "confirm_text": ["jina_onto_qwen3", "jina_onto_nomic", "qwen3_onto_jina", "nomic_onto_jina", "qwen3_onto_jina_all",
                             "qwen3_onto_jina_then_nomic", "bge_onto_minilm", "minilm_onto_bge", "nomic_onto_minilm", "jina_onto_minilm",
                             "minilm_onto_nomic", "minilm_onto_jina", "m1:jina_onto_nomic@fw120", "m1:nomic_onto_jina@fw120",
                             "m1:jina_onto_nomic@fw120_1m", "m1:nomic_onto_jina@fw120_1m", "m1:minilm_onto_bge@fw120_1m", "m1:bge_onto_minilm@fw120_1m"],
            "confirm_vision": ["clip_onto_siglip2", "siglip2_onto_dino", "clip_onto_dino"],
            "vision_a_maps": {"siglip2": "round 1 native_siglip2_map_s42 (round 3's map A), s43, s44", "dino": "M1 level 18 placed on MONET 2M (one map; no seeds exist)"},
            "chain_reading": "two confined swaps: step 2's old centroid of a row is the first of its 15 confined step-1 placement centroids (the one it was placed around); neighbourhoods by the step-1 kept centroids' positions; included in the 500-token set of the rule (conservative; it was a measurement in round 5)",
            "rule_500_configs": ["jina_onto_qwen3", "jina_onto_nomic", "qwen3_onto_jina", "nomic_onto_jina", "qwen3_onto_jina_all", "qwen3_onto_jina_then_nomic"],
            "rule_120_pairs": ["bge_onto_minilm", "minilm_onto_bge", "nomic_onto_minilm", "jina_onto_minilm", "minilm_onto_nomic", "minilm_onto_jina"],
            "rule_120_min_pairs": 5,
            "rule_max_quality_drop": 0.02,
            "rule_quality_drop_reading": "per configuration (every text configuration of rounds 5 and 7) and per A seed, ratio(local) >= ratio(keep-fine) - 0.02 at k = 15 and at k = 100",
            "rule": "M2 met iff, with the frozen m, keep-fine-local meets round 3's rule (ratio15, ratio100 >= 0.90 of the best native map; >= 0.80 of rows in their 150-room room; median move < 1 radius) on every A seed of every 500-token configuration and of at least 5 of round 5's six 120-token pairs, and the quality-drop clause holds everywhere",
            "control": "ctrl-local-shuffled: confinement around a random row's old centroid (assignment permuted with shuffle_seed), first A seed of every configuration; must fail quality",
            "confined_check": "rows whose 15 confined placement centroids (ordered) differ from keep-fine's are 'confined'; queries scored (k = 15, 100) only against them: exact new-encoder truth among those rows vs 3D neighbours among those rows, for keep-fine-local, keep-fine and the best native seed",
            "confined_check_ks": [15, 100],
            "gather_bytes": 1.0e9,
            "selfcheck_rows": 256,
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
    ap.add_argument("start", nargs="?", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--reason", default="")
    a = ap.parse_args()
    if a.mode == "initial":
        if R.R7_SETTINGS.exists():
            raise SystemExit("round-7 freeze exists; use amend")
        r5, r5_sha = R.load_round5_final()
        doc = copy.deepcopy(r5)
        doc["version"] = "plato-r7-20261126"
        doc["limits"]["gpu_stage_hours_max"] = R.GPU_BUDGET_H
        doc["limits"]["cpu_core_hours_max"] = R.CPU_BUDGET_H
        doc["limits"]["disk_new_gib_max"] = R.DISK_CAP_GIB
        doc["limits"]["wall_clock_hours_max"] = R.WALL_LIMIT_H
        doc["r7"] = r7_block(r5_sha)
        if not R.R7_START_FILE.exists():
            R.assert_writable(R.R7_START_FILE)
            R.R7_START_FILE.write_text(json.dumps({"start_epoch": float(a.start) if a.start else time.time()}) + "\n")
        R.write_r7_settings(doc, reason=f"initial round-7 freeze built from round 5 freeze {r5_sha}")
        return 0
    if not a.reason:
        raise SystemExit("--reason required")
    doc, _ = R.load_r7_settings()
    for kv in a.set:
        k, v = kv.split("=", 1)
        _set(doc, k, json.loads(v))
    R.write_r7_settings(doc, reason=a.reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
