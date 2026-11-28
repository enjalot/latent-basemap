"""Plato round 7, M1: what costs stability on 120-token maps (measurement, no rule).

Part 1: keep-fine on the configurations that separate chunk length, row count and encoder:
  Jina <-> Nomic on round 5's 2M 120-token rows (maps from round 5);
  Jina <-> Nomic and MiniLM <-> bge-small on a 1M subset of those rows (maps built here with round
  5's builder at the same centroid counts as the 500-token 1M maps).
  Three frozen-map seeds each, native-B denominators (three seeds), shuffled control, untouched A map.
  keep-fine coordinates are saved for M2 and for part 2.
Part 2: which rows change room. For round 5's five missing 120-token pairs (and reference pairs:
  the one passing 120-token pair and Qwen3 onto Jina at 500 tokens), and M1's configurations, the
  share of room changes (150 rooms) carried by each of four flags fixed in the freeze.

  python r7_m1.py [--part 1 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r7_common as R  # noqa: E402
from experiments.plato_20261126 import r7_engine as E  # noqa: E402
from experiments.plato_20261126 import r4_l1  # noqa: E402
from experiments.plato_20261126.r3_u3 import Rooms, transfer_centroids  # noqa: E402
from experiments.plato_20261126.plato_metrics import l2_normalize  # noqa: E402

R.repatch_imported()
TAG = "r7_m1"
OUT = R.R7_ROOT / "m1"
EXPECTED = {
    "r7.ks": [15, 100, 400],
    "r7.room_ks": [150, 2000],
    "r7.native_seeds": [42, 43, 44],
    "r7.a_map_seeds": [42, 43, 44],
    "r7.shuffle_seed": 8128,
    "r7.truth_k": 400,
    "r7.m1.subset_seed": 20261127,
    "r7.m1.subset_n": 1000000,
    "r7.m1.flag_quantile": 0.25,
    "r7.m1.top_room_frac": 0.10,
    "r7.m1.describe_room_k": 150,
    "r7.m1.describe_pairs": ["bge_onto_minilm", "minilm_onto_bge", "jina_onto_minilm", "minilm_onto_nomic", "minilm_onto_jina"],
    "r7.m1.describe_reference_pairs": ["nomic_onto_minilm", "qwen3_onto_jina"],
    "r5.r1.map_builder.k_coarse": 2048,
    "r5.r1.map_builder.k_fine": 32768,
    "r5.r1.map_builder.emeans_epochs": 5,
    "r5.r1.map_builder.fine_seed_offset": 1000,
    "r5.r1.map_builder.chain_rfrac": 0.45,
    "r5.r1.map_builder.chain_K": 15,
    "stats.query_n_boot": 1000,
}
R5_PAIRS = {"bge_onto_minilm": ("minilm", "bge", "fw120"), "minilm_onto_bge": ("bge", "minilm", "fw120"),
            "nomic_onto_minilm": ("minilm", "nomic", "fw120"), "jina_onto_minilm": ("minilm", "jina", "fw120"),
            "minilm_onto_nomic": ("nomic", "minilm", "fw120"), "minilm_onto_jina": ("jina", "minilm", "fw120"),
            "qwen3_onto_jina": ("jina", "qwen3", "fw1m")}


def describe(posA, pos_new, rooms: Rooms, memb, cnt, keep, top1_kept, settings) -> dict:
    """Room changes at 150 rooms and the four flags of the freeze."""
    c = settings["r7"]["m1"]
    qtl, top_frac = float(c["flag_quantile"]), float(c["top_room_frac"])
    before = rooms.before
    after = rooms.room_of(pos_new)
    changed = after != before
    move = np.linalg.norm(np.asarray(pos_new, np.float64) - posA, axis=1) / rooms.radius[before]
    far = move > 1.0
    size = cnt[memb].astype(np.float64)
    t_small = float(np.quantile(size, qtl))
    small = size <= t_small
    _, ii = rooms.tree.query(posA, k=2, workers=12)
    if not ((ii[:, 0] == before) | (ii[:, 1] == before)).all():
        raise RuntimeError("HARD STOP: a row's room is not among its two nearest room centres")
    other = np.where(ii[:, 0] == before, ii[:, 1], ii[:, 0])
    c1, c2 = rooms.center_cut[before], rooms.center_cut[other]
    d1 = np.linalg.norm(posA - c1, axis=1); d2 = np.linalg.norm(posA - c2, axis=1)
    edge = (d2 ** 2 - d1 ** 2) / (2.0 * np.linalg.norm(c2 - c1, axis=1))
    edge_r = edge / rooms.radius[before]
    t_border = float(np.quantile(edge_r, qtl))
    border = edge_r <= t_border
    old_kept = np.searchsorted(keep, memb)
    assert np.array_equal(keep[old_kept], memb)
    nn_changed = top1_kept != old_kept
    K = rooms.k
    n_room = np.bincount(before, minlength=K)
    ch_room = np.bincount(before, weights=changed.astype(np.float64), minlength=K)
    rate = np.where(n_room > 0, ch_room / np.maximum(n_room, 1), -1.0)
    n_top = max(1, int(round(top_frac * K)))
    top_rooms = np.argsort(-rate, kind="stable")[:n_top]
    in_top = np.isin(before, top_rooms)
    flags = {"small_centroid": small, "near_border": border, "nn_changed": nn_changed, "top_rooms": in_top}
    out = {"n_rows": int(len(before)), "changed_share": float(changed.mean()), "far_share": float(far.mean()),
           "far_among_changed": float(far[changed].mean()) if changed.any() else None,
           "thresholds": {"small_centroid_members_le": t_small, "near_border_radii_le": t_border, "top_rooms_n": n_top},
           "flags": {}}
    for name, f in flags.items():
        out["flags"][name] = {
            "share_all": float(f.mean()), "share_of_changed": float(f[changed].mean()) if changed.any() else None,
            "share_of_far": float(f[far].mean()) if far.any() else None,
            "change_rate_flagged": float(changed[f].mean()) if f.any() else None,
            "change_rate_unflagged": float(changed[~f].mean()) if (~f).any() else None}
    any3 = small | border | nn_changed
    out["any_of_first_three_share_of_changed"] = float(any3[changed].mean()) if changed.any() else None
    out["none_of_four_share_of_changed"] = float((~(any3 | in_top))[changed].mean()) if changed.any() else None
    out["nn_changed_and_border_share_of_changed"] = float((nn_changed & border)[changed].mean()) if changed.any() else None
    out["nn_changed_not_border_share_of_changed"] = float((nn_changed & ~border)[changed].mean()) if changed.any() else None
    out["border_not_nn_changed_share_of_changed"] = float((~nn_changed & border)[changed].mean()) if changed.any() else None
    return out


def run_config(name, A, B, kind, D, settings, sha, out, n_boot):
    cfg = settings["r7"]
    ks = [int(k) for k in cfg["ks"]]
    key = f"{name}@{kind}"
    t0 = time.monotonic()
    EA, EB = D.enc(A), D.enc(B)
    XA, XB, QB = EA["ref"], EB["ref"], EB["query"]
    nnA, nnB = D.truth(A), D.truth(B)
    n_ref = len(XA)
    res = {"pair": name, "A": A, "B": B, "data": kind, "n_ref": n_ref, "n_query": int(len(QB)), "arms": {}, "per_seed": {}, "describe": {}}

    def rec(arm, qpos, rpos, rooms=None, posA=None):
        r = E.score_arm(qpos, rpos, nnB, nnA, ks, n_boot, rooms, posA)
        res["arms"][arm] = r
        R.log(TAG, f"{key} {arm}: B15 {r['B_truth']['k15']['mean']:.2f} B100 {r['B_truth']['k100']['mean']:.2f}"
              + (f" kept150 {r['stability']['150']['room_kept']:.3f} move {r['stability']['150']['move_median_radii']:.2f}" if rooms else ""))
        out[key] = res
        R.write_result(OUT / "m1_results.json", out, settings, sha)

    for s in cfg["native_seeds"]:
        nb = E.get_map(D, B, int(s), settings)
        rec(f"native-s{s}", nb["pos_q"], nb["pos_ref"])
    for i, sA in enumerate(E.a_seeds(D, A, settings)):
        R.check_all(TAG); R.heartbeat()
        tmap = E.get_map(D, A, sA, settings)
        Cf = np.ascontiguousarray(l2_normalize(np.asarray(tmap["c_fine"], np.float32)))
        Wf = np.asarray(tmap["w_fine"], np.float64)
        posA = tmap["pos_ref"].astype(np.float64)
        assert len(posA) == n_ref and len(tmap["pos_q"]) == len(QB)
        memb = E.membership(XA, Cf)
        k = len(Cf)
        cnt_all = np.bincount(memb, minlength=k)
        rooms = {K: Rooms(Wf, cnt_all.astype(np.float64), int(K), posA) for K in cfg["room_ks"]}
        rec(f"A-map-s{sA}", tmap["pos_q"], tmap["pos_ref"].astype(np.float32), rooms, posA)
        Cb, keep, cnt = transfer_centroids(memb, XB, k)
        Wk = Wf[keep]
        pr, pq = r4_l1.place(XB, Cb, Wk), r4_l1.place(QB, Cb, Wk)
        res["per_seed"][str(sA)] = {"k_fine": k, "centroids_kept": int(len(keep)), "members_median": float(np.median(cnt[keep])),
                                    "rows_per_centroid_mean": float(n_ref / len(keep))}
        rec(f"keep-fine@A{sA}", pq, pr, rooms, posA)
        R.save_npz(OUT / "coords" / f"{name}@{kind}_A{sA}.npz", pos_ref=pr, pos_q=pq, room_centers150=rooms[150].center_cut,
                   room_before150=rooms[150].before.astype(np.int32), room_radius150=rooms[150].radius)
        I1, _ = E.top15_unconfined(XB, Cb)
        res["describe"][str(sA)] = describe(posA, pr, rooms[150], memb, cnt, keep, I1[:, 0].astype(np.int64), settings)
        if i == 0:
            perm = np.random.default_rng(int(cfg["shuffle_seed"])).permutation(n_ref)
            Cs, keep_s, _ = transfer_centroids(memb[perm], XB, k)
            assert np.array_equal(keep_s, keep)
            rec(f"ctrl-keep-fine@A{sA}", r4_l1.place(QB, Cs, Wk), r4_l1.place(XB, Cs, Wk), rooms, posA)
            del Cs
        del Cb
    res["wall_s"] = round(time.monotonic() - t0, 1)
    out[key] = res
    R.write_result(OUT / "m1_results.json", out, settings, sha)


def describe_r5(name, D, settings, sha, out):
    """Part 2 on a round-5 pair, from round 5's saved keep-fine coordinates (read-only)."""
    A, B, kind = R5_PAIRS[name]
    EA, EB = D.enc(A), D.enc(B)
    rec = {"pair": name, "A": A, "B": B, "data": kind, "source": "round 5 coords", "per_seed": {}}
    for sA in E.a_seeds(D, A, settings):
        R.check_all(TAG); R.heartbeat()
        tmap = E.get_map(D, A, sA, settings)
        Cf = np.ascontiguousarray(l2_normalize(np.asarray(tmap["c_fine"], np.float32)))
        Wf = np.asarray(tmap["w_fine"], np.float64)
        posA = tmap["pos_ref"].astype(np.float64)
        memb = E.membership(EA["ref"], Cf)
        cnt_all = np.bincount(memb, minlength=len(Cf))
        rooms = Rooms(Wf, cnt_all.astype(np.float64), 150, posA)
        z = np.load(E.R5_COORDS / f"{name}_A{sA}.npz")
        if not np.array_equal(z["room_before150"], rooms.before.astype(np.int32)):
            raise RuntimeError(f"HARD STOP: rooms differ from round 5's saved rooms for {name}@A{sA}")
        Cb, keep, cnt = transfer_centroids(memb, EB["ref"], len(Cf))
        I1, _ = E.top15_unconfined(EB["ref"], Cb)
        rec["per_seed"][str(sA)] = describe(posA, z["pos_ref"], rooms, memb, cnt, keep, I1[:, 0].astype(np.int64), settings)
        R.log(TAG, f"describe {name}@A{sA}", json.dumps({k: v["share_of_changed"] for k, v in rec["per_seed"][str(sA)]["flags"].items()}))
    out.setdefault("describe_r5", {})[name] = rec
    R.write_result(OUT / "m1_results.json", out, settings, sha)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="*", default=["1", "2"])
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r7_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    n_boot = int(settings["stats"]["query_n_boot"])
    R.check_all(TAG)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "m1_results.json"
    out = json.loads(p.read_text()) if p.exists() else {}
    if out and out.get("settings_sha256") not in (None, sha):
        raise R.SettingsMismatchError(f"existing m1_results.json ran under {out.get('settings_sha256')}, now {sha}")
    for kk in ("settings_sha256", "settings_used", "timestamp_utc"):
        out.pop(kk, None)
    t0 = time.monotonic()
    data: dict = {}
    with R.gpu_lease("r7-m1", "round 7 M1: 1M maps, keep-fine on 120-token configurations, room-change description", vram_gb=16):
        if "1" in a.part:
            for name, A, B, kind in settings["r7"]["m1"]["configs"]:
                if f"{name}@{kind}" in out and "wall_s" in out[f"{name}@{kind}"]:
                    continue
                for kd in list(data):
                    if kd != kind:
                        del data[kd]
                D = data.setdefault(kind, E.Data(kind, settings))
                D.drop((A, B))
                run_config(name, A, B, kind, D, settings, sha, out, n_boot)
        if "2" in a.part:
            names = list(settings["r7"]["m1"]["describe_pairs"]) + list(settings["r7"]["m1"]["describe_reference_pairs"])
            for name in sorted(names, key=lambda n: R5_PAIRS[n][2], reverse=True):
                if name in out.get("describe_r5", {}):
                    continue
                A, B, kind = R5_PAIRS[name]
                for kd in list(data):
                    if kd != kind:
                        del data[kd]
                D = data.setdefault(kind, E.Data(kind, settings))
                D.drop((A, B))
                describe_r5(name, D, settings, sha, out)
    out["complete"] = all(f"{n}@{k}" in out and "wall_s" in out[f"{n}@{k}"] for n, _, _, k in settings["r7"]["m1"]["configs"])
    R.write_result(p, out, settings, sha)
    R.ledger({"step": "m1_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
