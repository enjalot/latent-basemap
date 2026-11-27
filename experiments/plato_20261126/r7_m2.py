"""Plato round 7, M2: a swap that confines rows to their old neighbourhood (decision test, rule M2).

Arm keep-fine-local(m) (see r7_engine). Modes:
  select   m in the frozen grid on Qwen3 onto the Jina 500-token map only, three A seeds; writes the
           curve and the chosen m by the frozen criterion. No other configuration is touched.
  freeze-m amend the round-7 freeze with r7.m2.m_frozen = the chosen m (diff printed, logged).
  confirm  the frozen m, unchanged, on every text configuration of rounds 5 and 7 and the three
           vision pairs of round 3; control (shuffled old-centroid assignment) on the first A seed;
           keep-fine baseline beside; confined-row check for new arrivals.

  python r7_m2.py select | freeze-m | confirm [--only KEY ...]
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
from experiments.plato_20261126.plato_metrics import faiss_exact_topk, l2_normalize  # noqa: E402

R.repatch_imported()
TAG = "r7_m2"
OUT = R.R7_ROOT / "m2"
EXPECTED = {
    "r7.ks": [15, 100, 400],
    "r7.room_ks": [150, 2000],
    "r7.native_seeds": [42, 43, 44],
    "r7.a_map_seeds": [42, 43, 44],
    "r7.shuffle_seed": 8128,
    "r7.rule_min_ratio": 0.90,
    "r7.rule_min_room_kept_150": 0.80,
    "r7.rule_max_median_move_radii": 1.0,
    "r7.m2.m_grid": [15, 50, 150, 500],
    "r7.m2.select_tol": 0.01,
    "r7.m2.rule_120_min_pairs": 5,
    "r7.m2.rule_max_quality_drop": 0.02,
    "r7.m2.confined_check_ks": [15, 100],
    "r7.m2.gather_bytes": 1.0e9,
    "r7.m2.selfcheck_rows": 256,
    "stats.query_n_boot": 1000,
}
# key: (A, B, data kind, baseline source, chain_to)
TEXT = {
    "jina_onto_qwen3": ("qwen3", "jina", "fw1m", "r5", None),
    "jina_onto_nomic": ("nomic", "jina", "fw1m", "r5", None),
    "qwen3_onto_jina": ("jina", "qwen3", "fw1m", "r5", None),
    "nomic_onto_jina": ("jina", "nomic", "fw1m", "r5", None),
    "qwen3_onto_jina_then_nomic": ("jina", "qwen3", "fw1m", "compute", "nomic"),
    "qwen3_onto_jina_all": ("jina", "qwen3", "fwall", "r5", None),
    "bge_onto_minilm": ("minilm", "bge", "fw120", "r5", None),
    "minilm_onto_bge": ("bge", "minilm", "fw120", "r5", None),
    "nomic_onto_minilm": ("minilm", "nomic", "fw120", "r5", None),
    "jina_onto_minilm": ("minilm", "jina", "fw120", "r5", None),
    "minilm_onto_nomic": ("nomic", "minilm", "fw120", "r5", None),
    "minilm_onto_jina": ("jina", "minilm", "fw120", "r5", None),
    "m1:jina_onto_nomic@fw120": ("nomic", "jina", "fw120", "m1", None),
    "m1:nomic_onto_jina@fw120": ("jina", "nomic", "fw120", "m1", None),
    "m1:jina_onto_nomic@fw120_1m": ("nomic", "jina", "fw120_1m", "m1", None),
    "m1:nomic_onto_jina@fw120_1m": ("jina", "nomic", "fw120_1m", "m1", None),
    "m1:minilm_onto_bge@fw120_1m": ("bge", "minilm", "fw120_1m", "m1", None),
    "m1:bge_onto_minilm@fw120_1m": ("minilm", "bge", "fw120_1m", "m1", None),
}
VISION = {
    "clip_onto_siglip2": ("siglip2", "clip", "m2", "compute", None),
    "siglip2_onto_dino": ("dino", "siglip2", "m2", "compute", None),
    "clip_onto_dino": ("dino", "clip", "m2", "compute", None),
}
ALL = {**TEXT, **VISION}


class Prep:
    """Everything that depends on (configuration, A seed) only: membership, rooms, transferred
    centroids, unconfined top-15 lists, keep-fine positions (loaded from the earlier round's saved
    coordinates where they exist, else computed with the same code), query positions."""

    def __init__(self, key, A, B, D, sA, src, settings):
        self.key, self.sA = key, sA
        EA, EB = D.enc(A), D.enc(B)
        self.XB, self.QB = EB["ref"], EB["query"]
        tmap = E.get_map(D, A, sA, settings)
        Cf = np.ascontiguousarray(l2_normalize(np.asarray(tmap["c_fine"], np.float32)))
        Wf = np.asarray(tmap["w_fine"], np.float64)
        self.posA = tmap["pos_ref"].astype(np.float64)
        assert len(self.posA) == len(self.XB)
        self.memb = E.membership(EA["ref"], Cf)
        k = len(Cf)
        self.rooms = {K: Rooms(Wf, np.bincount(self.memb, minlength=k).astype(np.float64), int(K), self.posA) for K in settings["r7"]["room_ks"]}
        self.Cb, self.keep, cnt = transfer_centroids(self.memb, self.XB, k)
        self.Wk = Wf[self.keep]
        self.anchor = np.searchsorted(self.keep, self.memb)
        assert np.array_equal(self.keep[self.anchor], self.memb)
        self.info = {"k_fine": int(k), "centroids_kept": int(len(self.keep)), "members_median": float(np.median(cnt[self.keep]))}
        self.I15u, _ = E.top15_unconfined(self.XB, self.Cb)
        self.qpos = r4_l1.place(self.QB, self.Cb, self.Wk)
        self.kf_source = src
        if src == "r5":
            z = np.load(E.R5_COORDS / f"{key}_A{sA}.npz")
            self.kf_pos = z["pos_ref"]
            if not np.array_equal(z["room_before150"], self.rooms[150].before.astype(np.int32)):
                raise RuntimeError(f"HARD STOP: rooms differ from the saved round-5 rooms ({key}@A{sA})")
            self.info["kf_query_pos_max_abs_diff_vs_saved"] = float(np.abs(z["pos_q"] - self.qpos).max())
        elif src == "m1":
            name, kind = key.split(":", 1)[1].split("@")
            z = np.load(R.R7_ROOT / "m1" / "coords" / f"{name}@{kind}_A{sA}.npz")
            self.kf_pos = z["pos_ref"]
            if not np.array_equal(z["room_before150"], self.rooms[150].before.astype(np.int32)):
                raise RuntimeError(f"HARD STOP: rooms differ from M1's saved rooms ({key}@A{sA})")
            self.info["kf_query_pos_max_abs_diff_vs_saved"] = float(np.abs(z["pos_q"] - self.qpos).max())
        elif src == "compute":
            self.kf_pos = E.place_I15(self.I15u, self.XB, self.Cb, self.Wk)
        elif src == "none":
            self.kf_pos = None
        else:
            raise ValueError(src)


def local_positions(P: Prep, m: int, anchor: np.ndarray, settings) -> tuple[np.ndarray, np.ndarray, dict]:
    N, n_fix = E.neighbourhoods(P.Wk, m)
    I15, _ = E.top15_local(P.XB, P.Cb, N, anchor, float(settings["r7"]["m2"]["gather_bytes"]))
    pos = E.place_I15(I15, P.XB, P.Cb, P.Wk)
    conf = (I15 != P.I15u).any(1)
    return pos, conf, {"self_inserted": n_fix, "confined_share": float(conf.mean()),
                       "first_centroid_changed_share": float((I15[:, 0] != P.I15u[:, 0]).mean())}


class Config:
    def __init__(self, key, D, settings, sha, out, n_boot, path):
        self.key, self.D, self.settings, self.sha, self.out, self.n_boot, self.path = key, D, settings, sha, out, n_boot, path
        A, B, kind, src, chain = ALL[key]
        self.A, self.B, self.kind, self.src, self.chain = A, B, kind, src, chain
        self.ks = [int(k) for k in settings["r7"]["ks"]]
        self.truthB = D.truth(chain or B)
        self.truthA = D.truth(A)
        self.Eval = D.enc(chain or B)
        nat_enc = chain or B
        self.nat = {}
        self.res = out.setdefault(key, {"key": key, "A": A, "B": B, "C": chain, "data": kind, "kf_source": src, "arms": {}, "per_seed": {}})
        for s in settings["r7"]["native_seeds"]:
            nb = E.get_map(D, nat_enc, int(s), settings)
            self.nat[str(s)] = {"pos_q": nb["pos_q"], "pos_ref": nb["pos_ref"]}
            if f"native-s{s}" not in self.res["arms"]:
                self.record(f"native-s{s}", nb["pos_q"], nb["pos_ref"])

    def record(self, arm, qpos, rpos, rooms=None, posA=None, extra=None):
        r = E.score_arm(qpos, rpos, self.truthB, self.truthA, self.ks, self.n_boot, rooms, posA)
        r.update(extra or {})
        self.res["arms"][arm] = r
        R.log(TAG, f"{self.key} {arm}: B15 {r['B_truth']['k15']['mean']:.2f} B100 {r['B_truth']['k100']['mean']:.2f}"
              + (f" kept150 {r['stability']['150']['room_kept']:.3f} move {r['stability']['150']['move_median_radii']:.2f}" if rooms else ""))
        self.out[self.key] = self.res
        R.write_result(self.path, self.out, self.settings, self.sha)
        return r

    def check(self, qpos, pos_local, pos_kf, conf, Xeval):
        return E.confined_check(self.Eval["query"], Xeval, conf, qpos, pos_local, pos_kf, self.nat, [int(k) for k in self.settings["r7"]["m2"]["confined_check_ks"]])


def run_single(C: Config, sA: int, ms: list[int], with_control: bool, settings):
    R.check_all(TAG); R.heartbeat()
    P = Prep(C.key, C.A, C.B, C.D, sA, C.src, settings)
    ps = C.res["per_seed"].setdefault(str(sA), {})
    ps["info"] = P.info
    if "selfcheck" not in C.res:
        C.res["selfcheck"] = E.selfcheck_local(P.XB, P.Cb, int(settings["r7"]["m2"]["selfcheck_rows"]), float(settings["r7"]["m2"]["gather_bytes"]))
        R.log(TAG, f"{C.key} self-check (m = all centroids equals unconfined)", json.dumps(C.res["selfcheck"]))
        if C.res["selfcheck"]["identical_lists_share"] < 0.99:
            raise RuntimeError(f"HARD STOP: confined search with m = all does not reproduce the unconfined lists: {C.res['selfcheck']}")
    C.record(f"keep-fine@A{sA}", P.qpos, P.kf_pos, P.rooms, P.posA)
    for m in ms:
        pos, conf, inf = local_positions(P, m, P.anchor, settings)
        chk = C.check(P.qpos, pos, P.kf_pos, conf, P.XB)
        C.record(f"local-m{m}@A{sA}", P.qpos, pos, P.rooms, P.posA, extra={"confine": inf, "confined_check": chk})
    if with_control:
        perm = np.random.default_rng(int(settings["r7"]["shuffle_seed"])).permutation(len(P.anchor))
        for m in ms:
            pos, conf, inf = local_positions(P, m, P.anchor[perm], settings)
            C.record(f"ctrl-local-shuffled-m{m}@A{sA}", P.qpos, pos, P.rooms, P.posA, extra={"confine": inf})
    del P
    torch.cuda.empty_cache()


def run_chain(C: Config, sA: int, m: int, with_control: bool, settings):
    """Two swaps Jina -> Qwen3 -> Nomic: keep-fine (round 5's e, recomputed) and keep-fine-local(m)."""
    R.check_all(TAG); R.heartbeat()
    P = Prep(C.key, C.A, C.B, C.D, sA, "none", settings)
    C.res["per_seed"].setdefault(str(sA), {})["info"] = P.info
    EC = C.D.enc(C.chain)
    XC, QC = EC["ref"], EC["query"]
    gb = float(settings["r7"]["m2"]["gather_bytes"])
    # keep-fine twice (round 5's construction)
    _, m2 = faiss_exact_topk(P.XB, P.Cb, k=1, use_gpu=True)
    memb2 = m2[:, 0].astype(np.int64)
    Cc2, keep2, _ = transfer_centroids(memb2, XC, len(P.Cb))
    W2 = P.Wk[keep2]
    pr2_kf, pq2_kf = r4_l1.place(XC, Cc2, W2), r4_l1.place(QC, Cc2, W2)
    C.record(f"keep-fine-twice@A{sA}", pq2_kf, pr2_kf, P.rooms, P.posA, extra={"membership_changed_share": float((memb2 != P.memb).mean())})

    def twice_local(anchor1, perm=None):
        N1, _ = E.neighbourhoods(P.Wk, m)
        I1, _ = E.top15_local(P.XB, P.Cb, N1, anchor1, gb)
        memb2l = I1[:, 0].astype(np.int64)
        Cl2, keepl2, _ = transfer_centroids(memb2l, XC, len(P.Cb))
        Wl2 = P.Wk[keepl2]
        a2 = np.searchsorted(keepl2, memb2l)
        assert np.array_equal(keepl2[a2], memb2l)
        if perm is not None:
            a2 = a2[perm]
        N2, _ = E.neighbourhoods(Wl2, m)
        I2, _ = E.top15_local(XC, Cl2, N2, a2, gb)
        pos = E.place_I15(I2, XC, Cl2, Wl2)
        Iu2, _ = E.top15_unconfined(XC, Cl2)
        conf = (I2 != Iu2).any(1)
        return pos, r4_l1.place(QC, Cl2, Wl2), conf

    pos, pq, conf = twice_local(P.anchor)
    chk = C.check(pq, pos, pr2_kf, conf, XC)
    chk["note"] = "keep-fine comparator = keep-fine twice; queries of the local chain placed unconfined on the local chain's centroids"
    C.record(f"local-twice-m{m}@A{sA}", pq, pos, P.rooms, P.posA, extra={"confine": {"confined_share": float(conf.mean())}, "confined_check": chk})
    if with_control:
        perm = np.random.default_rng(int(settings["r7"]["shuffle_seed"])).permutation(len(P.anchor))
        pos, pq, _ = twice_local(P.anchor[perm], perm)
        C.record(f"ctrl-local-shuffled-twice-m{m}@A{sA}", pq, pos, P.rooms, P.posA)
    del P
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------------------------
def nat_den(res, settings):
    return {k: max(res["arms"][f"native-s{s}"]["B_truth"][k]["mean"] for s in settings["r7"]["native_seeds"]) for k in ("k15", "k100", "k400")}


def select_m(out, settings) -> dict:
    c = settings["r7"]["m2"]
    res = out["qwen3_onto_jina"]
    nat = nat_den(res, settings)
    tol = float(c["select_tol"])
    curve = {}
    for m in c["m_grid"]:
        per = {}
        for s in settings["r7"]["a_map_seeds"]:
            lo = E.ratio_line(res["arms"][f"local-m{m}@A{s}"], nat, settings)
            kf = E.ratio_line(res["arms"][f"keep-fine@A{s}"], nat, settings)
            d15, d100 = lo["ratio15"] - kf["ratio15"], lo["ratio100"] - kf["ratio100"]
            per[str(s)] = {"local": lo, "keep_fine": kf, "d15": d15, "d100": d100,
                           "abs_ok": bool(abs(d15) <= tol and abs(d100) <= tol), "one_sided_ok": bool(d15 >= -tol and d100 >= -tol)}
        curve[str(m)] = {"per_seed": per, "abs_ok": all(p["abs_ok"] for p in per.values()), "one_sided_ok": all(p["one_sided_ok"] for p in per.values())}
    ok_abs = [m for m in c["m_grid"] if curve[str(m)]["abs_ok"]]
    ok_one = [m for m in c["m_grid"] if curve[str(m)]["one_sided_ok"]]
    chosen = min(ok_abs) if ok_abs else max(c["m_grid"])
    return {"curve": curve, "m_chosen": int(chosen), "criterion_met": bool(ok_abs), "m_abs_reading": min(ok_abs) if ok_abs else None,
            "m_one_sided_reading": min(ok_one) if ok_one else None, "native_denominator": nat}


def rules(out, settings) -> dict:
    c = settings["r7"]["m2"]
    m = c["m_frozen"]
    drop = float(c["rule_max_quality_drop"])
    rr = {}
    for key, res in out.items():
        if key not in ALL or "done" not in res:
            continue
        nat = nat_den(res, settings)
        chain = ALL[key][4] is not None
        lp = "local-twice-m" if chain else "local-m"
        kp = "keep-fine-twice@A" if chain else "keep-fine@A"
        cp = "ctrl-local-shuffled-twice-m" if chain else "ctrl-local-shuffled-m"
        seeds = sorted(int(s) for s in res["per_seed"])
        per, kfl, dd = {}, {}, {}
        for s in seeds:
            per[str(s)] = E.ratio_line(res["arms"][f"{lp}{m}@A{s}"], nat, settings)
            kfl[str(s)] = E.ratio_line(res["arms"][f"{kp}{s}"], nat, settings)
            dd[str(s)] = {"d15": per[str(s)]["ratio15"] - kfl[str(s)]["ratio15"], "d100": per[str(s)]["ratio100"] - kfl[str(s)]["ratio100"]}
        ctrl = E.ratio_line(res["arms"][f"{cp}{m}@A{seeds[0]}"], nat, settings)
        worst = {"ratio15": min(p["ratio15"] for p in per.values()), "ratio100": min(p["ratio100"] for p in per.values()),
                 "ratio400": min(p["ratio400"] for p in per.values()),
                 "room_kept150": min(p["room_kept150"] for p in per.values()), "room_kept2000": min(p["room_kept2000"] for p in per.values()),
                 "move_median": max(p["move_median"] for p in per.values()), "move_p90": max(p["move_p90"] for p in per.values()),
                 "nn5_150": min(p["nn5_150"] for p in per.values()), "nn5_2000": min(p["nn5_2000"] for p in per.values()),
                 "d15": min(v["d15"] for v in dd.values()), "d100": min(v["d100"] for v in dd.values())}
        kf_worst = {"ratio15": min(p["ratio15"] for p in kfl.values()), "ratio100": min(p["ratio100"] for p in kfl.values()),
                    "room_kept150": min(p["room_kept150"] for p in kfl.values()), "move_median": max(p["move_median"] for p in kfl.values()),
                    "move_p90": max(p["move_p90"] for p in kfl.values())}
        cc = [res["arms"][f"{lp}{m}@A{s}"].get("confined_check", {}) for s in seeds]
        rr[key] = {"seeds": seeds, "per_seed": per, "keep_fine": kfl, "worst": worst, "keep_fine_worst": kf_worst,
                   "meets": bool(all(p["meets"] for p in per.values())),
                   "keep_fine_meets": bool(all(p["meets"] for p in kfl.values())),
                   "missed_clauses": sorted({k for p in per.values() for k, ok in p["clauses"].items() if not ok}),
                   "quality_drop_ok": bool(all(v["d15"] >= -drop and v["d100"] >= -drop for v in dd.values())),
                   "control": ctrl, "control_fails_quality": not ctrl["quality"], "control_fails": not ctrl["meets"],
                   "confined_share_max": max(r.get("share_confined", 0.0) for r in cc),
                   "confined_ratio_local_min": {k: min(r["ratio_local"][k] for r in cc if "ratio_local" in r) for k in ("k15", "k100")} if all("ratio_local" in r for r in cc) else None,
                   "confined_ratio_kf_min": {k: min(r["ratio_keep_fine"][k] for r in cc if "ratio_keep_fine" in r) for k in ("k15", "k100")} if all("ratio_keep_fine" in r for r in cc) else None}
    s500 = [k for k in c["rule_500_configs"] if k in rr]
    s120 = [k for k in c["rule_120_pairs"] if k in rr]
    text = [k for k in TEXT if k in rr]
    complete = len(s500) == len(c["rule_500_configs"]) and len(s120) == len(c["rule_120_pairs"]) and len(text) == len(TEXT)
    n120 = sum(rr[k]["meets"] for k in s120)
    drop_ok = all(rr[k]["quality_drop_ok"] for k in text)
    summary = {"m": m, "complete": bool(complete), "all_500_meet": bool(all(rr[k]["meets"] for k in s500)),
               "missed_500": [k for k in s500 if not rr[k]["meets"]], "n120_meet": int(n120), "n120_tested": len(s120),
               "missed_120": [k for k in s120 if not rr[k]["meets"]], "quality_drop_ok_all_text": bool(drop_ok),
               "quality_drop_failed": [k for k in text if not rr[k]["quality_drop_ok"]],
               "controls_fail_quality_all": bool(all(rr[k]["control_fails_quality"] for k in rr)),
               "baseline_keep_fine_120_meet": int(sum(rr[k]["keep_fine_meets"] for k in s120)),
               "baseline_keep_fine_500_all_meet": bool(all(rr[k]["keep_fine_meets"] for k in s500)),
               "met_without_chain": bool(complete and all(rr[k]["meets"] for k in s500 if k != "qwen3_onto_jina_then_nomic")
                                         and n120 >= int(c["rule_120_min_pairs"]) and drop_ok)}
    summary["met"] = bool(complete and summary["all_500_meet"] and n120 >= int(c["rule_120_min_pairs"]) and drop_ok)
    summary["baseline_meets_rule"] = bool(summary["baseline_keep_fine_500_all_meet"] and summary["baseline_keep_fine_120_meet"] >= int(c["rule_120_min_pairs"]))
    return {"per_config": rr, "summary": summary}


# ---------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "freeze-m", "confirm", "rules"])
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r7_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    n_boot = int(settings["stats"]["query_n_boot"])
    OUT.mkdir(parents=True, exist_ok=True)
    sel_p = OUT / "select_results.json"
    if a.mode == "freeze-m":
        sel = json.loads(sel_p.read_text())
        if sel["settings_sha256"] != sha:
            raise R.SettingsMismatchError("select_results.json ran under another freeze")
        if settings["r7"]["m2"]["m_frozen"] is not None:
            raise SystemExit(f"m already frozen: {settings['r7']['m2']['m_frozen']}")
        doc = json.loads(json.dumps(settings))
        doc["r7"]["m2"]["m_frozen"] = int(sel["select"]["m_chosen"])
        doc["r7"]["m2"]["m_select_results_sha256"] = sel["settings_sha256"]
        R.write_r7_settings(doc, reason=f"M2: m frozen at {sel['select']['m_chosen']} by the frozen criterion on qwen3_onto_jina (select_results.json, criterion met {sel['select']['criterion_met']})")
        return 0
    R.check_all(TAG)
    t0 = time.monotonic()
    if a.mode == "select":
        if settings["r7"]["m2"]["m_frozen"] is not None:
            raise SystemExit("m is frozen; selection already done")
        out = json.loads(sel_p.read_text()) if sel_p.exists() else {}
        for kk in ("settings_sha256", "settings_used", "timestamp_utc", "select"):
            out.pop(kk, None)
        with R.gpu_lease("r7-m2-select", "round 7 M2: choose m on qwen3_onto_jina", vram_gb=16):
            D = E.Data("fw1m", settings)
            D.drop(("jina", "qwen3"))
            C = Config("qwen3_onto_jina", D, settings, sha, out, n_boot, sel_p)
            for s in settings["r7"]["a_map_seeds"]:
                run_single(C, int(s), [int(m) for m in settings["r7"]["m2"]["m_grid"]], False, settings)
                R.write_result(sel_p, out, settings, sha)
        out["qwen3_onto_jina"]["done"] = True
        out["select"] = select_m(out, settings)
        R.write_result(sel_p, out, settings, sha)
        R.log(TAG, "select", json.dumps({k: out["select"][k] for k in ("m_chosen", "criterion_met", "m_abs_reading", "m_one_sided_reading")}))
        R.ledger({"step": "m2_select", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
        return 0
    m = settings["r7"]["m2"]["m_frozen"]
    if m is None:
        raise R.SettingsMismatchError("m is not frozen; run select and freeze-m first")
    sel = json.loads(sel_p.read_text())
    if int(sel["select"]["m_chosen"]) != int(m):
        raise R.SettingsMismatchError(f"frozen m {m} != selected m {sel['select']['m_chosen']}")
    p = OUT / "m2_results.json"
    out = json.loads(p.read_text()) if p.exists() else {}
    if out and out.get("settings_sha256") not in (None, sha):
        raise R.SettingsMismatchError(f"existing m2_results.json ran under {out.get('settings_sha256')}, now {sha}")
    for kk in ("settings_sha256", "settings_used", "timestamp_utc", "rules"):
        out.pop(kk, None)
    if a.mode == "confirm":
        order = ["fw1m", "fwall", "fw120", "fw120_1m", "m2"]
        keys = [k for k in ALL if (a.only is None or k in a.only)]
        keys.sort(key=lambda k: order.index(ALL[k][2]))
        data: dict = {}
        with R.gpu_lease("r7-m2-confirm", "round 7 M2: keep-fine-local at the frozen m on every configuration", vram_gb=16):
            for key in keys:
                if key in out and out[key].get("done"):
                    continue
                A, B, kind, src, chain = ALL[key]
                for kd in list(data):
                    if kd != kind:
                        del data[kd]
                D = data.setdefault(kind, E.Data(kind, settings))
                D.drop((A, B) + ((chain,) if chain else ()))
                tk = time.monotonic()
                C = Config(key, D, settings, sha, out, n_boot, p)
                for i, s in enumerate(E.a_seeds(D, A, settings)):
                    if chain:
                        run_chain(C, int(s), int(m), i == 0, settings)
                    else:
                        run_single(C, int(s), [int(m)], i == 0, settings)
                C.res["done"] = True
                C.res["wall_s"] = round(time.monotonic() - tk, 1)
                out[key] = C.res
                R.write_result(p, out, settings, sha)
    out["rules"] = rules(out, settings)
    R.write_result(p, out, settings, sha)
    R.log(TAG, "rule M2", json.dumps(out["rules"]["summary"]))
    R.ledger({"step": f"m2_{a.mode}", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
