"""Plato round 3, V2: how short, and how unlike a caption, can the text be? (measurements; rule V3)

  lengths    held-out captions cut (after the stripped opening) to their first 3, 5, 10, 20 words
             and to their first sentence, embedded with Qwen3 (round 1's document contract,
             checked against the cache), translated with V1's translators, placed on the map
  augmented  the translator retrained with truncation augmentation (each training caption
             replaced with probability 1/2 by one of two precomputed random prefixes of 3 to 20
             words), three seeds, rescored at every length and the full caption
  room names the Haiku names of world-monet-v1-e3dbal's sub-containers as queries; each named room
             is mapped to the map through its member rows
  pairs      refits on 25K/50K/100K/200K pairs with the held-out set fixed at test_idx[:10000]
"""
from __future__ import annotations

import json
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/enjalot/code/latent-basemap")
from experiments.plato_20261126 import r3_common as R  # noqa: E402
from experiments.plato_20261126 import r2_t1_translators as T  # noqa: E402
from experiments.plato_20261126 import r3_trans as RT  # noqa: E402
from experiments.plato_20261126 import p5_pre_linear_ceiling as P5  # noqa: E402
from experiments.plato_20261126.r3_map19 import Map19, summarize  # noqa: E402
from experiments.plato_20261126.r3_v1 import load_pairs  # noqa: E402
from experiments.plato_20261126.plato_metrics import fit_ridge_rescaled, l2_normalize  # noqa: E402

TAG = "r3_v2"
OUT = R.R3_ROOT / "v2"
V1 = R.R3_ROOT / "v1"
EXPECTED = {
    "r3.v2.trunc_words": [3, 5, 10, 20],
    "r3.v2.first_sentence_regex": r"^(.+?[.!?])(\s|$)",
    "r3.v2.aug_prob": 0.5,
    "r3.v2.aug_min_words": 3,
    "r3.v2.aug_max_words": 20,
    "r3.v2.aug_prefixes_per_caption": 2,
    "r3.v2.aug_seed": 31337,
    "r3.v2.qwen3_contract_rows": 128,
    "r3.v2.qwen3_contract_min_cos": 0.995,
    "r3.v2.qwen3_batch": 128,
    "r3.v2.names_shuffle_seed": 4242,
    "r3.v2.pairs_budgets": [25000, 50000, 100000, 200000],
    "r3.v2.pairs_order_seed": 2026112640,
    "r3.v2.rule_v3_five_word_e150_six_min": 0.60,
    "r3.v1.room_levels": {"e150": "labels-emeans150.i32.npy", "l2": "labels-l2.i32.npy"},
    "r3.v1.six_room_n_neighbors": 5,
    "r2.t1.chosen_loss": "cos",
    "r2.t1.seeds": [42, 43, 44],
    "p5_pre.ridge_alphas": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
    "p5_pre.n_boot": 1000,
    "p5_pre.max_queries_per_mod": 10000,
}
QWEN3 = "Qwen/Qwen3-Embedding-0.6B"
WORLD_NAMES = R.WORLD.parent / "proto-aux" / "names" / R.WORLD.name / "sub"
WORLD_L2 = R.WORLD.parent / "work" / "e3w" / "dbal" / "l2.i32.npy"
WORLD_L1 = R.WORLD.parent / "work" / "e3w" / "dbal" / "l1.i32.npy"


def load_stripped_captions() -> list[str]:
    import pyarrow.parquet as pq
    from experiments.plato_20261126.p2_scale_horizon import NEOMME_250K_PARQUET, strip_florence_prefix
    raw = pq.read_table(NEOMME_250K_PARQUET, columns=["caption_florence-2-large"]).column("caption_florence-2-large").to_pylist()
    caps = [strip_florence_prefix(c)[0][:3000] for c in raw]
    assert len(caps) == 250_000
    return caps


def prefix_words(text: str, n: int) -> str:
    w = text.split()
    return " ".join(w[:n]) if w else text


def first_sentence(text: str, rx: re.Pattern) -> str:
    m = rx.match(text.strip())
    return m.group(1) if m else text.strip()


class Qwen3Embedder:
    """Round 1's document contract (P2): SentenceTransformer, bf16, left padding, max_seq_length 512,
    normalize_embeddings=True, no prompt."""

    def __init__(self, batch: int):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(QWEN3, device="cuda", local_files_only=True,
                                         model_kwargs={"torch_dtype": torch.bfloat16}, tokenizer_kwargs={"padding_side": "left"})
        self.model.max_seq_length = 512
        self.batch = batch

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.empty((len(texts), 1024), np.float32)
        t0 = time.monotonic()
        for s in range(0, len(texts), 4096):
            v = self.model.encode(texts[s:s + 4096], batch_size=self.batch, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
            out[s:s + len(v)] = l2_normalize(np.asarray(v, np.float32))
            if (s // 4096) % 20 == 0:
                R.log(TAG, f"  qwen3 {s + len(v):,}/{len(texts):,} ({(s + len(v)) / max(time.monotonic() - t0, 1e-3):.0f}/s)")
        return out


def load_world_names(M_rows_n: int):
    """Global world sub-container id -> (container, local id, name); verified against member counts."""
    l1 = np.load(WORLD_L1); l2 = np.load(WORLD_L2)
    assert l1.shape == (M_rows_n,) and l2.shape == (M_rows_n,)
    k2 = int(l2.max()) + 1
    cnt = np.bincount(l2, minlength=k2)
    # container of each global sub id (unique by construction; asserted)
    cont = np.full(k2, -1, np.int64)
    first = np.unique(l2, return_index=True)[1]
    cont[np.unique(l2)] = l1[first]
    pair = np.unique(np.stack([l2, l1], 1), axis=0)
    assert len(pair) == k2, "a world sub-container spans two containers"
    names, rec = [], []
    for c in range(int(l1.max()) + 1):
        gids = np.sort(np.flatnonzero(cont == c))
        nm = json.loads((WORLD_NAMES / str(c) / "names.json").read_text())["clusters"]
        top = json.loads((R.WORLD / "sub" / str(c) / "top.json").read_text())["clusters"]
        assert len(nm) == len(gids) == len(top), f"container {c}: names {len(nm)} ids {len(gids)} top {len(top)}"
        for j, g in enumerate(gids):
            assert int(top[j]["count"]) == int(cnt[g]), f"container {c} sub {j}: count {top[j]['count']} != rows {cnt[g]}"
            rec.append((int(g), c, j)); names.append(nm[j]["name"])
    order = np.argsort([r[0] for r in rec])
    names = [names[i] for i in order]; rec = [rec[i] for i in order]
    assert [r[0] for r in rec] == list(range(k2))
    return names, l2, cnt


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    settings, sha = R.load_r3_settings()
    R.assert_constants(settings, EXPECTED, TAG)
    cfg = settings["r3"]["v2"]; cfg1 = settings["r2"]["t1"]
    n_boot = int(settings["p5_pre"]["n_boot"]); mq = int(settings["p5_pre"]["max_queries_per_mod"])
    seeds = [int(s) for s in cfg1["seeds"]]
    R.check_all(TAG)
    v1 = json.loads((V1 / "v1_results.json").read_text())
    assert v1.get("complete") and v1["settings_sha256"] == sha, "V1 must be complete under the same freeze"
    dino, cap, pool_rows, tr, va, te = load_pairs(settings)
    caps = load_stripped_captions()
    M = Map19(settings["r3"]["v1"]["room_levels"], n_six=int(settings["r3"]["v1"]["six_room_n_neighbors"]))
    true_rows = M.map_positions(pool_rows[te])
    rx = re.compile(cfg["first_sentence_regex"], flags=re.S)
    lengths = {f"w{n}": [prefix_words(caps[i], n) for i in te] for n in cfg["trunc_words"]}
    lengths["sent1"] = [first_sentence(caps[i], rx) for i in te]
    out = {"lengths": {}, "aug": {}, "names": {}, "pairs": {}, "checks": {}}
    for k, L in lengths.items():
        full = [caps[i] for i in te]
        out["lengths"][k] = {"share_whole_caption": float(np.mean([a == b for a, b in zip(L, full)])),
                             "median_words": float(np.median([len(x.split()) for x in L]))}
    out["lengths"]["full"] = {"share_whole_caption": 1.0, "median_words": float(np.median([len(caps[i].split()) for i in te]))}
    rng = np.random.default_rng(int(cfg["aug_seed"]))
    P = int(cfg["aug_prefixes_per_caption"])
    aug_len = rng.integers(int(cfg["aug_min_words"]), int(cfg["aug_max_words"]) + 1, size=(len(tr), P))
    aug_texts = [prefix_words(caps[i], int(aug_len[a, p])) for a, i in enumerate(tr) for p in range(P)]
    names, wl2, wcnt = load_world_names(M.n)
    out["names"]["n_names"] = len(names)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with R.gpu_lease("r3-v2", "round 3 V2: Qwen3 truncation embeds, augmented translators, placement", vram_gb=20):
        emb = Qwen3Embedder(int(cfg["qwen3_batch"]))
        # contract check against round 1's cache on held-out rows
        nchk = int(cfg["qwen3_contract_rows"])
        e_chk = emb([caps[i] for i in te[:nchk]])
        cs = (e_chk * cap[te[:nchk]]).sum(1)
        out["checks"]["qwen3_contract"] = {"rows": nchk, "min_cos": float(cs.min()), "mean_cos": float(cs.mean())}
        R.log(TAG, f"qwen3 contract: {out['checks']['qwen3_contract']}")
        if float(cs.min()) < float(cfg["qwen3_contract_min_cos"]):
            raise RuntimeError(f"HARD STOP: Qwen3 re-embedding does not reproduce round 1's cache (min cos {cs.min():.4f})")
        E = {k: emb(L) for k, L in lengths.items()}
        E["full"] = cap[te]
        A = emb(aug_texts).reshape(len(tr), P, 1024)
        En = emb(names)
        del emb
        torch.cuda.empty_cache()
        R.save_npz(OUT / "qwen3_trunc_test.npz", **{k: v.astype(np.float16) for k, v in E.items() if k != "full"},
                   names=En.astype(np.float16), aug=A.astype(np.float16), aug_len=aug_len)
        # translators: V1's (base) + augmented (trained here) + V1's shuffled control
        base = {s: RT.load_translator(V1 / "ckpt" / f"cap2dino_cos_s{s}.pt", cfg1, 1024, 768)[0] for s in seeds}
        ctrl = RT.load_translator(V1 / "ckpt" / "cap2dino_cos_shuffled_s42.pt", cfg1, 1024, 768)[0]
        Xtr, Ytr, Xva, Yva = cap[tr], dino[tr], cap[va], dino[va]
        probe = T.ValProbe(Yva, int(cfg1["val_k"]))
        ridge = fit_ridge_rescaled(Xtr, Ytr, Xva, Yva, alphas=tuple(settings["p5_pre"]["ridge_alphas"]))
        aug, stalls = {}, []
        for s in seeds:
            m, meta, st = RT.train_with_stall_rule(
                lambda ss: RT.train_translator_r3(Xtr, Ytr, Xva, probe, ridge, "cos", ss, cfg1, "100000", x_aug=A, aug_prob=float(cfg["aug_prob"])), s)
            aug[s] = m; stalls += st
            out["aug"][str(s)] = {k: v for k, v in meta.items() if k != "history"}
            RT.save_translator(OUT / "ckpt" / f"cap2dino_cos_aug_s{s}.pt", m, ridge, meta)
        out["aug_stalls"] = stalls
        # dock and place every (translator, length)
        perq = {}
        R.check_all(TAG)
        for tname, models in (("base", base), ("aug", aug)):
            for s, m in models.items():
                for k, X in E.items():
                    D = T.dock_np(m, X)
                    pos, _, s15 = M.place(D)
                    nr = M.nearest_rows(pos, 1)
                    perq[f"{tname}-s{s}-{k}"] = M.score(nr, pos, true_rows)
                R.log(TAG, f"placed {tname} s{s} at all lengths")
        for k in ("w5", "full"):
            D = T.dock_np(ctrl, E[k]); pos, _, _ = M.place(D)
            perq[f"ctrl-shuffled-{k}"] = M.score(M.nearest_rows(pos, 1), pos, true_rows)
        for name, pq in perq.items():
            out["lengths_scores"] = out.get("lengths_scores", {})
            out["lengths_scores"][name] = summarize(pq, n_boot)
        R.save_npz(OUT / "v2_lengths_perq.npz", **{f"{a}__{k}": v for a, d in perq.items() for k, v in d.items()})
        R.write_result(OUT / "v2_results.json", out, settings, sha)

        # ---- room names
        k2 = len(names)
        mem_center = np.zeros((k2, 3))
        for d in range(3):
            mem_center[:, d] = np.bincount(wl2, weights=M.raw[:, d].astype(np.float64), minlength=k2) / wcnt
        cd = np.linalg.norm(mem_center[:, None] - mem_center[None], axis=2); np.fill_diagonal(cd, np.inf)
        wsix = np.concatenate([np.arange(k2)[:, None], np.argsort(cd, 1)[:, :5]], 1)
        plural = {}
        for lv in M.labels:
            kk = M.rooms[lv]["k"]
            ct = np.zeros((k2, kk), np.int64)
            np.add.at(ct, (wl2, M.labels[lv]), 1)
            plural[lv] = ct.argmax(1)
            out["names"][f"{lv}_plurality_share_median"] = float(np.median(ct.max(1) / wcnt))
        perm = np.random.default_rng(int(cfg["names_shuffle_seed"])).permutation(k2)
        nscore = {}

        def score_names(pos, tag):
            nr = M.nearest_rows(pos, 1)[:, 0]
            landed_w = wl2[nr]
            d = {"world_room": (landed_w == np.arange(k2)).astype(np.float32),
                 "world_six": (wsix == landed_w[:, None]).any(1).astype(np.float32)}
            for lv in M.labels:
                lr = M.labels[lv][nr]
                d[f"{lv}_room"] = (lr == plural[lv]).astype(np.float32)
                d[f"{lv}_six"] = (M.rooms[lv]["six"][plural[lv]] == lr[:, None]).any(1).astype(np.float32)
            nscore[tag] = d

        for tname, models in (("base", base), ("aug", aug)):
            for s, m in models.items():
                pos, _, _ = M.place(T.dock_np(m, En))
                score_names(pos, f"{tname}-s{s}")
                if s == seeds[0]:
                    score_names(pos[perm], f"ctrl-shuffled-names-{tname}-s{s}")
        mass = {"world_room": wcnt / M.n, "world_six": wcnt[wsix].sum(1) / M.n}
        for lv in M.labels:
            mass[f"{lv}_room"] = M.rooms[lv]["mass"][plural[lv]]; mass[f"{lv}_six"] = M.rooms[lv]["six_mass"][plural[lv]]
        out["names"]["mass"] = {k: float(v.mean() * 100) for k, v in mass.items()}
        out["names"]["scores"] = {t: summarize(d, n_boot) for t, d in nscore.items()}
        R.save_npz(OUT / "v2_names_perq.npz", **{f"{a}__{k}": v for a, d in nscore.items() for k, v in d.items()})
        R.write_result(OUT / "v2_results.json", out, settings, sha)

        # ---- more pairs
        R.check_all(TAG)
        held = te[:10000]
        assert np.array_equal(held, np.load(R.R1_ROOT / "p5_pre" / "monet250k_split.npz")["test_10k_idx"])
        pool = np.setdiff1d(np.arange(250_000), np.concatenate([held, va]))
        order = np.random.default_rng(int(cfg["pairs_order_seed"])).permutation(pool)
        hrows = true_rows[:10000]
        for B in cfg["pairs_budgets"]:
            idx = order[:int(B)]
            assert len(np.intersect1d(idx, held)) == 0 and len(np.intersect1d(idx, va)) == 0, "training pairs touch held-out/val"
            assert len(np.intersect1d(pool_rows[idx], pool_rows[held])) == 0, "a training image is a held-out image"
            Xb, Yb = cap[idx], dino[idx]
            rb = fit_ridge_rescaled(Xb, Yb, Xva, Yva, alphas=tuple(settings["p5_pre"]["ridge_alphas"]))
            rec = {"n_pairs": int(B), "ridge_alpha": rb["best_alpha"], "seeds": {}}
            for s in seeds:
                m, meta, st = RT.train_with_stall_rule(
                    lambda ss: RT.train_translator_r3(Xb, Yb, Xva, probe, rb, "cos", ss, cfg1, "100000"), s)
                D = T.dock_np(m, cap[held])
                pos, _, _ = M.place(D)
                sc = M.score(M.nearest_rows(pos, 1), pos, hrows)
                amb = P5.evaluate_ambient_space(dino[held], D, max_queries_per_mod=mq, n_boot=n_boot, use_gpu=True, seed=42, compute_mknn=False)
                rec["seeds"][str(s)] = {"meta": {k: v for k, v in meta.items() if k != "history"}, "stalls": st,
                                        "scores": summarize(sc, n_boot), "opp15_n10k": amb["opp_mod_share_k15"]["overall"]["mean"],
                                        "opp15_img_q": amb["opp_mod_share_k15"]["image_queries"]["mean"],
                                        "opp15_cap_q": amb["opp_mod_share_k15"]["text_queries"]["mean"]}
                RT.save_translator(OUT / "ckpt" / f"pairs_{B}_s{s}.pt", m, rb, meta)
                R.log(TAG, f"pairs {B} s{s}: l2_six {sc['l2_six'].mean():.4f} e150_six {sc['e150_six'].mean():.4f} opp15 {rec['seeds'][str(s)]['opp15_n10k']:.4f}")
                del m
            out["pairs"][str(B)] = rec
            R.write_result(OUT / "v2_results.json", out, settings, sha)
    # ---- rule V3
    thr = 100 * float(cfg["rule_v3_five_word_e150_six_min"])
    ls = out["lengths_scores"]
    per = {str(s): ls[f"aug-s{s}-w5"]["e150_six"]["mean"] for s in seeds}
    out["rule_v3"] = {"line_pts": thr, "per_seed_aug_w5_e150_six": per, "met": bool(all(v >= thr for v in per.values())),
                      "baseline_base_translator_meets": bool(all(ls[f"base-s{s}-w5"]["e150_six"]["mean"] >= thr for s in seeds)),
                      "control_shuffled_meets": bool(ls["ctrl-shuffled-w5"]["e150_six"]["mean"] >= thr),
                      "reading": "augmented translator, 5-word prefixes, six-room share at the 150-room level, every seed"}
    out["complete"] = True
    R.write_result(OUT / "v2_results.json", out, settings, sha)
    R.ledger({"step": "v2_process", "accounting": "step", "wall_h": round((time.monotonic() - t0) / 3600, 4)})
    R.log(TAG, f"rule V3: {out['rule_v3']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
