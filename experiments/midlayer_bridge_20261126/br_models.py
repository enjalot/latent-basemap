"""Model loading and pooled hidden-state extraction (text LLMs, ViTs, the VLM).

Text: left padding, truncation at 512, tokenizer default special tokens. For each requested layer l
(hidden_states[l]; [0] = embeddings, [L] = after the final norm):
  last  = state at the last NON-special token (entity prompts: the title's final token)
  mean  = mean over non-special, attended tokens
  embed = state at the last attended position (Qwen3-Embedding's own contract) -- layer L only
Every pooled batch is asserted finite. Outputs are written into fp16 memmaps in input order.
"""
from __future__ import annotations

import io
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from experiments.midlayer_bridge_20261126 import br_common as C


def layer_index(f: float, L: int) -> int:
    return int(math.floor(f * L + 0.5))


def text_layers(settings: dict, L: int) -> dict[str, list[int]]:
    b1 = settings["b1"]
    depth = [layer_index(f, L) for f in b1["depth_fracs"]]
    prev = [layer_index(f, L) - 1 for f in b1["doshi_fracs"]]
    return {"depth": depth, "doshi_prev": prev, "all": sorted(set(depth) | set(prev))}


def snapshot(repo: str, rev: str) -> str:
    p = Path("/data/hf/hub") / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    if not p.exists():
        raise RuntimeError(f"HARD STOP: pinned snapshot missing for {repo}@{rev}")
    return str(p)


def load_causal(spec: dict) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoTokenizer
    path = snapshot(spec["repo"], spec["revision"])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    cfg = model.config
    if int(cfg.num_hidden_layers) != int(spec["n_layers"]) or int(cfg.hidden_size) != int(spec["hidden"]):
        raise RuntimeError(f"HARD STOP: {spec['repo']} has {cfg.num_hidden_layers} layers / {cfg.hidden_size} hidden, "
                           f"frozen {spec['n_layers']} / {spec['hidden']}")
    return tok, model


@torch.no_grad()
def extract_text(tok, model, texts: Sequence[str], layers: Sequence[int], poolings: Sequence[str], out: dict[tuple[str, int], np.ndarray],
                 L: int, tag: str, max_len: int = 512, batch_tokens: int = 32768, embed_out: np.ndarray | None = None,
                 progress_every_s: float = 60.0) -> dict[str, Any]:
    """Fill out[(pooling, layer)] (memmaps, shape (n, d)) for every text."""
    enc = tok(list(texts), truncation=True, max_length=max_len, add_special_tokens=True, return_special_tokens_mask=True)
    ids, sm = enc["input_ids"], enc["special_tokens_mask"]
    lens = np.array([len(x) for x in ids])
    n_content = np.array([len(x) - int(sum(m)) for x, m in zip(ids, sm)])
    if (n_content < 1).any():
        raise RuntimeError(f"{tag}: {int((n_content < 1).sum())} texts have no content token")
    order = np.argsort(-lens, kind="stable")
    t0 = time.monotonic()
    last_log = t0
    done = 0
    i = 0
    n = len(texts)
    trunc = int((lens >= max_len).sum())
    pad_id = tok.pad_token_id
    while i < n:
        T = int(lens[order[i]])
        bs = max(1, batch_tokens // max(T, 1))
        idx = order[i:i + bs]
        B = len(idx)
        inp = torch.full((B, T), pad_id, dtype=torch.long)
        att = torch.zeros((B, T), dtype=torch.long)
        content = torch.zeros((B, T), dtype=torch.bool)
        for j, r in enumerate(idx.tolist()):
            x = ids[r]
            inp[j, T - len(x):] = torch.tensor(x)
            att[j, T - len(x):] = 1
            content[j, T - len(x):] = torch.tensor([m == 0 for m in sm[r]])
        inp, att, content = inp.cuda(), att.cuda(), content.cuda()
        o = model(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
        hs = o.hidden_states
        if len(hs) != L + 1:
            raise RuntimeError(f"HARD STOP: {tag}: {len(hs)} hidden states, expected L+1 = {L + 1}")
        pos = torch.arange(T, device=inp.device)[None, :].expand(B, T)
        last_c = torch.where(content, pos, torch.full_like(pos, -1)).max(1).values
        w = content.float()
        w = w / w.sum(1, keepdim=True)
        rows = torch.arange(B, device=inp.device)
        for l in layers:
            h = hs[l].float()
            for p in poolings:
                if p == "last":
                    v = h[rows, last_c]
                elif p == "mean":
                    v = (h * w[:, :, None]).sum(1)
                else:
                    raise ValueError(p)
                if not torch.isfinite(v).all():
                    raise RuntimeError(f"HARD STOP: {tag}: non-finite pooled state at layer {l} ({p})")
                vv = v.cpu().numpy()
                if not np.isfinite(vv.astype(np.float16)).all():
                    raise RuntimeError(f"HARD STOP: {tag}: fp16 overflow at layer {l} ({p}); max |v| {float(np.abs(vv).max()):.1f}")
                out[(p, l)][idx] = vv.astype(np.float16)
        if embed_out is not None:
            v = hs[L][:, -1].float()  # left padding: last attended position
            embed_out[idx] = torch.nn.functional.normalize(v, dim=1).cpu().numpy().astype(np.float32)
        done += B
        i += B
        if time.monotonic() - last_log > progress_every_s:
            C.log(tag, f"{done:,}/{n:,} texts, {done / (time.monotonic() - t0):.0f}/s")
            last_log = time.monotonic()
        del o, hs
    return {"n": n, "seconds": round(time.monotonic() - t0, 1), "tokens_total": int(lens.sum()), "max_len": int(lens.max()),
            "median_len": float(np.median(lens)), "truncated_at_max": trunc,
            "bos_added": bool(ids[0][0] == tok.bos_token_id) if tok.bos_token_id is not None else False,
            "special_per_text_median": float(np.median(lens - n_content))}


def open_out(path: Path, n: int, d: int, dtype=np.float16) -> np.ndarray:
    C.assert_writable(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path.with_name(path.name + ".partial.npy"), mode="w+", dtype=dtype, shape=(n, d))


def close_out(arr: np.ndarray, path: Path) -> None:
    arr.flush()
    tmp = path.with_name(path.name + ".partial.npy")
    del arr
    import os
    os.replace(tmp, path)


def decode_thumbs(rows: np.ndarray) -> Callable[[Sequence[int]], list]:
    import pyarrow.parquet as pq
    from PIL import Image
    th = pq.read_table("/data2/monet/neomme-pairs-250k/pairs.parquet", columns=["thumbnail"])["thumbnail"]

    def get(pool_positions: Sequence[int]) -> list:
        return [Image.open(io.BytesIO(th[int(rows[i])].as_py())).convert("RGB") for i in pool_positions]
    return get
