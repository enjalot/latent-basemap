"""Embedding Push: data access (row sets, thumbnails, texts) and encoders. Read-only on every input."""
from __future__ import annotations

import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from experiments.embedding_push_20261126 import ep_common as C
from experiments.plato_20261126.plato_metrics import l2_normalize


def settings_r1() -> dict[str, Any]:
    from experiments.plato_20261126 import plato_settings as ps
    doc, _ = ps.load_frozen_settings(Path("/data2/latent-basemap-research/plato-20261126/frozen-settings.json"))
    return doc


# ---------------------------------------------------------------------------------------------
# MONET random-2m and its thumbnails
# ---------------------------------------------------------------------------------------------
def random2m_shards(S) -> list[dict]:
    s = json.loads(Path(S["assets"]["random2m_manifest"]).read_text())["shards"]
    s.sort(key=lambda x: x["idx"])
    return s


def random2m_shard_local(S) -> tuple[np.ndarray, np.ndarray]:
    """(thumb shard index, local row) of every random-2m row, in substrate order."""
    sh, lo = [], []
    for s in random2m_shards(S):
        sh.append(np.full(int(s["rows"]), int(s["idx"]), np.int64)); lo.append(np.arange(int(s["rows"]), dtype=np.int64))
    return np.concatenate(sh), np.concatenate(lo)


def pool_rows_of_random2m(S) -> np.ndarray:
    """Pool-20m row of every random-2m row via (prov_shard_idx, prov_local_row); -1 if absent."""
    ps_ = np.load("/data2/monet/pool-20m/prov_shard_idx.npy").astype(np.int64)
    pl = np.load("/data2/monet/pool-20m/prov_local_row.npy").astype(np.int64)
    key_pool = ps_ * 100000 + pl
    sh, lo = random2m_shard_local(S)
    key = sh * 100000 + lo
    order = np.argsort(key_pool)
    pos = np.searchsorted(key_pool[order], key)
    pos = np.minimum(pos, len(order) - 1)
    hit = key_pool[order[pos]] == key
    out = np.where(hit, order[pos], -1).astype(np.int64)
    return out


class Thumbs:
    """256px WebP thumbnails: row (shard i, local k) -> shards/{i:04d}.offsets.u64[k:k+2] -> blob slice."""

    def __init__(self, S):
        self.dir = Path(S["assets"]["thumbs_dir"])
        self._off: dict[int, np.ndarray] = {}

    def offsets(self, i: int) -> np.ndarray:
        if i not in self._off:
            self._off[i] = np.fromfile(self.dir / f"{i:04d}.offsets.u64", dtype=np.uint64)
        return self._off[i]

    def span(self, i: int, k: int) -> tuple[int, int]:
        off = self.offsets(i)
        return int(off[k]), int(off[k + 1])

    def read(self, i: int, k: int) -> bytes:
        a, b = self.span(i, k)
        if b <= a:
            return b""
        with open(self.dir / f"{i:04d}.blob", "rb") as f:
            f.seek(a)
            return f.read(b - a)

    def read_many(self, sh: np.ndarray, lo: np.ndarray) -> list[bytes]:
        out = [b""] * len(sh)
        order = np.lexsort((lo, sh))
        cur, fh = None, None
        for j in order:
            i, k = int(sh[j]), int(lo[j])
            if i != cur:
                if fh:
                    fh.close()
                fh = open(self.dir / f"{i:04d}.blob", "rb"); cur = i
            a, b = self.span(i, k)
            if b > a:
                fh.seek(a); out[j] = fh.read(b - a)
        if fh:
            fh.close()
        return out


def decode(wb: bytes):
    from PIL import Image
    if not wb:
        raise ValueError("empty thumbnail span (failed decode at build time)")
    return Image.open(io.BytesIO(wb)).convert("RGB")


# ---------------------------------------------------------------------------------------------
# FineWeb row sets
# ---------------------------------------------------------------------------------------------
def fw_shards(S, kind: str, n_rows: int) -> list[dict]:
    """Shards (in file order) covering the first n_rows rows; counts from the chunk parquet metadata,
    asserted equal to the saved embedding rows."""
    import pyarrow.parquet as pq
    a = S["assets"]
    cdir = Path(a["fw500_chunks"] if kind == "fw500" else a["fw120_chunks"])
    edir = Path(a["fw500_jina"] if kind == "fw500" else a["fw120_minilm"])
    out, off, i = [], 0, 0
    while off < n_rows:
        cp = cdir / f"data-{i:05d}-of-00099.parquet"
        ep = edir / f"data-{i:05d}-of-00099.npy"
        nt = pq.ParquetFile(cp).metadata.num_rows
        if kind == "fw500":
            ne = int(np.load(ep, mmap_mode="r").shape[0])
        else:
            nb = os.path.getsize(ep)
            if nb % 1536:
                raise RuntimeError(f"saved MiniLM shard {i} is not whole 384-d float32 rows")
            ne = nb // 1536
        if ne != nt:
            raise RuntimeError(f"HARD STOP: {kind} shard {i}: saved rows {ne} != chunk rows {nt}")
        out.append({"i": i, "parquet": str(cp), "emb": str(ep), "rows": int(nt), "start": off, "end": off + nt})
        off += nt; i += 1
    return out


def saved_vectors(shards: list[dict], kind: str, idx: np.ndarray) -> np.ndarray:
    idx = np.asarray(idx, np.int64)
    dim = 768 if kind == "fw500" else 384
    out = np.empty((len(idx), dim), np.float32)
    for sh in shards:
        m = np.flatnonzero((idx >= sh["start"]) & (idx < sh["end"]))
        if not len(m):
            continue
        if kind == "fw500":
            arr = np.load(sh["emb"], mmap_mode="r")
        else:
            arr = np.memmap(sh["emb"], dtype=np.float32, mode="r", shape=(sh["rows"], 384))
        loc = idx[m] - sh["start"]
        o = np.argsort(loc)
        tmp = np.empty((len(m), dim), np.float32)
        for a in range(0, len(m), 1 << 20):
            sel = o[a:a + (1 << 20)]
            tmp[sel] = np.asarray(arr[loc[sel]], np.float32)
        out[m] = tmp
    return l2_normalize(out)


_COL_CACHE: dict = {}


def _column(path: str, col: str):
    import pyarrow.parquet as pq
    key = (path, col)
    if key not in _COL_CACHE:
        _COL_CACHE.clear()  # keep one shard's column in memory
        _COL_CACHE[key] = pq.read_table(path, columns=[col])[col]
    return _COL_CACHE[key]


def texts(shards: list[dict], idx: np.ndarray, col: str = "chunk_text") -> list[str]:
    idx = np.asarray(idx, np.int64)
    out: list[str | None] = [None] * len(idx)
    for sh in shards:
        m = np.flatnonzero((idx >= sh["start"]) & (idx < sh["end"]))
        if not len(m):
            continue
        c = _column(sh["parquet"], col)
        for o, r in zip(m.tolist(), (idx[m] - sh["start"]).tolist()):
            t = c[r].as_py()
            out[o] = t if (t and t.strip()) else " "
    assert all(t is not None for t in out)
    return out  # type: ignore[return-value]


# ---------------------------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------------------------
def load_jina():
    from experiments.plato_20261126.p0_audit import load_jina_pinned
    return load_jina_pinned("cuda")  # fp32, max_seq 512, rotary inv_freq pinned to rope_theta 250,000


def load_minilm():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda", local_files_only=True)
    m.max_seq_length = 256
    return m


def load_nomic(cfg: dict):
    import torch
    try:
        import einops  # noqa: F401
    except ImportError:
        for cand in ("/data/venvs/latent-scope/lib/python3.12/site-packages", "/data/venvs/latent-data-modal/lib/python3.12/site-packages"):
            if os.path.isdir(os.path.join(cand, "einops")) and cand not in sys.path:
                sys.path.append(cand)
                break
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(cfg["model"], device="cuda", trust_remote_code=True,
                            model_kwargs={"torch_dtype": torch.bfloat16}, local_files_only=True)
    m.max_seq_length = int(cfg["max_seq_length"])
    return m


def st_encode(m, txts: list[str], bs: int, prefix: str = "") -> np.ndarray:
    v = m.encode([prefix + t for t in txts], batch_size=bs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    return l2_normalize(np.asarray(v, np.float32))


class SigLIP:
    MID = "google/siglip2-so400m-patch16-256"
    MAXLEN = 64

    def __init__(self, dtype: str = "float16"):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(self.MID, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.MID, local_files_only=True, dtype=getattr(torch, dtype)).cuda().eval()

    def images(self, pils) -> np.ndarray:
        import torch
        from experiments.plato_20261126.p5_pre_linear_ceiling import _extract_feature_tensor
        inp = self.proc(images=pils, return_tensors="pt")
        inp = {k: v.cuda() for k, v in inp.items() if hasattr(v, "cuda")}
        with torch.no_grad():
            f = torch.nn.functional.normalize(_extract_feature_tensor(self.model.get_image_features(**inp)).float(), dim=1)
        return f.cpu().numpy()

    def text(self, txts: list[str], batch: int = 256) -> np.ndarray:
        """Round 6's SigLIP 2 text contract: lower-cased, padded to 64 tokens, truncated."""
        import torch
        from experiments.plato_20261126.p5_pre_linear_ceiling import _extract_feature_tensor
        out = np.empty((len(txts), 1152), np.float32)
        with torch.no_grad():
            for a in range(0, len(txts), batch):
                t = [x.lower() for x in txts[a:a + batch]]
                inp = self.proc(text=t, padding="max_length", truncation=True, max_length=self.MAXLEN, return_tensors="pt")
                inp = {k: v.cuda() for k, v in inp.items() if hasattr(v, "cuda")}
                if inp["input_ids"].shape[1] != self.MAXLEN:
                    raise RuntimeError("SigLIP tokenizer did not pad to 64")
                f = torch.nn.functional.normalize(_extract_feature_tensor(self.model.get_text_features(**inp)).float(), dim=1)
                out[a:a + len(t)] = f.cpu().numpy()
        return out


class CLIPImg:
    def __init__(self, mid: str, dtype: str = "float32", local: bool = True):
        import torch
        from transformers import CLIPImageProcessor, CLIPModel
        self.proc = CLIPImageProcessor.from_pretrained(mid, local_files_only=local)
        self.model = CLIPModel.from_pretrained(mid, local_files_only=local, dtype=getattr(torch, dtype)).cuda().eval()
        self.dtype = getattr(torch, dtype)

    def pixel(self, pils):
        return self.proc(images=pils, return_tensors="pt")["pixel_values"]

    def embed_pixels(self, px) -> np.ndarray:
        import torch
        from experiments.plato_20261126.p5_pre_linear_ceiling import _extract_feature_tensor
        with torch.no_grad():
            f = _extract_feature_tensor(self.model.get_image_features(pixel_values=px.cuda().to(self.dtype))).float()
            f = torch.nn.functional.normalize(f, dim=1)
        return f.cpu().numpy()

    def images(self, pils) -> np.ndarray:
        return self.embed_pixels(self.pixel(pils))


class DINO:
    """DINOv2 CLS (L2) with local-surgery s0_embed's preprocessing (short edge 256 bicubic, center
    crop 224, ImageNet mean/std) — the recipe that matched MONET's stored dino1536."""

    def __init__(self, path_or_id: str, dtype: str = "bfloat16", local: bool = True):
        import torch
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(path_or_id, dtype=getattr(torch, dtype), local_files_only=local).cuda().eval()
        self.dtype = getattr(torch, dtype)
        self.path = path_or_id

    @staticmethod
    def pre(im) -> np.ndarray:
        from experiments.local_surgery_20261123.s0_embed import preprocess_pil
        return preprocess_pil(im)

    def embed_arrays(self, arr: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            x = torch.from_numpy(arr).to("cuda", dtype=self.dtype)
            out = self.model(pixel_values=x).last_hidden_state[:, 0].float()
            out = torch.nn.functional.normalize(out, dim=1)
        return out.cpu().numpy()

    def images(self, pils) -> np.ndarray:
        return self.embed_arrays(np.stack([self.pre(p) for p in pils]))

    def hf_reference(self, pils) -> np.ndarray:
        """The Hugging Face image processor shipped with the model (implementation check)."""
        import torch
        from transformers import BitImageProcessorPil  # torchvision is not installed; the PIL backend of the same processor
        proc = BitImageProcessorPil.from_pretrained(self.path, local_files_only=True)
        px = proc(images=pils, return_tensors="pt")["pixel_values"]
        with torch.no_grad():
            out = self.model(pixel_values=px.cuda().to(self.dtype)).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(out, dim=1).cpu().numpy()


def decode_parallel(blobs: list[bytes], workers: int = 8):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(decode, blobs))
