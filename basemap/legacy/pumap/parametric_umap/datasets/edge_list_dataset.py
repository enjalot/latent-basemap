"""
Edge-list training path for ParametricUMAP.

Consumes the ``.npz`` edge lists originally produced by
``archive/early-prototypes/build_150m_index_modal.py`` and related builders
(int32 ``sources`` / ``targets``, float32 ``weights``,
scalars ``n_nodes`` / ``k``) and streams balanced positive/negative batches with
on-the-fly negative sampling — the scale path that unblocks training above
~300k rows and the 150M asset.

Design notes
------------
* Positive edges are read directly from the (optionally memmapped) int arrays;
  they are never converted into Python objects en masse. Only the per-batch
  ``(src, dst)`` tuples are materialised, matching the existing
  ``OnTheFlyBalancedIterator`` contract expected by ``DataPrefetcher``.
* Negatives are sampled per batch with ``rng.randint`` over the training node
  range. Self-pairs are always rejected. Rejecting actual graph neighbours
  (positive edges) is supported via an optional ``edge_set`` but is off by
  default because the rejection set costs memory at 150M scale.
* ``X`` may be a lazy ``np.memmap`` / ``MemmapArrayConcatenator``; the loader
  only ever indexes it per batch, so nothing >=2 GB is materialised.
"""

import logging
import numpy as np
import torch


def load_edge_arrays(path, load_weights=True):
    """Load the ``.npz`` edge list, or the 100M rung's streamed ``.npy`` members.

    Returns ``(sources, targets, weights_or_None, n_nodes)``. The arrays are
    read from the ``NpzFile`` lazily (per-array); ``savez_compressed`` output
    cannot be true-memmapped, so each accessed array is decompressed into RAM
    once (~8.8 GB per 2.2B-edge int32 array — within the 123 GB budget). When
    ``load_weights`` is False (binary-target mode) the weights array is skipped
    entirely to save memory.

    **R0259 branch (incompatibility I5).** R0243 ships the 100M graph as three
    streamed ``.npy`` members plus a scalar header, deliberately — an ``.npz``
    "yields an archive no 100M trainer can memmap" (``round0243_nodes.py:960``).
    This function indexed ``npz["sources"]`` and therefore could not open it at
    all: ``KeyError`` on the header, ``IndexError`` on a member, and
    ``IsADirectoryError`` on the artifact directory (review-0258-01 §H.1).
    ``streamed_member_layout`` discriminates on **content** — a directory holding
    the four member files, or an ``.npz`` whose member set is exactly the scalar
    header keys and which therefore holds no edge array. A bulk ``.npz`` with a
    ``sources`` member is never claimed, so every rung at or below 50M takes the
    identical path it always has; ``round0259_hundred_m.bulk_npz_is_not_claimed``
    is the positive control for that.
    """
    from basemap.round0259_hundred_m import (
        load_streamed_edge_members,
        streamed_member_layout,
    )

    if streamed_member_layout(path) is not None:
        return load_streamed_edge_members(path, load_weights=load_weights)

    npz = np.load(path, mmap_mode="r")
    sources = npz["sources"]
    targets = npz["targets"]
    weights = npz["weights"] if load_weights and "weights" in npz.files else None
    if "n_nodes" in npz.files:
        n_nodes = int(np.asarray(npz["n_nodes"]))
    else:
        n_nodes = int(max(int(sources.max()), int(targets.max())) + 1)
    return sources, targets, weights, n_nodes


def build_edge_key_set(sources, targets, n_nodes):
    """Build a Python ``set`` of encoded positive-edge keys for neighbour
    rejection. Costs ~1 entry per directed edge — only feasible at small/medium
    scale, hence gated behind an explicit flag by the caller.
    """
    keys = sources.astype(np.int64) * np.int64(n_nodes) + targets.astype(np.int64)
    return set(keys.tolist())


class LazyArrayDataset:
    """Minimal dataset wrapper that indexes ``X`` lazily and returns CPU torch
    tensors. Keeps memmap-backed inputs off the device until ``DataPrefetcher``
    moves each batch, so nothing large is ever materialised.
    """

    def __init__(self, X):
        self.X = X
        self._n = int(len(X))

    def __len__(self):
        return self._n

    def to(self, device):  # no-op: data stays lazy on CPU
        return self

    def __getitem__(self, idx):
        arr = np.asarray(self.X[idx], dtype=np.float32)
        return torch.from_numpy(arr)


class DeviceArrayDataset:
    """Feature matrix held resident on the training device as a single tensor.

    Used by the GPU-resident fast path: ``X`` is uploaded **once** (typically as
    fp16 on CUDA to halve VRAM; fp32 on CPU where fp16 matmul is slow) and every
    per-batch gather is a device-side ``index_select`` -- zero host-to-device
    transfers per step. Indexing returns fp32 rows so the downstream model /
    correlation loss see the same dtype as the legacy path (the fp16 storage is
    the only precision change, and it is intentional per the scale plan).
    """

    def __init__(self, X, device, storage_dtype=None, upload_chunk=1_000_000):
        if storage_dtype is None:
            storage_dtype = torch.float16 if "cuda" in str(device) else torch.float32
        if torch.is_tensor(X):
            self.tensor = X.to(device=device, dtype=storage_dtype).contiguous()
        else:
            # Upload row-chunks so a memmap-backed X never materialises a full
            # host fp32 copy (respects the >=2 GB no-materialise rule); only one
            # ``upload_chunk``-row slice is transiently held on the host.
            n = int(X.shape[0]); d = int(X.shape[1])
            self.tensor = torch.empty((n, d), dtype=storage_dtype, device=device)
            for i in range(0, n, upload_chunk):
                end = min(i + upload_chunk, n)
                chunk = np.asarray(X[i:end], dtype=np.float32)
                self.tensor[i:end].copy_(torch.from_numpy(chunk).to(storage_dtype))
        self.device = device
        self.storage_dtype = storage_dtype
        self._n = int(self.tensor.shape[0])

    def __len__(self):
        return self._n

    def to(self, device):  # already resident; keep the contract
        if str(device) != str(self.device):
            self.tensor = self.tensor.to(device)
            self.device = device
        return self

    def index_select(self, idx):
        """Gather rows for a device LongTensor ``idx`` as fp32 device rows."""
        return self.tensor.index_select(0, idx).float()

    def __getitem__(self, idx):
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(np.asarray(idx), dtype=torch.long,
                                  device=self.device)
        else:
            idx = idx.to(device=self.device, dtype=torch.long)
        return self.index_select(idx)


#: R0262 symmetric per-row int8 divisor. 127 (not 128) keeps the code symmetric
#: so ``-128`` is never produced and ``|q| <= 127`` always holds.
INT8_DIVISOR = 127.0

#: Above this int8-payload size, HostInt8ArrayDataset does NOT pin the whole array up
#: front. Pinning is a host-thread-blocking cudaHostRegister; at 2M (0.77 GB) it is
#: fast, but at 50M (19.2 GB) / 100M (38.4 GB) it blocks the main thread for minutes
#: with no cooperative-abort poll and trips the node liveness watchdog (R0267 seed-42
#: SIGINT at 4.1 min inside pin_memory). Above the threshold the per-batch gathers
#: (~8192 rows ≈ 3 MB) transfer synchronously, which is negligible; the int8 DATA — and
#: therefore the trained map — is byte-identical whether or not the array is pinned
#: (pinning only changes the host memory location / transfer async, never the values).
_HOSTINT8_PIN_BYTES_MAX = 4 * 1024 ** 3  # 4 GiB — 2M pins (unchanged), 50M/100M skip


def quantize_int8_rows(block):
    """Encode fp32 rows as int8 + exact per-row fp16 scale (R0262 encoder).

    Byte-for-byte identical to
    ``round0262_host_int8_adapter.quantise_block_int8`` /
    ``round0103_substrate.quantize_block`` — verified to reproduce the sealed
    100M substrate at ``round-0262/artifacts/minilm-mixed-100m-int8-v1`` bit for
    bit (int8 rows AND fp16 scale bits).

    * ``scale = max|row| / 127`` **stored as fp16**; a genuinely all-zero row
      gets the smallest positive fp16 normal so ``scale > 0`` always holds
      (``HostInt8MaterializedArray`` refuses ``scale <= 0``) while the row still
      dequantises to exactly zero.
    * ``q = clip(rint(row / scale_fp16), -127, 127)`` as int8 — the encoding
      divides by the **fp16** scale (cast back to fp32), the same value the
      device multiplies by on dequant, so the round trip carries no
      scale-representation error beyond what the stored fp16 scale implies.
    """
    block = np.asarray(block, dtype=np.float32)
    absmax = np.abs(block).max(axis=1)
    # smallest fp16 normal (6.104e-5) for all-zero rows, pre-cast
    absmax = np.where(absmax > 0, absmax, np.float32(6.104e-5))
    scales = (absmax / np.float32(INT8_DIVISOR)).astype(np.float16)
    # post-cast positive floor (6.0e-8) so no scale underflows to 0 in fp16
    scales = np.where(scales > 0, scales, np.float16(6.0e-8)).astype(np.float16)
    encoded = np.rint(block / scales.astype(np.float32)[:, None])
    np.clip(encoded, -127, 127, out=encoded)
    return encoded.astype(np.int8), scales


class SealedInt8Substrate:
    """Memmap view over a C2 sealed int8 substrate directory (embeddings.i8 +
    scales.f16 [+ manifest.json]). Presents `.shape`, `__len__`, and a
    dequantizing `__getitem__` so it works as X for BOTH `fit` (host_int8 branch
    reads `.encoded`/`.scales` directly, no re-encode) and `transform` (slices
    return dequantized fp32 rows, never materializing the whole array).

    Marker attributes let callers assert the no-double-norm contract:
      * ``sealed_int8`` is True   -> _norm() must refuse it (fail closed).
      * ``_prenormalized`` is True -> the sealed branch asserts this before use.
    """
    sealed_int8 = True
    _prenormalized = True

    def __init__(self, path, dim=None, verify_hashes=True):
        import json, os, hashlib
        path = str(path)
        i8p = os.path.join(path, "embeddings.i8")
        scp = os.path.join(path, "scales.f16")
        manp = os.path.join(path, "manifest.json")
        rows = None; man = None
        if os.path.isfile(manp):
            man = json.loads(open(manp).read())
            rows, dim = int(man["rows"]), int(man["dim"])
            if not man.get("normalized_before_quant", False):
                raise ValueError("sealed substrate manifest is not normalized_before_quant")
        if dim is None:
            raise ValueError("SealedInt8Substrate needs dim (manifest.json absent)")
        i8_bytes = os.path.getsize(i8p); sc_bytes = os.path.getsize(scp)
        if rows is None:
            rows = i8_bytes // dim
        if i8_bytes != rows * dim or sc_bytes != rows * 2:
            raise ValueError(f"sealed byte geometry mismatch: i8={i8_bytes} sc={sc_bytes} "
                             f"rows={rows} dim={dim}")
        # review #9: LOADER VERIFIES HASHES. A sealed substrate built by the
        # hardened build_int8_substrate.py carries manifest["sha256"]; re-stream
        # both files (1 MiB chunks, never materialised) and fail closed on any
        # mismatch before the 30M train trusts a corrupt/tampered/truncated seal.
        # One-time ~i8_bytes read at open; set verify_hashes=False only for a
        # throwaway re-open of an already-verified seal in the same process.
        want = (man or {}).get("sha256")
        if verify_hashes and want:
            for fname, want_hex in want.items():
                h = hashlib.sha256()
                with open(os.path.join(path, fname), "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                if h.hexdigest() != want_hex:
                    raise ValueError(f"sealed {fname}: SHA-256 mismatch vs manifest "
                                     f"(corrupt/tampered seal) at {path}")
        elif verify_hashes and man is not None:
            raise ValueError("sealed manifest has no sha256 block — rebuild with the "
                             "hardened build_int8_substrate.py before training on it")
        self.encoded = np.memmap(i8p, dtype=np.int8, mode="r", shape=(rows, dim))
        self.scales = np.memmap(scp, dtype="<f2", mode="r", shape=(rows,))
        self.shape = (rows, dim)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, sl):
        enc = np.asarray(self.encoded[sl], dtype=np.float32)
        sc = np.asarray(self.scales[sl], dtype=np.float32)
        return enc * sc[..., None] if enc.ndim == 2 else enc * sc


def load_sealed_int8_substrate(path, dim=None):
    return SealedInt8Substrate(path, dim=dim)


class HostInt8ArrayDataset:
    """Feature matrix held in **host** RAM as int8 rows + exact per-row fp16
    scales; dequantised to fp32 **on device** per gather.

    Opt-in residency (``x_residency="host_int8"``) for maps whose fp16/fp32
    feature matrix will not fit VRAM: at 25M x 384 the fp32 matrix is 35.76 GiB
    and the fp16 matrix 17.9 GiB, but the int8 payload is 9.6 GiB and lives on
    the host, so the card only ever holds the per-batch dequantised rows. The
    encoding matches R0262 exactly (see ``quantize_int8_rows``).

    Interface-compatible with ``DeviceArrayDataset``: it exposes ``__len__``,
    ``to``, ``index_select`` (device ``LongTensor`` -> fp32 device rows) and
    ``__getitem__``, so ``DeviceEdgeSampler`` / ``HostStreamEdgeSampler`` and the
    fneg / density / mid-near gathers (``self._X_dev.index_select(...)``) all use
    it unchanged. Indexing returns fp32 rows, exactly like the fp16 device store,
    so the model sees the same dtype as every other path — the int8 storage is
    the only precision change and it is intentional per the scale plan.
    """

    #: Marker so callers / tests can positively confirm the int8 path is active
    #: (mirrors ``HostInt8MaterializedArray.round0034_host_int8``).
    host_int8_dataset = True

    def __init__(self, X, device, *, encoded=None, scales=None,
                 encode_chunk=1_000_000, resident="host", fast_input=False):
        # GUARD (review 2026-08-28): device residency and C1's fast_input are mutually
        # exclusive — gather_pairs reads the HOST-side _enc_np arrays, whose semantics
        # diverge when the int8 X lives on the device. Fail closed rather than admit an
        # undefined combined path from a future arm spec.
        if resident == "device" and fast_input:
            raise ValueError("HostInt8ArrayDataset: resident='device' and fast_input are "
                             "mutually exclusive (C1 gather_pairs reads host-side _enc_np).")
        if encoded is None:
            # Encode row-chunks so a memmap-backed X never materialises a full
            # host fp32 copy (respects the >=2 GB no-materialise rule); only one
            # ``encode_chunk``-row slice is transiently held on the host.
            n = int(X.shape[0]); d = int(X.shape[1])
            encoded = np.empty((n, d), dtype=np.int8)
            scales = np.empty((n,), dtype=np.float16)
            for i in range(0, n, encode_chunk):
                end = min(i + encode_chunk, n)
                blk = np.asarray(X[i:end], dtype=np.float32)
                enc_i, sc_i = quantize_int8_rows(blk)
                encoded[i:end] = enc_i
                scales[i:end] = sc_i
        # Contiguity guard (R0267): a pre-sealed int8 substrate is handed in as a
        # file-backed ``np.memmap`` prefix (``substrate.i8[:N]``), already
        # C-contiguous. ``np.ascontiguousarray`` is a no-op for a contiguous
        # array, but skip it explicitly when the input is already C-contiguous so
        # no numpy version can ever materialise a 19.2/38.4 GB anonymous copy of
        # the memmap — ``torch.from_numpy`` then shares the mmap and the payload
        # stays file-backed. The encode-from-array path builds a fresh
        # C-contiguous ``np.empty``, so it also skips the copy (behaviour
        # unchanged).
        if not encoded.flags["C_CONTIGUOUS"]:
            encoded = np.ascontiguousarray(encoded)
        if not scales.flags["C_CONTIGUOUS"]:
            scales = np.ascontiguousarray(scales)
        # Same invariants HostInt8MaterializedArray enforces.
        if (encoded.ndim != 2
                or encoded.dtype != np.dtype("int8")
                or scales.shape != (encoded.shape[0],)
                or scales.dtype != np.dtype("float16")
                or not np.all(np.isfinite(scales))
                or np.any(scales <= 0)):
            raise ValueError(
                "HostInt8ArrayDataset requires int8 rows and finite positive "
                "fp16 scales")
        self.device = device
        # Pin the whole array up front only when it is small enough to pin quickly;
        # above _HOSTINT8_PIN_BYTES_MAX skip the pin (per-batch transfer is synchronous)
        # so a 19.2/38.4 GB pin cannot stall the main thread past the liveness watchdog.
        self._pin = bool("cuda" in str(device)
                         and int(encoded.nbytes) <= _HOSTINT8_PIN_BYTES_MAX)
        self._resident = resident
        self._fast_input = bool(fast_input)
        if self._fast_input:
            # C1: DO NOT pin or copy the full matrix — that full-matrix pin is
            # the 30M memlock blocker (~21.5 GiB @ 30M×768 > 15.4 GiB ceiling).
            # Keep codes/scales as plain numpy (page-cache-backed memmap on the
            # sealed path, zero-copy) and gather per batch into two small pinned
            # slots. `np.ascontiguousarray` above is a NO-OP for the already
            # C-order sealed memmap, so no 21.5 GiB copy happens here.
            self._enc_np = encoded          # int8 (N, D), C-order (ndarray or memmap)
            self._sc_np = scales            # fp16 (N,)
            self._i8 = None                 # no resident full-matrix tensor
            self._scales = None
            self._slots = None              # two pinned slots, sized on first gather
            self._slot_index = 0
            self._buffer_rows = 0
        else:
            self._i8 = torch.from_numpy(encoded)
            self._scales = torch.from_numpy(scales)
            if resident == "device":
                self._i8 = self._i8.to(device)          # full int8 X resident on GPU (one upload)
                self._scales = self._scales.to(device)
            elif self._pin:
                self._i8 = self._i8.pin_memory()
                self._scales = self._scales.pin_memory()
        self.shape = (int(encoded.shape[0]), int(encoded.shape[1]))
        self.storage_dtype = torch.int8
        self._n = int(encoded.shape[0])

    def _ensure_slots(self, rows):
        """Allocate the two pinned host slots (M1) once, sized to the batch.
        `rows` is bounded by batch_size (num_pos+num_neg) and constant across a
        run, so this allocates exactly once — no growth path, no leak."""
        if self._slots is not None:
            if rows > self._buffer_rows:
                # batch never grows mid-run; treat as a contract violation.
                raise RuntimeError(
                    f"gather batch {rows} exceeds slot buffer {self._buffer_rows}")
            return
        self._buffer_rows = int(rows)
        d = self.shape[1]
        self._slots = []
        for _ in range(2):
            si8 = torch.empty((rows, d), dtype=torch.int8, pin_memory=True)
            di8 = torch.empty_like(si8, pin_memory=True)
            ssc = torch.empty((rows,), dtype=torch.float16, pin_memory=True)
            dsc = torch.empty_like(ssc, pin_memory=True)
            self._slots.append({"src_i8": si8, "dst_i8": di8,
                                "src_sc": ssc, "dst_sc": dsc, "event": None})

    def gather_pairs(self, src_idx, dst_idx):
        """Combined endpoint gather for two device LongTensors of equal length.
        Synchronous (no producer thread): host fancy-index BOTH endpoints into
        one pinned slot (M1/M2), ONE non-blocking H2D from the pinned slot (M3),
        dequant + split. Two slots + per-slot CUDA events let the current fill
        proceed while the previous slot's H2D is still in flight, and overlap the
        host gather with the GPU compute already queued for the prior batch.
        Identical dequant arithmetic to two index_select calls. rankneg-agnostic:
        the caller supplies indices that already include rank-window negatives."""
        src_np = src_idx.detach().to("cpu", dtype=torch.long).numpy()
        dst_np = dst_idx.detach().to("cpu", dtype=torch.long).numpy()
        c = len(src_np)
        self._ensure_slots(c)
        si = self._slot_index
        self._slot_index ^= 1                       # round-robin the two slots
        slot = self._slots[si]
        ev = slot["event"]
        if ev is not None:
            ev.synchronize()                        # guard: prior H2D on this slot done
        slot["src_i8"].numpy()[:c] = self._enc_np[src_np]
        slot["dst_i8"].numpy()[:c] = self._enc_np[dst_np]
        slot["src_sc"].numpy()[:c] = self._sc_np[src_np]
        slot["dst_sc"].numpy()[:c] = self._sc_np[dst_np]
        s_i8 = slot["src_i8"][:c].to(self.device, non_blocking=True)
        d_i8 = slot["dst_i8"][:c].to(self.device, non_blocking=True)
        s_sc = slot["src_sc"][:c].to(self.device, non_blocking=True)
        d_sc = slot["dst_sc"][:c].to(self.device, non_blocking=True)
        src = s_i8.float() * s_sc.float().view(-1, 1)
        dst = d_i8.float() * d_sc.float().view(-1, 1)
        nev = torch.cuda.Event()
        nev.record(torch.cuda.current_stream(self.device))
        slot["event"] = nev
        return src, dst

    def __len__(self):
        return self._n

    def to(self, device):  # int8 rows stay on host; only the dequant target moves
        self.device = device
        if self._fast_input:
            self._pin = False
            return self          # no resident matrix to (re-)pin in fast mode
        if self._resident == "device":
            self._pin = False
            return self          # int8 X already resident on device; nothing to (re-)pin
        # Same size guard as __init__: never pin a large array here either (avoids the
        # main-thread pin stall / watchdog trip at 50M/100M).
        self._pin = bool("cuda" in str(device)
                         and int(self._i8.nbytes) <= _HOSTINT8_PIN_BYTES_MAX)
        if self._pin and not self._i8.is_pinned():
            self._i8 = self._i8.pin_memory()
            self._scales = self._scales.pin_memory()
        return self

    def index_select(self, idx):
        """Gather rows for a ``LongTensor`` ``idx`` as fp32 **device** rows.

        Dequant is ``int8.float() * scale.float()`` on the device — the exact
        arithmetic ``HostInt8MaterializedArray`` performs
        (``round0034_pipeline.py:903``).
        """
        if self._fast_input:
            # Epoch-boundary path (rank-order projection / density). No resident
            # pinned matrix in fast mode: pageable numpy gather -> device.
            if torch.is_tensor(idx):
                rows = idx.detach().to("cpu", dtype=torch.long).numpy()
            else:
                rows = np.asarray(idx, dtype=np.int64)
            enc = np.ascontiguousarray(self._enc_np[rows])
            sc = np.asarray(self._sc_np[rows], dtype=np.float32)
            rt = torch.from_numpy(enc).to(self.device).float()
            st = torch.from_numpy(sc).to(self.device).unsqueeze(1)
            return rt * st
        if self._resident == "device":
            idx_dev = idx.to(device=self.device, dtype=torch.long)   # stays on device
            rows = self._i8.index_select(0, idx_dev).float()          # device gather
            sc = self._scales.index_select(0, idx_dev).float().unsqueeze(1)
            return rows * sc                                          # on-device dequant, no H2D
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(np.asarray(idx), dtype=torch.long)
        idx_cpu = idx.detach().to("cpu", dtype=torch.long)
        rows_i8 = self._i8.index_select(0, idx_cpu)
        sc = self._scales.index_select(0, idx_cpu)
        rows = rows_i8.to(self.device, non_blocking=self._pin).float()
        sc_dev = sc.to(self.device, non_blocking=self._pin).float().unsqueeze(1)
        return rows * sc_dev

    def __getitem__(self, idx):
        return self.index_select(idx)


class DeviceEdgeSampler:
    """Fully device-resident balanced edge sampler (GPU-resident fast path).

    Drop-in replacement for ``EdgeListBalancedIterator`` + ``DataPrefetcher``:
    each ``__next__`` yields ``(src_feats, dst_feats, targets)`` already on the
    training device, gathered via ``index_select`` from a resident feature
    matrix. No Python list-of-tuples round-trip, no per-batch host-to-device
    feature copy, no rejection-loop sync.

    Semantics vs the legacy path (documented distribution-level equivalence):

    * Positive edges: same directed-edge universe, normally streamed in a
      per-epoch random permutation (``torch.randperm``).  Large graphs may draw
      bounded batches with replacement instead.  The explicit
      ``uniform_with_replacement`` mode makes that bounded uniform distribution
      independent of the process threshold (the authenticated Round-0014 path).
      In-batch shuffling is dropped because the BCE + correlation losses are
      permutation-invariant over the batch, so it never affected the gradient.
    * Negatives: ``neg_src`` uniform over ``[0, n_nodes)``; ``neg_dst`` drawn as
      ``(neg_src + offset) mod n_nodes`` with ``offset`` uniform over
      ``[1, n_nodes)``. This is *exactly* the conditional distribution of
      independent-uniform sampling with self-pair rejection (dst uniform over the
      ``n_nodes-1`` non-self nodes), but needs no rejection loop / sync.
    * RNG stream differs from the numpy path (torch generator, per-seed
      deterministic). Distribution is equivalent; bitwise values are not.
    * ``edge_set`` (graph-neighbour rejection) is **not** supported here -- the
      caller must fall back to the legacy path when ``reject_neighbors`` is set.
    """

    def __init__(self, dataset, sources, targets, weights, n_nodes,
                 pos_ratio=0.2, batch_size=4096, shuffle=True,
                 random_state=0, positive_target_mode="binary",
                 weighted_edge_sampling=False,
                 uniform_with_replacement=False,
                 positive_source_rows=None,
                 fixed_edges_per_source=None,
                 device="cpu", fast_host_int8_input=False):
        self.dataset = dataset          # DeviceArrayDataset
        self.device = device
        self.n_nodes = int(n_nodes)
        self.pos_ratio = pos_ratio
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.positive_target_mode = positive_target_mode
        self.source_n_pos = int(len(sources))
        self.num_pos = max(1, int(batch_size * pos_ratio))
        self.num_neg = batch_size - self.num_pos
        # C1 fast host-int8 transport: only when the dataset supports the
        # combined gather (HostInt8ArrayDataset with fast_input=True) AND targets
        # are binary (cached-label path). Off => byte-identical legacy behavior.
        self._fast_gather = bool(fast_host_int8_input) and hasattr(
            dataset, "gather_pairs") and positive_target_mode == "binary"
        self.fused_endpoint_forward = self._fast_gather   # M6; core guards bn/dropout
        self._cached_labels = None                        # M5, lazily sized

        self.positive_source_rows_t = None
        self.fixed_edges_per_source = None
        if (positive_source_rows is None) != (fixed_edges_per_source is None):
            raise ValueError(
                "positive_source_rows and fixed_edges_per_source must be supplied together"
            )
        if positive_source_rows is not None:
            allowed = np.asarray(positive_source_rows, dtype=np.int64)
            k = int(fixed_edges_per_source)
            if (
                allowed.ndim != 1
                or len(allowed) < 2
                or not np.array_equal(allowed, np.unique(allowed))
                or allowed[0] < 0
                or allowed[-1] >= self.n_nodes
                or k <= 0
                or self.source_n_pos != self.n_nodes * k
                or weighted_edge_sampling
                or not uniform_with_replacement
            ):
                raise ValueError(
                    "capped source universe requires sorted unique in-range rows, "
                    "a fixed-k graph, and uniform-with-replacement sampling"
                )
            self.positive_source_rows_t = torch.as_tensor(
                allowed, dtype=torch.int32, device=device
            )
            self.fixed_edges_per_source = k
            self.n_pos = len(allowed) * k
        else:
            self.n_pos = self.source_n_pos

        if positive_target_mode not in ("binary", "probability"):
            raise ValueError(f"Unknown positive_target_mode: {positive_target_mode}")
        if positive_target_mode == "probability" and weights is None:
            raise ValueError(
                "positive_target_mode='probability' requires edge weights, "
                "but none were loaded."
            )
        if self.n_nodes < 2:
            raise ValueError("DeviceEdgeSampler requires n_nodes >= 2.")

        # Directed edges resident on the device as int32 (half the memory of
        # int64; matters at >=8M edges). The per-batch selection is cast to long
        # in __next__ for the feature gather — result-identical, far leaner.
        self.sources_t = torch.as_tensor(np.asarray(sources), dtype=torch.int32,
                                         device=device)
        self.targets_t = torch.as_tensor(np.asarray(targets), dtype=torch.int32,
                                         device=device)
        if positive_target_mode == "probability":
            self.weights_t = torch.as_tensor(np.asarray(weights),
                                             dtype=torch.float32, device=device)
        else:
            self.weights_t = None

        # Weighted edge sampling (reference-UMAP behaviour): draw positive edges
        # with frequency proportional to their fuzzy membership strength, instead
        # of a uniform once-per-epoch permutation. Strong local edges get
        # attracted many more times; weak/long-range edges rarely. Implemented as
        # inverse-CDF sampling (searchsorted over the normalised cumulative
        # weights) so it is O(n_pos log n_pos)/epoch and has no category cap.
        self.weighted_edge_sampling = bool(weighted_edge_sampling)
        self.uniform_with_replacement = bool(uniform_with_replacement)
        if self.weighted_edge_sampling and self.uniform_with_replacement:
            raise ValueError(
                "uniform_with_replacement cannot be combined with "
                "weighted_edge_sampling")
        self.sample_cdf = None
        if self.weighted_edge_sampling:
            if weights is None:
                raise ValueError(
                    "weighted_edge_sampling=True requires edge weights, "
                    "but none were loaded."
                )
            w = torch.as_tensor(np.asarray(weights), dtype=torch.float64,
                                 device=device)
            # S0: fail closed on degenerate weights rather than collapsing every
            # draw onto one edge. Non-finite or negative weights are invalid; a
            # non-positive total is unsamplable. Constant positive weights are
            # explicitly uniform-equivalent (linear CDF) — allowed, logged.
            if not bool(torch.isfinite(w).all()):
                raise ValueError("weighted_edge_sampling: non-finite edge weights (S0).")
            if bool((w < 0).any()):
                raise ValueError("weighted_edge_sampling: negative edge weights (S0).")
            total = float(w.sum())
            if not (total > 0):
                raise ValueError(f"weighted_edge_sampling: non-positive weight total {total} — "
                                 f"unsamplable; refuse rather than collapse all draws (S0).")
            wmin, wmax = float(w.min()), float(w.max())
            if wmax - wmin <= 1e-12 * max(1.0, abs(wmax)):
                logging.info("weighted_edge_sampling: constant weights → uniform-equivalent (S0).")
            cdf = torch.cumsum(w, dim=0)
            cdf = cdf / total
            self.sample_cdf = cdf  # float64, monotonic in (0, 1]

        # Persistent generator: state advances across batches AND epochs, so
        # negatives + permutations differ every epoch (matches the numpy path's
        # "rng advances across epochs" behaviour without an explicit resample).
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(int(random_state))
        self.perm = None
        self.pos_idx = 0
        self.batch_no = 0
        # Per-batch sampling: for very large edge lists, building a full-epoch
        # permutation is prohibitive — torch.randperm(n_pos) needs ~3x the array
        # in transient sort workspace (e.g. ~14 GB at 605M edges), which OOMs the
        # fast path. Above the threshold, draw each batch's indices on the fly
        # (with replacement) — O(batch) memory, statistically equivalent for SGD.
        import os
        self._per_batch = self.uniform_with_replacement or self.n_pos > int(
            os.environ.get("PER_BATCH_EDGE_THRESHOLD", 400_000_000))
        # Grouped negatives (efficiency-tranche C, promoted 2026-09-08): draw n/tails unique negative SOURCES, each
        # with `tails` independent tails, instead of n independent sources — fewer unique endpoints to forward (C
        # microbench: 1.42x on uniform negs). Opt-in via env so every existing run is byte-identical when unset.
        # Groups ONLY the neg_src draw; neg_dst still drawn per-element (uniform-offset OR rank-window), so it
        # composes with rankneg (Option Y). CHANGES within-batch neg correlations -> quality gated separately.
        self._grouped_neg = int(os.environ.get("GROUPED_NEGATIVES", "0"))
        self._grouped_tails = int(os.environ.get("GROUPED_TAILS", "4"))
        # Endpoint reuse (efficiency-tranche C1, 2026-09-08): forward each UNIQUE endpoint row once and gather back to
        # pair order, instead of forwarding every src/dst feature. The actual neural-work reduction the microbench
        # measured (grouping alone doesn't reduce forwards — this does). Opt-in via env; core.py has the matching
        # reuse branch. Gradient-identical to the direct forward (deterministic pointwise layers, gather preserves
        # pair order → loss sees identical src/dst embeddings). BN/dropout must be off (core guards it).
        self._endpoint_reuse = int(os.environ.get("ENDPOINT_REUSE", "0"))
        self.endpoint_reuse = bool(self._endpoint_reuse)
        # Card011 verified/collision negative injection (opt-in, default-off). When
        # `_inject_frac`>0 and a pool is set, the front k=round(frac*num_neg) NEGATIVE
        # slots are overwritten with pool pairs drawn via self.gen (seed-deterministic),
        # BEFORE the p/neg concat -> they become ordinary target-0 negatives flowing
        # through the identical BCE/tanh-cap/fneg path (no second loss term; total pair
        # count + weighting preserved). Trainer swaps the pool tensors at refresh steps.
        # Off (_inject_frac==0) => every existing run is byte-identical.
        self._inject_src = None
        self._inject_dst = None
        self._inject_frac = 0.0
        # DISTINCT generator for the injection slot-index draw so it NEVER consumes the
        # background negative/positive stream (self.gen). With injection off OR on, self.gen
        # advances identically -> every background draw (positives + the [k:] negative slots)
        # is byte-identical; only the front-k slot VALUES are overwritten (the intervention).
        # Seeded deterministically off random_state for reproducibility + arm matching.
        self._inject_gen = torch.Generator(device=device)
        self._inject_gen.manual_seed(int(random_state) + 918273)
        self._inject_slot_count = 0        # actual injected exposure (zero => intervention never applied)
        self._inject_batch_count = 0

    def __len__(self):
        return int(np.ceil(self.n_pos / self.num_pos))

    def _draw_idx(self, m):
        """Draw m positive-edge indices (per-batch mode)."""
        if self.positive_source_rows_t is not None:
            positions = torch.randint(
                0,
                len(self.positive_source_rows_t),
                (m,),
                generator=self.gen,
                device=self.device,
            )
            rows = self.positive_source_rows_t.index_select(0, positions).long()
            slots = torch.randint(
                0,
                self.fixed_edges_per_source,
                (m,),
                generator=self.gen,
                device=self.device,
            )
            return rows * self.fixed_edges_per_source + slots
        if self.weighted_edge_sampling:
            u = torch.rand(m, generator=self.gen, device=self.device,
                           dtype=torch.float64)
            return torch.searchsorted(self.sample_cdf, u).clamp_(max=self.n_pos - 1)
        return torch.randint(0, self.n_pos, (m,), generator=self.gen,
                             device=self.device)

    def __iter__(self):
        self.pos_idx = 0
        self.batch_no = 0
        if self._per_batch:
            self.perm = None            # sampled per batch in __next__
        elif self.weighted_edge_sampling:
            # Inverse-CDF draw of n_pos edges ∝ membership strength (with
            # replacement). Keeps the epoch length identical (n_pos positive
            # slots) but concentrates attraction on strong local edges.
            u = torch.rand(self.n_pos, generator=self.gen, device=self.device,
                           dtype=torch.float64)
            self.perm = torch.searchsorted(self.sample_cdf, u).clamp_(
                max=self.n_pos - 1)
        elif self.shuffle:
            self.perm = torch.randperm(self.n_pos, generator=self.gen,
                                       device=self.device)
        else:
            self.perm = torch.arange(self.n_pos, device=self.device)
        return self

    def configure_rank_negatives(self, window, exclude_neighbors=False):
        """Enable umap-0.6dev-style rank-window hard negatives (sandbox).

        After ``set_rank_order`` installs a 1D rank order of the nodes (the
        caller projects the CURRENT embedding on a random direction each epoch
        and argsorts), ``neg_dst`` is drawn from a ±``window`` band around
        ``neg_src``'s rank instead of uniformly — O(N log N) hard-negative
        mining (upstream ``negative_selection_range``, umap/layouts.py:1395).
        Until the first ``set_rank_order`` the draw stays uniform, so epoch 0
        starts exactly like the baseline.
        """
        if self.positive_source_rows_t is not None:
            raise ValueError(
                "rank-window negatives are not implemented for the capped "
                "source-universe path (fail closed)")
        window = int(window)
        if not 0 < window < self.n_nodes:
            raise ValueError(f"rank window {window} not in (0, n_nodes)")
        if exclude_neighbors:
            # exclusion needs a per-node neighbour table; only a fixed-k,
            # source-major edge layout gives one for free. Verify, else refuse.
            k, rem = divmod(self.source_n_pos, self.n_nodes)
            table_ok = rem == 0 and k > 0
            if table_ok:
                srcs = self.sources_t.view(self.n_nodes, k)
                table_ok = bool((srcs == srcs[:, :1]).all())
            if not table_ok:
                raise ValueError(
                    "rankneg_exclude_neighbors requires a fixed-k source-major "
                    "edge layout (fail closed)")
            self._rank_neighbors_t = self.targets_t.view(self.n_nodes, k)
        self._rank_window = window
        self._rank_exclude_neighbors = bool(exclude_neighbors)
        self._rank_of_node = None
        self._node_at_rank = None

    def set_rank_order(self, node_at_rank):
        """Install this epoch's rank order (int tensor: rank -> node)."""
        if getattr(self, "_rank_window", 0) <= 0:
            raise ValueError("configure_rank_negatives was never called")
        node_at_rank = node_at_rank.to(device=self.device, dtype=torch.long)
        if node_at_rank.shape != (self.n_nodes,):
            raise ValueError(f"rank order shape {tuple(node_at_rank.shape)} != "
                             f"({self.n_nodes},)")
        self._node_at_rank = node_at_rank
        rank_of_node = torch.empty_like(node_at_rank)
        rank_of_node[node_at_rank] = torch.arange(
            self.n_nodes, device=self.device)
        self._rank_of_node = rank_of_node

    def _rank_window_dst(self, neg_src, n):
        """dst from a ±window band around src's rank (never offset 0)."""
        w = self._rank_window
        mag = torch.randint(1, w + 1, (n,), generator=self.gen,
                            device=self.device)
        sign = torch.randint(0, 2, (n,), generator=self.gen,
                             device=self.device) * 2 - 1
        rank = (self._rank_of_node.index_select(0, neg_src)
                + mag * sign) % self.n_nodes
        return self._node_at_rank.index_select(0, rank)

    def _inject_active(self):
        return getattr(self, "_inject_frac", 0.0) > 0.0 and self._inject_src is not None

    def _apply_injection(self, neg_src, neg_dst, n):
        """Card011: overwrite the front k negative slots with pool pairs, on the SHARED exit path (after
        WHICHEVER background branch — rank-window or uniform — drew neg_src/neg_dst). Uses a SEPARATE
        _inject_gen so the background stream is untouched. Counts actual injected exposure. Off by default."""
        if not self._inject_active():
            return neg_src, neg_dst
        k = int(round(self._inject_frac * n))
        if k > 0 and self._inject_src.shape[0] > 0:
            pos = torch.randint(0, self._inject_src.shape[0], (k,),
                                generator=self._inject_gen, device=self.device)
            neg_src = neg_src.clone(); neg_dst = neg_dst.clone()
            neg_src[:k] = self._inject_src.index_select(0, pos)
            neg_dst[:k] = self._inject_dst.index_select(0, pos)
            self._inject_slot_count += int(k)
            self._inject_batch_count += 1
        return neg_src, neg_dst

    def _sample_negatives(self, n):
        if self.positive_source_rows_t is not None:
            if self._inject_active():                                        # fail-closed: unsupported path
                raise RuntimeError("card011 injection is not supported on the positive_source_rows negative "
                                   "path — refuse rather than silently skip the intervention.")
            universe = len(self.positive_source_rows_t)
            src_pos = torch.randint(
                0, universe, (n,), generator=self.gen, device=self.device
            )
            offset = torch.randint(
                1, universe, (n,), generator=self.gen, device=self.device
            )
            dst_pos = (src_pos + offset) % universe
            return (
                self.positive_source_rows_t.index_select(0, src_pos).long(),
                self.positive_source_rows_t.index_select(0, dst_pos).long(),
            )
        if getattr(self, "_grouped_neg", 0):                                # grouped: n/tails unique srcs, each x tails
            if self._inject_active():
                raise RuntimeError("card011 injection is not supported with GROUPED_NEGATIVES (fail-closed).")
            t = self._grouped_tails
            ns = torch.randint(0, self.n_nodes, ((n + t - 1) // t,), generator=self.gen, device=self.device)
            neg_src = ns.repeat_interleave(t)[:n]
        else:
            neg_src = torch.randint(0, self.n_nodes, (n,), generator=self.gen,
                                    device=self.device)
        if getattr(self, "_rank_window", 0) > 0 and self._rank_of_node is not None:
            neg_dst = self._rank_window_dst(neg_src, n)
            if self._rank_exclude_neighbors:
                # one redraw pass for pairs that are graph neighbours; a second
                # collision is kept (approximate exclusion, like upstream's
                # bounded filtering — never a rejection loop on device).
                hit = (self._rank_neighbors_t.index_select(0, neg_src)
                       == neg_dst.unsqueeze(1).to(torch.int32)).any(dim=1)
                n_hit = int(hit.sum())
                if n_hit:
                    neg_dst = neg_dst.clone()
                    neg_dst[hit] = self._rank_window_dst(neg_src[hit], n_hit)
        else:
            # offset in [1, n_nodes-1] -> dst != src, uniform over non-self nodes.
            offset = torch.randint(1, self.n_nodes, (n,), generator=self.gen,
                                   device=self.device)
            neg_dst = (neg_src + offset) % self.n_nodes
        # SHARED injection exit (applies to rank-window AND uniform background draws).
        return self._apply_injection(neg_src, neg_dst, n)

    def __next__(self):
        if self._per_batch:
            if self.batch_no >= len(self):
                raise StopIteration
            self.batch_no += 1
            idx = self._draw_idx(self.num_pos)
        else:
            if self.perm is None:
                iter(self)
            if self.pos_idx >= self.n_pos:
                raise StopIteration
            end = min(self.pos_idx + self.num_pos, self.n_pos)
            idx = self.perm[self.pos_idx:end]
            self.pos_idx += self.num_pos

        p_src = self.sources_t.index_select(0, idx).long()
        p_dst = self.targets_t.index_select(0, idx).long()
        if self.positive_target_mode == "binary":
            p_labels = torch.ones(p_src.shape[0], dtype=torch.float32,
                                  device=self.device)
        else:
            p_labels = self.weights_t.index_select(0, idx)

        neg_src, neg_dst = self._sample_negatives(self.num_neg)
        all_src = torch.cat([p_src, neg_src])
        all_dst = torch.cat([p_dst, neg_dst])
        # card013 (opt-in, default-off): stash the pair-order node ids so the loop can gather per-pair
        # local-scale radii. Computed BEFORE any gather/endpoint-reuse, so they map 1:1 to the yielded pairs.
        if getattr(self, "_stash_ids", False):
            self._last_all_src = all_src
            self._last_all_dst = all_dst

        if self._fast_gather:
            # M5: cache the constant [ones(num_pos)|zeros(num_neg)] label vector;
            # rebuild ONLY on a short final batch (perm mode last chunk).
            n_pos_b = p_src.shape[0]
            if n_pos_b == self.num_pos:
                if self._cached_labels is None:
                    self._cached_labels = torch.cat([
                        torch.ones(self.num_pos, dtype=torch.float32, device=self.device),
                        torch.zeros(self.num_neg, dtype=torch.float32, device=self.device)])
                targets = self._cached_labels
            else:
                targets = torch.cat([
                    torch.ones(n_pos_b, dtype=torch.float32, device=self.device),
                    torch.zeros(self.num_neg, dtype=torch.float32, device=self.device)])
            if self._endpoint_reuse:                                        # C1: unique endpoints forwarded once + gathered
                uids, inv = torch.unique(torch.cat([all_src, all_dst]), return_inverse=True)
                return self.dataset.index_select(uids), inv, all_src.shape[0], targets
            # M3: one combined gather instead of two index_select calls.
            src_feats, dst_feats = self.dataset.gather_pairs(all_src, all_dst)
            return src_feats, dst_feats, targets

        neg_labels = torch.zeros(self.num_neg, dtype=torch.float32,
                                 device=self.device)
        targets = torch.cat([p_labels, neg_labels])
        if self._endpoint_reuse:                                            # C1 (non-fast-gather path too)
            uids, inv = torch.unique(torch.cat([all_src, all_dst]), return_inverse=True)
            return self.dataset.index_select(uids), inv, all_src.shape[0], targets
        src_feats = self.dataset.index_select(all_src)
        dst_feats = self.dataset.index_select(all_dst)
        return src_feats, dst_feats, targets


class EdgeListBalancedIterator:
    """Balanced batch iterator over a precomputed edge list with on-the-fly
    negatives.

    Yields ``(edge_batch, labels)`` where ``edge_batch`` is a list of
    ``(src, dst)`` int tuples and ``labels`` is a float32 numpy array — the same
    contract as ``BalancedEdgeBatchIterator`` / ``OnTheFlyBalancedIterator``.

    Parameters
    ----------
    sources, targets : np.ndarray (int)
        Directed positive edges. May be memmap-backed.
    weights : np.ndarray (float32) or None
        Per-edge P_sym weight. Ignored (and may be None) when
        ``positive_target_mode == "binary"``.
    n_nodes : int
        Number of training rows; negatives are drawn from ``[0, n_nodes)``.
    edge_set : set[int] or None
        Optional set of encoded positive-edge keys (``src*n_nodes+dst``) for
        neighbour rejection. When None only self-pairs are rejected.
    """

    def __init__(self, sources, targets, weights, n_nodes,
                 pos_ratio=0.2, batch_size=4096, shuffle=True,
                 random_state=0, positive_target_mode="binary",
                 edge_set=None):
        self.sources = sources
        self.targets = targets
        self.weights = weights
        self.n_pos = int(len(sources))
        self.n_nodes = int(n_nodes)
        self.pos_ratio = pos_ratio
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.positive_target_mode = positive_target_mode
        self.edge_set = edge_set
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)
        self.num_pos = max(1, int(batch_size * pos_ratio))
        self.num_neg = batch_size - self.num_pos
        self.perm = None
        self.pos_idx = 0

        if positive_target_mode == "probability" and weights is None:
            raise ValueError(
                "positive_target_mode='probability' requires edge weights, "
                "but none were loaded."
            )
        if positive_target_mode not in ("binary", "probability"):
            raise ValueError(
                f"Unknown positive_target_mode: {positive_target_mode}"
            )

    def __iter__(self):
        # Fresh shuffle each epoch. rng advances across epochs so negatives
        # differ too (no explicit resample needed).
        if self.shuffle:
            self.perm = self.rng.permutation(self.n_pos)
        else:
            self.perm = np.arange(self.n_pos)
        self.pos_idx = 0
        return self

    def __len__(self):
        return int(np.ceil(self.n_pos / self.num_pos))

    def _neg_invalid(self, neg_src, neg_dst):
        invalid = neg_src == neg_dst
        if self.edge_set is not None:
            keys = neg_src.astype(np.int64) * np.int64(self.n_nodes) + neg_dst.astype(np.int64)
            adj = np.fromiter((int(k) in self.edge_set for k in keys),
                              dtype=bool, count=len(keys))
            invalid = invalid | adj
        return invalid

    def _sample_negatives(self, n):
        neg_src = self.rng.randint(0, self.n_nodes, size=n).astype(np.int64)
        neg_dst = self.rng.randint(0, self.n_nodes, size=n).astype(np.int64)
        invalid = self._neg_invalid(neg_src, neg_dst)
        # Resample only the rejected candidates. Bounded retries — random
        # collisions are O(k/n_nodes), so this converges immediately in practice.
        tries = 0
        while invalid.any() and tries < 100:
            bad = np.flatnonzero(invalid)
            neg_src[bad] = self.rng.randint(0, self.n_nodes, size=len(bad))
            neg_dst[bad] = self.rng.randint(0, self.n_nodes, size=len(bad))
            invalid = self._neg_invalid(neg_src, neg_dst)
            tries += 1
        return neg_src, neg_dst

    def __next__(self):
        if self.perm is None:
            iter(self)
        if self.pos_idx >= self.n_pos:
            raise StopIteration

        end = min(self.pos_idx + self.num_pos, self.n_pos)
        idx = self.perm[self.pos_idx:end]
        self.pos_idx += self.num_pos

        p_src = np.asarray(self.sources[idx], dtype=np.int64)
        p_dst = np.asarray(self.targets[idx], dtype=np.int64)
        if self.positive_target_mode == "binary":
            p_labels = np.ones(len(p_src), dtype=np.float32)
        else:
            p_labels = np.asarray(self.weights[idx], dtype=np.float32)

        neg_src, neg_dst = self._sample_negatives(self.num_neg)

        all_src = np.concatenate([p_src, neg_src])
        all_dst = np.concatenate([p_dst, neg_dst])
        labels = np.concatenate([p_labels, np.zeros(len(neg_src), dtype=np.float32)])

        edge_batch = list(zip(all_src.tolist(), all_dst.tolist()))
        if self.shuffle:
            perm = self.rng.permutation(len(edge_batch))
            edge_batch = [edge_batch[i] for i in perm]
            labels = labels[perm]
        return edge_batch, labels


def excluded_source_edge_ranges(sources, excluded_source_rows):
    """Return sorted-edge ranges whose sources are excluded, plus their count."""
    src = np.asarray(sources)
    excluded = np.asarray(excluded_source_rows, dtype=np.int64)
    if (excluded.ndim != 1 or not np.array_equal(excluded, np.unique(excluded))):
        raise ValueError("excluded source rows must be sorted and unique")
    previous = None
    for start in range(0, len(src), 5_000_000):
        block = src[start:start + 5_000_000]
        if (len(block) and previous is not None and int(block[0]) < previous) or (
                len(block) > 1 and np.any(block[1:] < block[:-1])):
            raise ValueError("retained-node sampling requires a source-sorted edge list")
        if len(block):
            previous = int(block[-1])
    left = np.searchsorted(src, excluded, side="left")
    right = np.searchsorted(src, excluded, side="right")
    ranges = tuple((int(lo), int(hi)) for lo, hi in zip(left, right) if hi > lo)
    return ranges, int(np.sum(right - left, dtype=np.int64))


class HostStreamEdgeSampler:
    """Hybrid edge sampler (plan-100m B1): X resident on GPU, positive edges +
    weighted-sampling CDF resident on the HOST. A background daemon thread
    pre-draws positive-edge batches (weighted searchsorted or uniform) and
    pushes pinned (src_node, dst_node) index tensors into a bounded queue;
    ``__next__`` copies them H2D (non_blocking), draws negatives on-device, and
    gathers features from the resident X via ``DeviceArrayDataset.index_select``.

    Motivation: at k=50 fuzzy the edge arrays + weighted CDF (~23 GB at 1.157B
    edges) don't fit GPU alongside X, but X alone does. Keeping edges/CDF on
    host (plentiful RAM) and prefetching batches keeps the GPU fed without the
    fully-host legacy path's input-bound stall. Same on-device output contract
    as ``DeviceEdgeSampler`` -> plugs into ``_fast_device_path``.
    """

    def __init__(self, dataset, sources, targets, weights, n_nodes,
                 pos_ratio=0.2, batch_size=4096, random_state=0,
                 positive_target_mode="binary", weighted_edge_sampling=False,
                 device="cuda", n_workers=2, queue_size=8,
                 retained_node_rows=None):
        import threading, queue
        self.dataset = dataset            # DeviceArrayDataset (X resident)
        self.device = device
        self.n_nodes = int(n_nodes)
        self.batch_size = batch_size
        self.positive_target_mode = positive_target_mode
        self.weighted_edge_sampling = weighted_edge_sampling
        self.source_n_pos = int(len(sources))
        self.n_pos = self.source_n_pos
        self.num_pos = max(1, int(batch_size * pos_ratio))
        self.num_neg = batch_size - self.num_pos
        if self.n_nodes < 2:
            raise ValueError("HostStreamEdgeSampler requires n_nodes >= 2.")

        # Host-resident edges (int32) + f64 CDF (precision-safe on host RAM).
        self._src_h = np.ascontiguousarray(np.asarray(sources), dtype=np.int32)
        self._dst_h = np.ascontiguousarray(np.asarray(targets), dtype=np.int32)
        self._retained_node_mask_h = None
        self._retained_node_rows_t = None
        self.excluded_positive_edges = 0
        if retained_node_rows is not None:
            retained = np.asarray(retained_node_rows, dtype=np.int64)
            if (retained.ndim != 1 or len(retained) < 2
                    or not np.array_equal(retained, np.unique(retained))
                    or retained[0] < 0 or retained[-1] >= self.n_nodes):
                raise ValueError(
                    "retained_node_rows must be sorted, unique, in-range, and contain "
                    "at least two rows")
            allowed = np.zeros(self.n_nodes, dtype=bool)
            allowed[retained] = True
            excluded = np.flatnonzero(~allowed).astype(np.int64, copy=False)
            ranges, self.excluded_positive_edges = excluded_source_edge_ranges(
                self._src_h, excluded)
            self.n_pos = self.source_n_pos - self.excluded_positive_edges
            if self.n_pos <= 0:
                raise ValueError("retained node cap excludes every positive source edge")
            self._excluded_source_ranges = ranges
            self._retained_node_mask_h = allowed
            self._retained_node_rows_t = torch.as_tensor(
                retained, dtype=torch.int32, device=device)
        else:
            self._excluded_source_ranges = ()
        self._cdf_h = None
        if weighted_edge_sampling:
            if weights is None:
                raise ValueError("weighted_edge_sampling=True requires edge weights (S0).")
            # One in-place f64 work array becomes the CDF. The prior
            # np.cumsum(w) + cdf/total sequence transiently held two 5.9 GB
            # arrays at 738M edges.
            w = np.array(weights, dtype=np.float64, copy=True)
            # L0.5: HostStream degenerate-weight guards, matching DeviceEdgeSampler.
            # A non-finite/negative weight or a non-positive total must FAIL CLOSED,
            # not silently collapse every draw. Constant weights are uniform-equivalent.
            if not np.all(np.isfinite(w)):
                raise ValueError("weighted_edge_sampling: non-finite edge weights (S0).")
            if np.any(w < 0):
                raise ValueError("weighted_edge_sampling: negative edge weights (S0).")
            full_wmin, full_wmax = float(w.min()), float(w.max())
            for lo, hi in self._excluded_source_ranges:
                w[lo:hi] = 0.0
            total = float(w.sum())
            if not (total > 0):
                raise ValueError(f"weighted_edge_sampling: non-positive weight total {total} — "
                                 f"all-zero/degenerate weights; refuse to sample (S0).")
            if full_wmax == full_wmin:
                logging.info("weighted_edge_sampling: constant weights → uniform-equivalent (S0).")
            np.cumsum(w, out=w)
            w /= total
            self._cdf_h = w                           # f64 host, monotonic (0,1]
        # binary targets use a constant ones vector; probability mode gathers weights
        self._w_h = (np.asarray(weights, dtype=np.float32)
                     if positive_target_mode == "probability" else None)

        self._q = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._worker_err = None   # first worker exception, surfaced by __next__
        self._threads = []
        for wi in range(n_workers):
            t = threading.Thread(target=self._produce, args=(random_state + 1 + wi,),
                                 daemon=True)
            t.start()
            self._threads.append(t)
        # device-side RNG for negatives (matches DeviceEdgeSampler semantics)
        self._gen = torch.Generator(device=device)
        self._gen.manual_seed(int(random_state))

    def _draw_positive_indices(self, rng, count):
        """Draw exact retained-source edge indices without a materialized index."""
        count = int(count)
        out = np.empty(count, dtype=np.int64)
        filled = 0
        while filled < count:
            remaining = count - filled
            if self.weighted_edge_sampling:
                proposal = np.searchsorted(
                    self._cdf_h, rng.random(remaining), side="right")
                np.clip(proposal, 0, self.source_n_pos - 1, out=proposal)
            else:
                # A small oversample keeps the common cap-one case to one pass;
                # rejection is exact uniform conditioning on retained sources.
                keep_fraction = self.n_pos / self.source_n_pos
                proposal_n = max(remaining, int(np.ceil(
                    remaining / keep_fraction * 1.02)))
                proposal = rng.integers(0, self.source_n_pos, size=proposal_n)
            if self._retained_node_mask_h is not None:
                proposal = proposal[
                    self._retained_node_mask_h[self._src_h[proposal]]]
            take = min(remaining, len(proposal))
            if take:
                out[filled:filled + take] = proposal[:take]
                filled += take
        return out

    def _produce(self, seed):
        """Background: draw positive-edge node batches, pin, enqueue. Captures
        any exception into ``self._worker_err`` so ``__next__`` can re-raise it
        instead of hanging on a silently-dead worker pool."""
        import queue as _queue
        rng = np.random.default_rng(seed)
        m = self.num_pos
        try:
            while not self._stop.is_set():
                idx = self._draw_positive_indices(rng, m)
                ps = torch.from_numpy(self._src_h[idx].astype(np.int64))
                pd = torch.from_numpy(self._dst_h[idx].astype(np.int64))
                item = (ps.pin_memory(), pd.pin_memory())
                if self._w_h is not None:
                    pw = torch.from_numpy(self._w_h[idx]).pin_memory()
                    item = item + (pw,)
                # Retry the SAME drawn batch until enqueued (no-discard) or stop.
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=1.0)
                        break
                    except _queue.Full:
                        continue
        except BaseException as e:   # noqa: BLE001 — surface to the main thread
            if self._worker_err is None:
                self._worker_err = e

    def __len__(self):
        return int(np.ceil(self.n_pos / self.num_pos))

    def _sample_negatives(self, n):
        if self._retained_node_rows_t is not None:
            universe = len(self._retained_node_rows_t)
            src_pos = torch.randint(0, universe, (n,), generator=self._gen,
                                    device=self.device)
            offset = torch.randint(1, universe, (n,), generator=self._gen,
                                   device=self.device)
            dst_pos = (src_pos + offset) % universe
            return (
                self._retained_node_rows_t.index_select(0, src_pos).long(),
                self._retained_node_rows_t.index_select(0, dst_pos).long(),
            )
        neg_src = torch.randint(0, self.n_nodes, (n,), generator=self._gen,
                                device=self.device)
        offset = torch.randint(1, self.n_nodes, (n,), generator=self._gen,
                               device=self.device)
        neg_dst = (neg_src + offset) % self.n_nodes
        return neg_src, neg_dst

    def __iter__(self):
        self._batch_no = 0
        return self

    def __next__(self):
        import queue as _queue
        if self._batch_no >= len(self):
            raise StopIteration
        self._batch_no += 1
        # Hang-safe pull: bounded wait + worker-liveness check. Never blocks
        # forever if the producer pool dies mid-run (unattended multi-hour runs).
        while True:
            try:
                item = self._q.get(timeout=60)
                break
            except _queue.Empty:
                if self._worker_err is not None:
                    raise RuntimeError(
                        "HostStreamEdgeSampler producer died") from self._worker_err
                if not any(t.is_alive() for t in self._threads):
                    raise RuntimeError(
                        "HostStreamEdgeSampler: all producer threads dead, no batch in 60s")
                # workers alive but slow — keep waiting
        p_src = item[0].to(self.device, non_blocking=True)
        p_dst = item[1].to(self.device, non_blocking=True)
        if self.positive_target_mode == "binary":
            p_labels = torch.ones(p_src.shape[0], dtype=torch.float32, device=self.device)
        else:
            p_labels = item[2].to(self.device, non_blocking=True)
        neg_src, neg_dst = self._sample_negatives(self.num_neg)
        neg_labels = torch.zeros(self.num_neg, dtype=torch.float32, device=self.device)
        all_src = torch.cat([p_src, neg_src])
        all_dst = torch.cat([p_dst, neg_dst])
        targets = torch.cat([p_labels, neg_labels])
        src_feats = self.dataset.index_select(all_src)
        dst_feats = self.dataset.index_select(all_dst)
        return src_feats, dst_feats, targets

    def close(self):
        """Stop producer threads (call when training ends so daemons don't keep
        drawing-and-discarding batches during scoring/transform)."""
        self._stop.set()
        for t in getattr(self, "_threads", []):
            t.join(timeout=2.0)
