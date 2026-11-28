# R0179 NUMAP checkpoint-guard diagnosis: projection is batch-conditioned

**Date:** 2026-08-03  
**Machine:** GSV  
**Round:** `gsv:/home/enjalot/code/latent-labs/basemap-100m/round-0179-2026-08-03.md`  
**Result:** `gsv:/home/enjalot/code/latent-labs/basemap-100m/result-0179-2026-08-03.md`  
**Review:** `gsv:/home/enjalot/code/latent-labs/basemap-100m/review-0179-2026-08-03.md`

## Conclusion

R0179 correctly failed and must not release the NUMAP baseline capability, but
the observed `0.6743810176849365` guard failure is not checkpoint-byte or
serialization corruption. The fitted dill checkpoint reproduces the saved
20,000-query transform exactly when replayed with the same full query batch.
The discrepancy appears only when the first 256 rows are transformed as a
separate batch.

The unmodified `grease-embeddings==0.1.5` transform standardizes each feature
using the mean and standard deviation of the rows supplied to that individual
transform call. Consequently, a row's NUMAP location depends on the other
query rows projected alongside it. That is incompatible with the stable,
pointwise out-of-sample map R0179 intended to measure.

## Bound evidence

- Fitted checkpoint:
  `gsv:/data/latent-basemap/runs/round-0179/queue-attempt-3/artifacts/numap-200k/reference/numap-model.dill`,
  SHA-256
  `919a562b99a5756f6b961e2545a8a194865ed8f7be09c16186be979557c05a10`.
- Saved query coordinates:
  `gsv:/data/latent-basemap/runs/round-0179/queue-attempt-3/artifacts/numap-200k/reference/numap-query-coordinates.npy`,
  SHA-256
  `cf6e7ef296223b21023836e766a0f27866414cd3c8cade3b926c273ea27ea2fb`.
- Original held-query matrix:
  `gsv:/data/latent-basemap/runs/round-0179/queue-attempt-3/artifacts/numap-200k/held-query-embeddings.npy`,
  SHA-256
  `d246c3ec10cb2ab9e7a9812b9a1bd8f2fcb690eea7c5349a51e9d74e2aab02ad`.
- Private environment:
  `gsv:/data/latent-basemap/toolchains/numap-v0.2.3-py312-r0179`, with
  `numap==0.2.3`, `grease-embeddings==0.1.5`, and PyTorch
  `2.11.0+cu128`.

The diagnostic loaded the preserved checkpoint twice, restored the original
held-query bytes for each call, set PyTorch fp32 matmul precision to `high` as
the executed adapter did, and compared:

| comparison | maximum absolute difference |
| --- | ---: |
| saved 20,000-query coordinates vs reloaded full 20,000-query transform | `0.0` |
| saved first 256 rows vs reloaded 256-row-only transform | `0.6743810176849365` |
| reloaded full-batch first 256 rows vs reloaded 256-row-only transform | `0.6743810176849365` |

All compared coordinates were finite. The exact zero under the same full-batch
replay rules out checkpoint serialization drift as the explanation for the
registered guard failure.

## Mechanism

The package path is:

```text
NUMAP.transform(X)
  -> GrEASE.transform(X)
  -> normalize_data(X)
```

In the bound GrEASE source,
`gsv:/data/latent-basemap/toolchains/numap-v0.2.3-py312-r0179/lib/python3.12/site-packages/grease/_utils.py`,
`normalize_data` computes column means and standard deviations from the rows in
the current call and standardizes `X` in place. The original R0179 query
coordinates were produced by transforming all 20,000 queries together. The
reload guard deliberately transformed `Q[:256]`, which changes those
statistics and therefore the coordinates.

The pre-issuance smoke did not expose this because it had only 32 query rows;
`probe_rows = min(256, len(Q))` made the original and reload calls use the same
32-row batch. The smoke proved only same-batch serialization on that toy.

## Attempt accounting

1. Queue preparation first failed on a missing `N_QUERIES` import before a
   queue manifest existed; no GPU work occurred and the partial preparation
   directory is preserved.
2. `queue-attempt-2` failed before package training when Matplotlib populated
   a cache inside the required-empty reference directory: `15.790595390` GPU
   wall seconds charged by the GPU-declared node.
3. `queue-attempt-3` completed GrEASE and all 31,250 PUMAP updates, then failed
   the registered subset-reload guard: `208.439389236` GPU wall seconds.

The two terminal attempts sum to the reviewed
`224.229984626 s = 0.06228611 GPU-h`. The preparation failure adds zero GPU
time.

## Research implication

The accepted failed verdict and empty capability list remain correct. The
stronger lesson is that this exact unmodified GrEASE/NUMAP configuration is not
a stable pointwise OOS projector. A held-out FFR or recall number would depend
on projection batch composition, so bypassing or weakening the guard would
have produced misleading baseline evidence.

Do not retry R0179 and do not pursue a serialization-only repair. If NUMAP is
revisited, use a new preregistered treatment that explicitly defines and
persists fixed normalization statistics (or otherwise supplies a pointwise
projection transform), then tests identical rows across multiple batch sizes
and batch compositions before fitting the 200k cell. Any such wrapper or
package change is new science, not a correction to the unmodified R0179
treatment.
