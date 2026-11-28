# Gate G11: Part L report

Written 2026-11-19 about 4:40 AM Eastern. Part L ran 2026-11-17 7:13 PM to 2026-11-19 4:26 AM Eastern, including a GPU driver crash on November 18. The recovery plan is `guides/plan-recovery-20261118.md`. Pages: `part-l-l1-learning.md`, `part-l-l2-learning.md`, `part-l-l3-learning.md`. GPU ledger: `gsv:/data2/latent-basemap-research/ruler-20261109/l/gpu-ledger.md`.

## In one paragraph

No new top for the chain passes L1. The working build's N6 network stays, and the best trade is a 25-minute network trained on the 2^15 centroids (`net-c100`), which equals the working chain to 2,000 neighbors. The frozen network-free recipe was run on three fresh spaces. On two of them it equals the network-topped chain to 400 neighbors, with at least 95.9 at 15 on all three. It passes on jina30m and fails fineweb-jina at 2,000 (−2.8). The far range is the network's again. Places at the 150 level are named and tested: 78 to 83% membership against a 49 to 51% floor. They are more compact on the map than containers, and they are exported for hunt-lab.

## L1: the top level (details in `part-l-l1-learning.md`)

Yardstick, 4M uniform samples, at k scaled to the same share of the collection (15 / 100 / 400 / 2,000 / 10,000):

| Sample | Working build | Network | Fresh 3D UMAP of the sample |
| --- | --- | --- | --- |
| OpenAlex 4M | 91.2 / 86.2 / 73.4 / 45.0 / 24.6 | 47.2 / 46.9 / 45.4 / 40.9 / 28.7 | 33.1 / 31.2 / 28.3 / 22.8 / 16.0 |
| MiniLM 4M | 94.9 / 87.7 / 76.1 / 55.8 / 30.3 | 36.1 / 36.3 / 36.3 / 35.5 / 32.4 | 24.6 / 23.7 / 22.8 / 20.9 / 17.9 |
| MiniLM 8M | 97.3 / 89.2 / 76.7 / 56.6 / 30.9 | 37.3 / 37.5 / 37.0 / 36.1 / 33.1 | 31.1 / 30.9 / 29.9 / 27.5 / 23.3 |
| MONET 4M | 99.0 / 96.5 / 91.3 / 81.4 / 64.6 | 78.5 / 77.2 / 77.1 / 75.9 / 71.4 | 68.1 / 67.6 / 65.9 / 61.3 / 52.1 |
| MONET 8M | not run (recovery decision D1: it was on the GPU when the driver faulted) | | |

**Named top: none.** No top reaches the network alone at 10,000 neighbors (MiniLM 35.9, MONET 71.2) or recovers half the share-at-1% loss (lines 21.1 and 37.0 on the strict share).

**Best trade: `net-c100`.**
- Against the working chain: 97.4 / 89.0 / 76.6 / 57.4 / 33.2 on MiniLM (working 97.5 / 88.9 / 76.6 / 57.6 / 33.6), and 99.4 / 97.0 / 91.5 / 81.6 / 63.4 on MONET (working 99.4 / 97.2 / 91.4 / 81.7 / 64.7).
- Cost: 1,514 and 1,756 GPU-seconds, against 2.9 h for N6.

**Best network-free top: cuML UMAP of the centroids.** It equals the chain to 400 neighbors and costs 1.1 and 4.8 points at 10,000.

**How far each map sits from the yardstick:** every chain top is above a fresh 3D UMAP at every depth. Only the network matches or beats the working build at 10,000.

## L2: the recipe on fresh spaces (details in `part-l-l2-learning.md`)

| Space | Rows | Recipe 15 / 100 / 400 / 2,000 / 10,000 | Network chain | Shares 0.1% / 1%, B15 | Build (per M rows) | Pass |
| --- | ---: | --- | --- | --- | --- | --- |
| fineweb-jina (jina v5 nano, 768) | 25.9M | 99.1 / 94.0 / 82.3 / 54.4 / 31.4 | 99.0 / 93.9 / 82.3 / 57.1 / 35.2 | 20.8 / 23.4, 17.2 | 36 min (84 s) | **fail** at 2,000 (−2.79 ± 0.42) |
| jina30m (23 language sets, 768) | 30.0M | 98.9 / 91.2 / 76.6 / 49.9 / 27.6 | 98.9 / 91.1 / 76.3 / 50.8 / 29.8 | 17.5 / 22.8, 19.0 | 76 min (152 s) | **pass** (worst −0.89 at 2,000) |
| wiki-minilm (MiniLM, 384) | 42.0M | 95.9 / 85.6 / 66.6 / 43.4 / 22.7 | not run (plan) | 13.3 / 18.9, 13.4 | 58 min (82 s) | **pass** (at least 90 at 15) |
| LAION CLIP | | not run (not in the lane) | | | | |

- **Where fineweb-jina breaks:** the top (UMAP against network at 2^15). Everything else is shared.
- **Per language on jina30m:** 95.7 to 99.6 at 15.
- **Network reference cost:** about 3.6 GPU-hours per space (6M-row exact graph plus T2's fit).

## L3: places and names (details in `part-l-l3-learning.md`)

**Coverage:** 54.7 / 57.4 / 67.8% of MiniLM / OpenAlex / MONET rows sit in places at 150, and 47.2 / 49.0 / 57.3% at 2,048.

**Compactness:** the hull of a place's densest 30% has purity 82 / 85 / 91%, against 64 / 70 / 85% for Leiden containers, and almost no rows inside three or more of these hulls. Whole memberships are not convex, for places or containers.

**Names (150 level only):**
- Membership accuracy is 77.6% (MiniLM) and 82.8% (OpenAlex), against floors of 50.7 and 48.9%.
- A second name from other passages is as good (76.3, 82.8).
- OpenAlex word overlap with the majority subfield is 41.3% and with the field 11.9%. This is a crude word check and should be read as a floor.
- MONET has 128 contact sheets and no names.

**Export:** `l/l3/<space>/places.json` for all three spaces. The 2,048-level places are exported without names.

## L4 queue

Not run: Q21, Q22, Q23, Q24, Q25. Recovery decision D3 skipped the queue under the GPU ceiling. Q23 also needs a twitter space of at least 50M rows, and the catalogue shows 2M.

## Ceilings

- **GPU:** 24.12 of 30 stage-hours, failures and stops included (L1 about 11, L2 11.65, L3 names 0.20, the rest naming attempts lost to the crash). With the 3.68 h the GPU sat hung after the driver fault, 27.80.
- **CPU:** not ledgered. From step wall times, roughly 100 to 130 core-hours of the 200: 23 full placements of 10 to 25 minutes on 12 processes, plus passages, shapes and levels.
- **Storage:** 76 GiB new under `l/` (L1 18, L2 58, L3 0.3) of 150.
- **Free disk now:** `/` 76 GiB, `/data` 469 GiB (floor 400), `/data2` 540 GiB (floor 300).

## Incidents in Part L

1. **2026-11-18 5:20 AM, NVIDIA driver fault.** A cuML MONET 8M fit started on a nearly full card, and the GPU stayed hung for 3 h 40 min until a manual reboot. Fix: the GPU wait fails closed (latent-basemap `ad45b58`), then counts the caller's own memory (`652a756`).
2. **6:05 PM, jina30m search at 480 MiB free.** The lane was stopped under the stop rule. Fix: torch is capped at 26 GiB per process in every lease holder, and `knn` uploads its matrix once (`51943f8`). Proven on a probe under the lease before relaunch.
3. **During the run, other sessions:**
   - Their CPU jobs (load average 21) slowed one network fit by about 20% for 30 minutes.
   - `recall-api` was restarted by someone else at about 12:05 AM Eastern and holds 512 MiB of GPU memory.

## Decisions for the owner

1. **The top of the chain.** Keep N6 on the working builds (no rebuild), or adopt `net-c100` as a cheaper equal top for new builds. Nothing in L1 argues for a rebuild.
2. **The recipe as a method.** Write it up as network-free to 400 neighbors, shown on jina30m (pass), fineweb-jina (pass to 400, fail at 2,000) and wiki-minilm. Or first run one more frozen arm with `net-c100` as the top on the fresh spaces, which is the obvious fix for the far range (about 0.5 GPU-hours per space).
3. **Places and names to hunt-lab.** The 150-level places are ready as they are. Naming the 2,048 level costs about 2 GPU-hours.
4. **Still open:** publishing, the remaining storage cleanup, the note on Part F's four OpenAlex rows, the L4 queue (Q25 especially), LAION, recipe seeds (Q24), and the MONET 8M yardstick.
