# Q8: container stability, and EVoC over centroids

**Why.** Hunt-lab found that e-means seeds move a third of the boundaries (ARI 0.54 on BL), while EVoC cores are stable (0.92) but cover only a third of the images. Stable cores over centroids could carry names.

## Seed stability at 4M references

Adjusted Rand index between three seeds over the 4M references, for the three seed pairs. Every seed refits its centroids.

| Method | OpenAlex 150 | OpenAlex 512 | MONET 150 | MONET 512 |
| --- | --- | --- | --- | --- |
| e-means | 0.58, 0.56, 0.59 | 0.53, 0.54, 0.56 | 0.61, 0.62, 0.65 | 0.69, 0.64, 0.66 |
| Leiden over 8,192 centroids | 0.47, 0.46, 0.48 | 0.47, 0.48, 0.46 | 0.60, 0.64, 0.61 | 0.61, 0.62, 0.61 |

- **e-means at 150 matches hunt-lab's BL number** (0.54). Two seeds disagree on about 40% of pairwise co-memberships.
- **Leiden over centroids, the method F4 found best at 150 to 512, is less stable on OpenAlex** (0.46 to 0.48), and as stable as e-means on MONET.
- **No method gives stable container identities.** Ids must be pinned to one seed and shipped, as hunt-lab already concluded.

## EVoC over centroids

**Setup.**
- EVoC 0.3.2, installed in this campaign's own env (hunt-lab's was not touched), with three seeds.
- Inputs: the 8,192 e-means centroids (seed 0) and the 262K layer centroids.
- EVoC takes no weights. So each centroid is repeated round(mass / median mass) times, at least 1 and at most 8, with a 1e-3 jitter so copies are not each other's only neighbors. A centroid's label is the majority over its copies.
- EVoC is not reproducible with a fixed `random_state` here: a rerun gave different counts at the coarse layers. The tables are from the second run, which added two measures.

**Over 8,192 centroids.** Three seeds per layer, and three seed pairs for ARI.

| Dataset | Layer | Clusters | Noise (share of reference mass) | ARI, all centroids | ARI, centroids core in both seeds | True 15 kept, noise to nearest core | Field purity, clustered / all |
| --- | ---: | --- | --- | --- | --- | ---: | --- |
| OpenAlex | 0 | 351, 365, 363 | 46–48% | 0.40–0.45 | **0.85–0.89** | 66.2 | 57.7 / 53.7 |
| | 1 | 87, 108, 116 | 41–44% | 0.46–0.48 | **0.83–0.90** | 72.7 | 54.9 / 50.4 |
| | 2 | 35, 20, 29 | 40–43% | 0.45–0.51 | 0.75–0.84 | 76.5 | 50.5 / 46.6 |
| | 3 | 15, 5, 11 | 37–48% | 0.35–0.50 | 0.51–0.80 | 81.9 | 44.5 / 42.3 |
| MONET | 0 | 505, 499, 495 | 37–39% | 0.41–0.42 | **0.88–0.89** | 83.1 | |
| | 1 | 255, 212, 197 | 32–36% | 0.39–0.44 | **0.86–0.88** | 85.4 | |
| | 2 | 108, 41, 38 | 34–40% | 0.27–0.42 | 0.60–0.80 | 87.3 | |
| | 3 | 46, 7, 10 | 36–45% | 0.20–0.35 | 0.33–0.74 | 89.2 | |

**Over the 262K centroids** (426,531 OpenAlex and 400,741 MONET points after repetition, 12 to 17 s per seed):
- the finest layers have 17K to 25K clusters, with 28% (OpenAlex) and 45% (MONET) of mass as noise;
- core ARI is 0.77 and 0.81;
- at the 100 to 300 cluster layers, noise is 47 to 61% of mass and core ARI 0.62 to 0.83.

**What it shows.**
- **EVoC cores over 8,192 centroids are stable, as hunt-lab found on images.** Centroids that both seeds call core agree at ARI 0.83 to 0.90 at the 100 to 500 cluster layers, against 0.46 to 0.48 for all centroids and 0.56 to 0.59 for e-means.
- **But about 35 to 48% of the reference mass is noise at every layer,** so cores cover just over half the collection (hunt-lab: a third).
- **Cores are purer.** On OpenAlex at about 100 clusters, references in cores have a field purity of 54.9%, against 51.3% for e-means at 150.
- **Giving noise to the nearest core keeps neighbors well.** 72.7% of each query's true 15 nearest share its container at about 100 clusters on OpenAlex, and 85.4% at about 200 on MONET. These are not at F4's counts, so compare with care: at 150, e-means keeps 63.6 (OpenAlex) and 81.9 (MONET), and Leiden over centroids 71.6 and 87.8.
- **The cluster count per layer is not stable.** Seeds give 87 to 116 clusters at OpenAlex layer 1 and 41 to 108 at MONET layer 2, and the coarse layers drift most.
- **For names.**
  - A naming layer could take EVoC cores over 8,192 centroids at the 100 to 500 cluster layers. Their identity survives a reseed, and they mark the parts of the map that are clearly something.
  - The noise half would go to its nearest core for containment, without a name.
  - Over the 262K centroids the cores are less stable and the noise larger at the same counts, so the coarser centroid set is the better base.

**Cost.**
- About 1 CPU-core hour: three EVoC seeds per centroid set per dataset (about 1 s at 8,192, 12 to 17 s at 262K), twice; ARIs; and the measures.
- GPU: 4 minutes for the extra e-means seeds and seed-2 Leiden.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/f/q8/{openalex,monet}/{ari,evoc}.json`.
- F4's extra seeds in `f/f4/<ds>/emeans-k{150,512}-s{1,2}.npz`, `emeans-k8192-s2.npz` and `leiden-centroid500-s2.npz`.
- Code: `experiments/ruler_20261109/q8.py`, with the `F4_Q8` switch in `f4.py`.
