# G3: a wider network (MiniLM, width 4096)

**Why.** The MiniLM network is flat at about 40% of the true top 0.1% at every neighborhood size. Adding training rows lifted it by 1 to 2 points (T2). Width was the untested lever.

**Setup.**
- T2's MiniLM recipe on T2's 6M training rows and T2's exact 15-NN fuzzy graph (read in place): 3D, seed 42, 650,874 updates, the same rank policy. Only `hidden_dim` changes, from 2048 (N6) to 4096. The constructor is otherwise identical to N6's; its differences from F5's are T2's own (the 6M graph, 8 epochs).
- **The fit:** 10.0 GPU-hours, peak 19.0 GB allocated. The model is saved, as is every population row's position (8.4 minutes on the GPU).
- **Scored as the network alone,** and as the top of J1's named chain (c21-18-15, in place of N6's positions of the 2^15 centroids), with J1's measures.
- **Code and outputs:** `gsv:~/code/latent-basemap/experiments/ruler_20261109/j3.py` (`g3fit`, `netpos`). Model in `gsv:/data2/latent-basemap-research/ruler-20261109/j/t2/minilm/fits/minilm-n6000000-w4096-d3-s42/`; positions in `j/minilm/net-g3/`; maps `network@net=g3` and `c21-18-15@net=g3`.

## Result

Wider score (top 0.1%, outside queries):

| Map | 15 | 100 | 400 | 2,000 | 10,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| network N6 (2048) | 41.3 | 41.0 | 40.5 | 39.2 | 35.9 |
| **network G3 (4096)** | **42.5** | **42.2** | **41.7** | **40.2** | **36.3** |
| c21-18-15, top from N6 | 97.5 | 88.9 | 76.6 | 57.6 | 33.6 |
| c21-18-15, top from G3 | 97.5 | 88.9 | 76.5 | 57.5 | 33.4 |

Table:

| Map | Top 0.1% | B15 | B2000 | R0.1% | R1% |
| --- | ---: | ---: | ---: | ---: | ---: |
| network N6 | 39.8 | 0.3 | 13.2 | 61.0 | 78.2 |
| network G3 | 41.0 | 0.3 | 14.7 | 61.8 | 78.5 |
| c21-18-15, N6 top | 97.5 | 10.0 | 45.2 | 64.0 | 75.4 |
| c21-18-15, G3 top | 97.5 | 9.9 | 45.1 | 64.0 | 75.8 |

Separation, share of a query's 400 nearest map rows in its own ~2,048 container: N6 35.8, G3 37.9 (the true share is 53.6). Under the chain: 50.5 with the N6 top, 50.6 with the G3 top.

- **Doubling the width adds about 1 point at every k.** It adds 1.5 to B2000, 0.3 to R1%, and 2 points of separation. The network stays as flat across k as before.
- **Under the chain, the wider network makes no difference** (within 0.2 at every k, 0.4 on R1%). Once the network places only 32,768 centroids, G2 shows that even a UMAP layout of them does as well out to 2,000 neighbors.
- **Width is not a lever worth 10 GPU-hours.** It is about as weak as adding training rows (T2: 1 to 2 points). The network's flat 40% on MiniLM is not something more capacity removes. What moves the far range is the chain: J1 lifts 2,000 neighbors from 38 to 58 at no GPU cost.

## Resources

- **GPU:** 10.2 hours (the fit 10.0, positions 0.14).
- **CPU:** about 8 core-hours (one chain placement, two wider scores, tables, separation).
- **Storage:** 3.4 GiB (model 0.2, positions 1.2, the chain layer 1.2, caches 0.8).
