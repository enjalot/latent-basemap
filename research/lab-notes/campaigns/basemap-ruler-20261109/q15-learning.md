# Q15: more training rows on MONET (N2 against N6)

**Why.** T2 found that more training rows make a better frame on OpenAlex and MiniLM (N6 beats N2). Q12, the MONET test, was skipped. H2's 6M MONET training rows make the third space possible.

**Setup.**
- **N2:** T2's recipe (width 2048, 3D, seed 42, 650,874 updates) on the first 2M of H2's 6M training rows. Graph and fit took 3.3 GPU-h.
- **N6:** H2's network. **UC:** the existing `UC_W2048_D3` MONET network.
- **Cell:** T3's MONET cell at 4M references on R1's instrument: E3's 262K centroids, exact references, d50 queries, `micro_source10` at each network's centroid positions. Each network is scored alone and under the layer. Single seed per network; Q11 found three N2 seeds within 0.6 points on MiniLM.
- Code: `gsv:~/code/latent-basemap/experiments/ruler_20261109/q15.py`. Outputs: `gsv:/data2/latent-basemap-research/ruler-20261109/h/q15/report.json`. Model: `gsv:/data2/latent-basemap-research/ruler-20261109/h/h2/monet/fits/monet-n2000000-w2048-d3-s42/model-u650874.pt`.

## Result

| Map | Top 0.1% | B15 | B2000 | R0.1% | R1% | In leaves > 300 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| N2 network | 75.5 | 6.3 | 78.3 | 83.3 | 90.7 | 91% |
| N6 network | 77.3 | 6.7 | 80.6 | 85.7 | 91.5 | 93% |
| UC network | 76.6 | 6.5 | 79.8 | 84.7 | 90.9 | 93% |
| N2 layer | 92.8 | 17.6 | 73.9 | 80.1 | 89.1 | 69% |
| N6 layer | 93.0 | 17.6 | 74.5 | 80.9 | 89.7 | 58% |
| UC layer | 93.4 | 17.5 | 74.6 | 80.8 | 89.6 | 60% |

Paired differences (95% intervals):

| Pair | Top 0.1% | B15 | B2000 | R0.1% | R1% |
| --- | --- | --- | --- | --- | --- |
| N6 − N2, network | **+1.8** (+1.1, +2.5) | +0.4 | +2.3 | **+2.5** (+2.0, +3.0) | +0.8 |
| N6 − N2, layer | +0.3 (−0.1, +0.6) | 0.0 | +0.6 | +0.8 (+0.5, +1.2) | +0.6 |
| N6 − UC, network | +0.6 (0.0, +1.3) | +0.3 | +0.8 | +1.0 | +0.6 |
| N6 − UC, layer | −0.4 (−0.7, −0.1) | +0.1 | 0.0 | 0.0 | +0.1 |

- **More rows make a better frame on MONET too.** On the network alone, N6 beats N2 by 1.8 points of top 0.1% and 2.5 of R0.1%. That is three times Q11's seed spread, and in line with T2 (+2.3 OpenAlex, +1.3 MiniLM).
- **Under the layer the gain shrinks to under 1 point.** The centroids carry the local scores, so the frame matters most for broad scores (R0.1% +0.8).
- N6 is level with UC under the layer (−0.4 top 0.1%, 0.0 R0.1%), and slightly better on the network alone.
