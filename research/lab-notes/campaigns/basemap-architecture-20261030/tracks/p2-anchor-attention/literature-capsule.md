# Literature capsule: numerical feature embeddings

Verified against the original conference paper on 2026-10-30 at 05:15 UTC. Prepared for later knowledge-base integration; this is documentation, not a new experiment.

**Paper:** *On Embeddings for Numerical Features in Tabular Deep Learning*  
**Authors:** Yury Gorishniy, Ivan Rubachev, Artem Babenko  
**Year and venue:** 2022, *Advances in Neural Information Processing Systems 35*, NeurIPS 2022, Main Conference Track.  
**Primary sources:** [Official proceedings record](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html); [original conference PDF](https://papers.neurips.cc/paper_files/paper/2022/file/9e9f0ffc3d836836ca96cbf8fe14b105-Paper-Conference.pdf).

## Paper evidence — 182-word summary

The paper studies how numerical table columns should be represented before a neural backbone mixes them. Each scalar receives its own embedding function, with parameters separate across features. MLPs concatenate these vectors; Transformers consume them as feature tokens. The authors develop piecewise linear encodings whose bins come from empirical quantiles or supervised decision trees, and periodic encodings that concatenate sine and cosine functions with trainable frequencies. Learned linear layers and activations can follow either construction.

Experiments cover eleven public classification and regression datasets, with a benchmark deliberately biased toward problems favorable to gradient boosted trees. The results show that suitable numerical embeddings improve MLP, ResNet, and Transformer backbones. MLP variants equipped with these embeddings can perform comparably to attention models. The periodic results also show that adding learned processing after the periodic mapping improves on using that mapping alone. The paper therefore supports treating feature representation as a substantive modeling choice when comparing backbones. It does not establish universal superiority of one embedding scheme: the authors qualify comparisons between supervised and quantile bins, and acknowledge efficiency costs in comparisons with boosted trees. [Primary paper, §§3–4](https://papers.neurips.cc/paper_files/paper/2022/file/9e9f0ffc3d836836ca96cbf8fe14b105-Paper-Conference.pdf).

Verification anchors: independent embeddings §3.1; piecewise formula Eq. 1; trainable periodic formula Eq. 2; results Tables 3–6.

## Proposed basemap transfer and limits — our inference

For P2, this supports giving attention and non-attention controls the same full source-feature interface before interpreting a performance difference as an attention benefit. Our proposed injective token bank, attention before the 32D code, and chart access to retained source information are basemap hypotheses, not methods or findings from this paper. Dense embedding axes also lack the stable column meanings assumed by tabular feature engineering; arbitrary rotations can change a feature-wise inductive bias while preserving source distances. The proposed transfer therefore requires matched MLP/gating controls, explicit basis assumptions, and neighborhood-geometry evaluation. This paper supplies no evidence that our token bank improves source-neighbor retrieval, that attention is necessary, or that chart queries provide useful navigation.

Related frozen research: [P2 round-two proposal](round2-proposal.md) and [primary-source reading record](round2-sources.md). Their frozen contents are unchanged.

