# M1 round-1 numerical clarification

The independent closure review recommends evaluating the hard-label BCE with the revised inverse-logit convention as

`loss = softplus((2*y - 1)*t)`, where `t=log(1.9328)+.7905*log(s+1e-8)` and `y in {0,1}`.

This is algebraically identical to `softplus(t)-(1-y)*t`, but avoids subtracting nearly equal terms for negative-label tails. Use stable softplus directly on the signed logit in the future native implementation. The stated objective, event weights and derivative `.7905*(y-q)/(s+1e-8)` are unchanged. The original and revised frozen artifacts remain untouched; their CPU fixtures used the explicitly recorded earlier expression and are not silently relabeled as native-kernel qualification.

Native tensor/backward/device parity, canonical batch behavior and measured whole-roster cost admission remain open prerequisites. This note records the closure implementation correction; it authorizes no execution.
