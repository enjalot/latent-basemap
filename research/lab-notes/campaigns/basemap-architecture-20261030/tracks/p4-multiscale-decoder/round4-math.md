# P4 R4 mathematics: frozen occupancy allocation

This is an original derivation for [the proposed sparse-field card](round4-proposal.md), not a theorem about basemap quality. The allocation is computed once from registered training inputs, before fitting, and remains immutable at serving. There is no adaptive process over arrivals.

## 1. What is allocated

The frozen parent supplies P(x)∈R³ and H(x)∈R⁷⁶⁸. Its fixed coordinate-only tree gives chart c(x)∈{0,…,15}. Let t∈R¹⁵³⁶ standardize [H(x),x]; let Q∈R¹⁶ˣ¹⁵³⁶ and chart moments be frozen. The address is

`u_c(t)=(2/pi)*atan((Qt-mu_c)/sigma_c)`.

Eight pairs of u address two-dimensional grids with vertex counts n=(8,16,32,64,128) per axis. For a fixed chart/plane/level, let α_v(u) be its globally defined bilinear hat basis. At any point at most four α values are positive, all are nonnegative, and their sum is one. A frozen binary mask b_v selects the available fine vertices. The two-channel field is

`g_l(u)=sum_v alpha_lv(u) b_lv theta_lv`, with θ_lv∈R².

Unselected entries are exactly zero, not unknown or hashed into another slot. Coarse n=8 and 16 are complete. The fine-level allocations per chart/plane are:

| Arm | n=32 | n=64 | n=128 | Fine vertices total |
|---|---:|---:|---:|---:|
| A, occupied-region allocation | 512 | 1,536 | 3,072 | 5,120 |
| U, complete uniform grids | 1,024 | 4,096 | 0 | 5,120 |

Thus both have `16*8*2*(64+256+5120)=1,392,640` trainable field scalars. U is a complete uniform multiresolution field, not a randomly perforated weak control. The comparison changes both within-level placement and the division of coefficients across resolutions; it is **an allocation package**, not an isolated estimate of occupancy selection holding each level's quota fixed.

For each plane form six features `[g_8[2],g_16[2],g_32[2]+g_64[2]+g_128[2]]`. Concatenating eight planes produces g∈R⁴⁸. U uses g_128=0. Summing the fine features avoids giving U a permanently zero block of decoder input weights. It does introduce cross-scale redundancy: U can add a globally bilinear function to its complete n=32 grid and subtract the same function from n=64 without changing the fine feature. There is no unique attribution to a scale. This is related to multilevel feature summation in NGLOD, but neither its signed-distance target nor its physical octree assumptions transfer. [Primary NGLOD Equation 2](https://arxiv.org/html/2101.10994v1).

## 2. Why squared interpolation occupancy is a defensible proxy—and only a proxy

For a group with training rows I_c, define

`s_v=sum_(i in I_c) alpha_v(u_i)^2`,
`n_v=sum_(i in I_c) 1[alpha_v(u_i)>0]`.

These use each of the registered A1M rows once, not positive degree, event multiplicity, labels, output error or unseen references. They are different statistics. A selects the K largest s_v within each fine chart/plane/level group; the fixed quotas above prevent a populous chart from taking another chart's entire budget. They do not protect rare regions inside a chart.

Consider a deliberately restrictive auxiliary model: an unknown scalar fine target is `f(u)=sum_v alpha_v(u) Z_v`, with independent, zero-mean coefficients satisfying `E[Z_v²]=tau²`. Assume selected coefficients are recovered exactly and omitted coefficients are set to zero. Conditional on the observed training addresses,

```
E_Z sum_i |f(u_i)-f_selected(u_i)|²
    = tau² sum_(v not selected) sum_i alpha_v(u_i)²
    = tau² sum_(v not selected) s_v.
```

Cross terms vanish because of the independent zero-mean prior. Exchanging a selected lower-score vertex with an unselected higher-score vertex cannot increase this proxy error. Hence top-K is optimal **within each specified quota under this prior**. With independent coefficients across levels/channels the same argument extends to their sum. It does not establish that A beats U, whose level quotas differ, nor that this prior describes learned semantic features.

Real coefficients can be correlated, nonzero-mean, nonuniform in variance or determined by graph targets. Then omitted error includes terms `alpha_v alpha_w E[Z_v Z_w]`; marginal squared occupancy is insufficient. Pair recovery also depends on decoder Jacobians, competing source neighbors and display margins. No version of the argument optimizes retrieval, rare-region fidelity or the actual pair loss. Estimating target-aware importance would require a different paid producer or fit; none is smuggled into this card.

Within a single plane, two populations supported on opposite diagonals can have identical one-dimensional axis marginals but different s_v. A separable quantile warp therefore receives the same marginal evidence in both cases, while the two-dimensional allocation producer can distinguish their occupied quadrants. This motivates the extra plane statistic but proves no benefit for the actual source task. Across different planes, the missing-combination obstruction below remains.

**Constructive rare-region failure.** Take two mutually exclusive basis locations with training masses .9 and .1, one available coefficient, and deterministic target values (0,1). Occupancy selects the frequent location, leaving squared error .1. Allocating the same coefficient to the rare location gives zero error. Under an equal-variance random-coefficient prior, the first selection instead minimizes expected error. The distinction is target information, not a contradiction. A high-gradient rare relation can likewise matter more than many already-correct common examples, without that being measurable from density alone.

## 3. Give the dense and uniform controls the allocation information

All three arms receive the same immutable A allocation. For each fine chart/plane/level form four continuous mask moments. If the grid vertex has physical address coordinates r_v=(r_vx,r_vy), define

```
m0(u)  = sum_v alpha_v(u) b_v
mx(u)  = sum_v alpha_v(u) b_v r_vx
my(u)  = sum_v alpha_v(u) b_v r_vy
mxy(u) = sum_v alpha_v(u) b_v r_vx r_vy.
```

There are 8 planes*3 fine levels*4 moments=96 channels. No fitted θ enters them. Because |r_vx|,|r_vy|≤1, `0<=m0<=1` and each other absolute moment is at most m0 in exact arithmetic.

These moments retain the weighted selected-corner information locally. For a cell with distinct x0,x1 and y0,y1, let w_ab=α_ab b_ab and let x_other,y_other be the opposite corner coordinates. Then

`w_ab = (mxy - x_other*my - y_other*mx + x_other*y_other*m0) / ((x_a-x_other)*(y_b-y_other))`.

Thus the four moments determine all four weighted mask bits for the known cell, including zero-weight boundary corners. This is an information statement, not a claim the dense MLP implements that inverse stably: its denominator is the cell area and can amplify numerical error. The control receives the computed moments and u; the common producer itself has access to the identical frozen registry. The candidate has no extra support labels, anchors or hidden occupancy score array at serving. Learned field values remain its architectural state, as dense weights remain D's.

The moments are continuous because each is interpolation of one globally fixed nodal array b_v times a fixed vertex monomial. Emitting four corner-ordered bits instead would generally jump when the containing cell changes; these moments avoid that particular defect. All charts nevertheless have independent frames, so no sibling continuity is claimed.

## 4. Exact sparse addressing and continuity

For each fine group store a bit vector over n² canonical vertices, ordered v=i+n*j. Pack bits into uint64 words. Store exclusive population-count prefixes as uint16, including a terminal count; a group's largest K is 3,072. For vertex v=64w+r,

```
present = (bits[w] >> r) & 1
rank(v) = prefix[w] + popcount(bits[w] & ((1<<r)-1))
value(v) = theta[offset+rank(v)] if present else [0,0].
```

The r=0 mask is zero; no shift by 64 is used. Prefix terminal values must equal the registered quotas. For two selected vertices v<w, rank(w)>rank(v), proving that allocated vertices never share a learned slot. The lookup does not hash. A hash used only for deterministic score ties has no collision-induced weight sharing; a final canonical vertex-ID tie-break resolves equal hash values.

There are 2,752,512 fine candidate vertices. Their bitmaps occupy344,064 bytes; uint16 prefixes occupy86,784 bytes; 385 uint32 group offsets occupy1,540 bytes. Total432,388 bytes excludes headers/alignment. A paged chart needs26,928 bitmap/prefix bytes plus 25 offsets=27,028 bytes. These are real costs even when learned coefficient counts match U.

Sparse evaluation equals dense expansion with zeros at omitted vertices. As the same vertex value is used from either adjacent cell, every finite released g_l and mask-moment field is C0. Their derivatives can jump at grid edges. Composition with continuous parent/preprocessing and leaky decoder stays continuous within one fixed chart; the chart router itself is discrete. An omitted region still has the coarse fields and full t path, but there is no approximation or arrival-fidelity guarantee.

For a fine channel, `|sum_l g_l(u)| <= sum_l max_v |b_lv theta_lv|`. Inside cells, a coordinate-slope bound is the sum over levels of `(n_l-1)/2` times the maximum corresponding zero-expanded nodal edge difference. This is finite-release arithmetic, not a training-independent constant. Bounded addresses, bounded mask moments and sparse storage do not bound learned coefficients, t or output.

## 5. What changes in optimization

Let J_pk(t)=∂Y/∂g_fine,p,k be a three-vector for the actual shared dense head. For an allocated fine coefficient,

`∂Y(t)/∂theta_(c,p,l,v,k) = J_pk(t) alpha_lv(u_c(t)) b_cplv`.

The field-only instantaneous tangent kernel between two examples in the same chart is

`K_field(t,t') = sum_(p,l,v,k) b_cplv alpha_lv(u) alpha_lv(u') J_pk(t) J_pk(t')^T`.

For different charts this coefficient contribution is zero; the shared decoder still couples charts. A changes which localized basis products occur and at what resolution. It does not learn R3's shared cross-chart basis. The fine-level summation makes their updates use a common head Jacobian; correlated or conflicting signals can remain. Dense AdamW updates every allocated value, so sparse pointwise reads do not imply sparse optimizer work.

All fine coefficients start at zero while their incoming head weights are generally nonzero. Hence A/U initial functions can agree exactly, but their table derivatives need not be zero. A zero feature value is not itself a zero derivative with respect to its coefficient. Saturated/dead downstream Jacobians, exact display collisions and negative-loss conditioning remain possible; the same leaky architecture, finite checks and gradient/collision observations apply. There is no auxiliary activation or occupancy loss.

## 6. Four limitations that must remain distinct

1. **Hash collision:** different integer addresses share a parameter. For two colliding scalar targets +1 and−1, their equally weighted squared loss is θ²+1 and cannot vanish through that scalar slot. Other levels or the full head may distinguish them. This card avoids lookup collisions, but not the next three limits. Instant-NGP deliberately shares colliding entries and relies on multiresolution/head behavior; that is a different budget mechanism. [Primary Equation4 and collision discussion](https://arxiv.org/html/2201.05989v2).
2. **Projection aliasing:** within a chart, Qt=Qt' implies identical u and identical sparse-field/mask features regardless of grid resolution. The full t bypass can distinguish the examples. Q's ambient nullity is 1,520, but the [H(x),x] support has intrinsic dimension at most768 where defined and may be finite/injective under Q. No count of actually lost semantic dimensions follows from ambient nullity.
3. **Missing joint support:** training combinations (a,b)=(-.5,-.5),(.5,.5) can touch every marginal vertex later queried at (.5,-.5). Even with all those vertices allocated, maps .4a and .4b agree on training and differ by .4 at that unseen combination. Repetition can make marginal scores arbitrarily large without supplying that relation. A source graph only helps where its actual endpoints/relations supply information; no new graph is assumed.
4. **Density or target shift:** a rare/unseen projected region can lack fine slots; immutable serving cannot allocate more. Conversely, a frequently visited vertex may need little correction. Sparse fields provide a fixed function everywhere but not a guarantee over future populations. Interpolation is not an antialias theorem for arbitrary embedding functions.

Finally, all head weights on g can become zero, or g can contribute only a within-chart translation. Good whole-package recovery then need not establish useful field geometry. Even A>U only supports the specified allocation/optimization package, and A≈U≈D does not validate adaptive fields. The R3 attribution repair remains binding.
