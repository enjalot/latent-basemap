# M2 round two: address, coverage and decoder mathematics

October 30, 2026. This accompanies [the proposal](round2-proposal.md). These are derivations and synthetic constructions, not corpus results. The first-round transport/flow artifacts remain unchanged. Literature assumptions and exact primary sources are recorded in [round2-sources.md](round2-sources.md).

## 1. The finite compositional address

Let h(x) in R^m be a frozen, standardized learned feature, m=16. Each of L=3 codebooks E_l contains B=16 vectors in R^m. A codebook's entry zero is the exact zero vector; the other entries are learned. Define

    r_0 = h
    c_l = smallest-ID argmin_b ||r_(l-1) - E_l[b]||²
    q_l = sum_(j<=l) E_j[c_j]
    r_l = h - q_l
    p_l = (c_1,...,c_l).

There are at most B^l prefixes at level l, B^L full addresses and sum_l B^l=4,368 nonroot prefix nodes. These are upper bounds on labels, not counts of occupied, supported, independently trained or useful charts. A full address uses L log2 B=12 bits, packed into uint16 in the proposed implementation. A fixed address does not identify a unique record.

Since zero is a candidate at every stage,

    ||r_l||² = min_b ||r_(l-1)-E_l[b]||² <= ||r_(l-1)||².

This pointwise monotonicity concerns residual reconstruction only. Ordinary residual quantization without the zero candidate need not have it: for x=.1 and three identical books {-1,+1}, successive squared errors are .81, .01, .81. Reserving zero sacrifices one learned entry per book and still does not guarantee a useful prefix partition.

Greedy encoding does not minimize the final additive distortion over all B^L combinations. For x=2, books {0,3} and {0,2}, greedy chooses (3,0), squared error1, while (0,2) has error0. Beam search can revise earlier assignments and increases work; a final globally searched code need not preserve the separately encoded coarse prefix. This proposal deliberately serves the greedy code. It does not silently inherit Faiss's default beam search or optional least-squares refinement.

## 2. Prefix cells and an actual coverage condition

For a fixed prefix p_l, the stage-j condition against competitor b is

    ||h-q_(j-1)-E_j[c_j]||² <= ||h-q_(j-1)-E_j[b]||².

Here q_(j-1) is constant within this candidate prefix. Cancelling ||h||² leaves a halfspace. Therefore a specific greedy prefix cell is a convex polyhedron in h-space, up to the deterministic allocation of tied boundaries. It may be empty. Its preimage through the nonlinear map x->h and its image in a separately learned 2D overview need not be connected or spatially selective. A bounding rectangle in the overview is not the cell.

For the selected stage-j center a=c_j, define the gap and perpendicular boundary distance

    g_jb(h) = ||r_(j-1)-E_j[b]||² - ||r_(j-1)-E_j[a]||²
    gamma_j(h) = min_(b: E_j[b]!=E_j[a]) g_jb(h)/(2||E_j[b]-E_j[a]||)
    gamma_prefix(h,l) = min_(j<=l) gamma_j(h).

The empty minimum is infinity. Duplicate centers are resolved by smallest ID, not divided by zero. At a genuine tie gamma may be zero. If ||h'-h|| < gamma_prefix(h,l), then h' has the same prefix through level l. Proof is induction: stage1 remains on the same side of every bisector; its common selected vector subtracts from both points, preserving their difference; repeat. Strict inequality avoids a tie convention becoming a false robustness theorem. Float arithmetic needs its own qualification; this is a real-arithmetic result.

Let T_15(q) be the registered source-neighbor mass, including fractional source-boundary ties, normalized to total mass15. Let M_p be the selected named view and C(q,p) its fraction of that mass. Then

    C(q,p_l) >= (1/15) sum_i t_i(q) 1[||h_i-h_q|| < gamma_prefix(h_q,l)].

This is a sufficient bound, often weak, and uses source truth only for evaluation. It supplies no new serving lookup. A source-space Lipschitz bound ||h_i-h_q||<=L_h||x_i-x_q|| would imply membership for L_h rho<gamma, but no useful uniform L_h or source-neighbor radius is assumed here. Inherited learned-feature fidelity and margins are separate empirical conditions.

Active prefixes are selected once from training support and are ancestor-closed. For requested depth l, fallback is the deepest active prefix on the point's path at depth<=l. Therefore increasing requested depth can only keep the same view or replace it by a descendant: payload and C are nonincreasing per query, with a fixed reference population. This statement is about eligibility. Recovered map-neighbor mass R need not be monotone because coordinates change between views. Population growth can also change current-source targets and therefore C despite fixed memberships.

## 3. Rate, concentration and loaded records

For a fixed depth without fallback, let reference prefix probabilities be p_j and query prefix probabilities be a_j. With N independent reference records, expected loaded payload is

    E[load] = N sum_j a_j p_j.

When the query and reference distributions agree this is N sum_j p_j²=N 2^(-H_2(p)), where H_2 is collision/Renyi-2 entropy. Thus effective window count is 1/sum p_j², not 2^(Shannon entropy) or B^l. The query-weighted law generalizes to fallback by using probabilities of selecting each supported node and that node's full descendant reference mass. No independence between nested prefix levels is required for that generalized sum. Actual p95/p99/max loads still require measurement; a mean formula does not bound them tightly.

Example: 1,024 codes, one with mass .1 and each other with .9/1023. Shannon entropy is9.4677 bits, collision entropy6.5339 bits, effective count92.663. At one million references expected payload is10,791.79, versus976.56 for a uniform1024-way partition. High Shannon entropy and small average reconstruction error do not establish small, source-coherent windows. Query/reference distribution shift replaces sum p² by a dot p and can make the query-weighted load worse.

Even perfect balance has a resolution limit: nominal level3 has about244 training rows per leaf at A1M, but24,414 references per leaf at100M. Level2's nominal loads are3,906 and390,625. Token reuse does not increase either chart resolution or its distinct supervised population. Actual active-prefix fallback usually makes those loads larger.

Successive-refinement rate-distortion theory asks whether coarse and fine reconstructions can attain their respective rate-distortion optima at no excess total rate. Equitz and Cover's finite-alphabet condition involves compatible optimal test channels forming X -> reconstruction_fine -> reconstruction_coarse. Their Gaussian squared-error example is an asymptotic source-coding result. It is not a theorem that greedy finite codebooks of learned neural features have that property, and its distortion objective is not source-neighbor eligibility or displayed recovery. The analogy motivates ordered prefixes; it does not certify them.

## 4. Distortion does not imply neighbor coverage

Put probability1-delta on the two exactly reconstructed centers {-1,+1}; put the remaining tiny mass near the nearest-center boundary zero. The population mean squared reconstruction error can be at most approximately delta. A heldout query at -epsilon can have all its source15 reference neighbors at epsilon*(1+j/100), j=0,...,14. They all route to the opposite center, giving C=0. Taking delta->0 makes average distortion arbitrarily small while preserving this query's failure. The fixture uses delta=1e-8, epsilon=1e-6 and obtains mean distortion9.99998e-9 and C=0.

This refutes a universal implication from global average distortion to every-query source coverage. It does not predict aggregate failure on a particular corpus, and the extreme heldout/reference configuration is explicit. A distortion-risk theorem would need additional distribution, density, metric-alignment and margin assumptions. Balanced occupancies alone do not supply them.

The display also needs continuous input. If a decoder sees only the full discrete code, all M records sharing that code receive the same coordinate. If all15 true neighbors lie among those M eligible records, fractional map-boundary tie scoring at B<=M yields R=B/M. For M=244 and B=15, R=6.1475%. Fetching the entire tied block must not increase B. This is why the proposed head retains h and y0; it is not evidence that those retained features can distinguish all records.

## 5. The decoder and the limits of sharing

For dimension d in {2,3}, let y0=f0_d(x), normalized overview yhat=(y0-mu_y)/sigma, and t_l be a three-dimensional level one-hot. For prefix p_l concatenate three eight-dimensional learned token embeddings, replacing unselected suffix slots with exact zeros:

    e(p_l) = [V_1[c_1],...,V_l[c_l], 0,...,0] in R^24.
    y_p(x) = y0(x) + sigma D_theta([yhat,h,e(p_l),t_l]),
    D_theta: R^(d+43) -> R^128 -> R^128 -> R^d,

with SiLU and a zero-initialized final affine layer. At initialization every view equals y0. Different levels have distinct level bits even if learned token vectors happen to coincide. Head parameters are22,658+384=23,042 for2D and22,915+384=23,299 for3D.

For fixed named p, on differentiable encoder regions,

    J_(y_p,x) = J_(y0,x) + sigma [D_h J_(h,x) + D_yhat J_(y0,x)/sigma].

The address is fixed, so it contributes no derivative in this expression. The point-selected default view changes at code boundaries; its jump can be sigma(D(...,e_p,t)-D(...,e_p',t')). There is no general continuity or Lipschitz guarantee for the selector. The displayed Jacobian has rank at most d. Neither quantization nor a shared nonlinear decoder supplies an inverse from2D/3D to768D, and no likelihood change-of-variables is used.

A linear decoder of additive code context would severely restrict interactions. For a two-code two-stage scalar target

    target = [[+1,-1],[-1,+1]],

every additive representation a_i+b_j has mixed difference0, while the target's mixed difference is4. Its best equally weighted additive fit has MSE1. The nonlinear concatenation-based decoder can represent interactions and is not ruled out by this example. Nevertheless, finite shared capacity and sparse combination support remain real constraints: B^L possible combinations do not give B^L independent functions.

Token sharing pools gradients over every prefix using a token. Schematically

    grad_(V_j[b]) L = sum_(p: p_j=b) grad_(e_j(p)) L_p.

Compatible contexts can share statistical strength; incompatible contexts can cancel or interfere. The atomic-table control removes this tying while retaining exactly the same decoder core and initialized context vectors. Missing suffix slots remain fixed zero in both models. Its maximum2D stored count is22,658+4,368*24=127,490, of which2,304 are fixed suffix zeros; trainable count is125,186. Active lookup stays24 numbers. A packed variable-length table can omit those zeros, with its indexing cost stated. This is a storage/optimization intervention, not a theorem that either model is easier to train.

The continuous control takes [yhat,h,t_l], dimension d+19, through140->140->d. It has23,102 parameters in2D and23,383 in3D. Since the address is a deterministic function of h, the conditional head receives no new input information in the information-theoretic sense. The conditional model supplies an explicit discontinuous partition and a discrete parameter-sharing prior that a smooth finite network must approximate. That inductive and computational difference is the claimed mechanism.

Zero final weights give identity coordinates but initially zero gradients to earlier layers and token embeddings. Output-layer gradients can begin learning when pairs are noncollapsed; at exact pair collisions, the squared-distance derivative and clamped UMAP kernel can leave no separating gradient. If both h and y0 coincide, a deterministic head cannot distinguish the points. No jitter, per-record ID embedding or batch-dependent collision breaker is hidden here.

## 6. A useful larger variant, and a vacuous one

Coarse-conditioned residual books replace E_2[b],E_3[b] by E_2[c_1,b],E_3[c_1,b]. Stage1 is identical to the minimal model and fixed. They require (B+2B²)m=8,448 values; the third book is still shared across all second-stage choices within a coarse cell. A fully unshared residual tree requires (B+B²+B³)m=69,888. All three methods compare B centers at each of three stages, once the relevant parent index is known. Their resident state and amount of sharing differ markedly despite comparable active nearest-center arithmetic.

The zero-candidate monotonicity, nested prefixes and margin induction still hold for these conditional books because the preceding prefix fixes which book is used. Their suffix symbol meanings are context-dependent; equal numeric c_2 values in different coarse cells need not mean similar residuals. The decoder needs interactions to interpret them.

An orthogonal rotation is not a useful additional expressive parameter for this full-dimensional residual quantizer: ||Rh-RE||=||h-E||, and rotating every full-dimensional book simply reparameterizes it. Optimized product quantization benefits from a rotation because it imposes separate coordinate-subspace codebooks. Importing OPQ's rotation without those restrictions would confuse an optimization change with an enlarged model family. No such rotation arm is funded.

## 7. Synthetic receipt and practical scope

[round2_checks.py](round2_checks.py) uses only standard-library scalar arithmetic,32 synthetic2D records and tiny hand-built books. It checks residual monotonicity with zero, strict-margin stability, order independence, the counterexamples above, payload entropy and parameter counts. [round2-check-results.json](round2-check-results.json) records the results and memory: one thread,256MiB address-space cap, peak about20MiB. This is neither a model implementation nor GPU/CPU parity qualification. Canonical inference must still test singleton, padded batch, reordered batch, mixed batch, reload and staged insertion on future permitted inputs. Near-tie code assignments need exact comparison policy and margin reporting, not an unsupported promise of cross-device bit identity.
