# D01 · Mathematical consolidation

## Conditional risk

Let Y be binary, F the information available at the anchor, eta=Pr(Y=1|F),
and p=(p_1,...,p_K) the F-measurable expert forecasts. For an F-measurable q,

E[(Y-q)^2|F] = eta(1-eta) + (q-eta)^2.

Proof: Y^2=Y, so expansion gives eta-2q eta+q^2; complete the square.
The first term is irreducible for this particular information set, not
necessarily for richer legitimately available information. The second is
squared probability estimation error, not a causal decomposition.

For w>=0 and sum(w)=1, q=p^T w belongs to [l,u], with l=min(p), u=max(p).
Every point of this interval is feasible by combining two extremal
experts. If l=u, all convex weights give the same probability. Therefore

q* = clip(eta,l,u),
R* = eta(1-eta) + distance(eta,[l,u])^2.

When l<u, extremal weights (u-q*)/(u-l) and (q*-l)/(u-l) attain q*.
The result requires the unknown eta. An expanded envelope reduces
restriction error only when it brings the projection closer to eta.

## Distinct information sets

| Comparator | Information | Meaning |
|---|---|---|
| Observation hindsight oracle | Realized Y per anchor | clip(Y,l,u); minimum realized convex loss |
| Session hindsight expert oracle | All realized labels of session | Minimum session Brier among experts |
| Session hindsight simplex optimum | All realized labels of session | Conceptual constant-session simplex optimum; no new fit in D01 |
| Conditional theoretical optimum | Unknown eta given F | Projection of eta; not a deployable benchmark |
| Historical best expert | Eligible historical labels | Expert selected before evaluation |
| Learned static C01 | Eligible historical labels | Fixed vector per outer fold/horizon |
| Causal adaptive gate | Historical fit and contemporaneous F | Anchor-dependent convex weights without future labels |

The two session oracles differ: the simplex contains all expert vertices.
Neither is an estimate of prospectively attainable gain. In general
E[min_q (Y-q)^2|F] <= min_q E[(Y-q)^2|F]; the minimizer on the left
depends on realized Y. Interchanging expectation and minimization is
invalid in general. The hindsight opportunity can be large even when
eta is known exactly and no further conditional improvement is possible.

## Weight identifiability

At one anchor, the equalities 1^T w=1 and p^T w=q impose at most two
independent constraints. For nonconstant p and an interior solution the
affine fiber has dimension K-2 (six for eight experts); boundary faces
may reduce this dimension. If all expert forecasts coincide, the fiber
is the entire simplex. Therefore identifying the aggregated probability
does not identify the weights.

For a common weight across n anchors and an orthonormal contrast
matrix H with H^T 1=0, write w-w'=Hv. Mean squared forecast change is
v^T H^T P^T P H v/n. Small eigenvalues allow large changes in weights
with little predictive change. Exact zero directions produce
nonidentifiability where both solutions are simplex-feasible. Centered
spectra diagnose variation, while uncentered tangent spectra diagnose
the full predictive mapping. Full rank alone does not imply good
conditioning or stable estimation.

C03's zero-sum Helmert coordinates remove the common-shift invariance
of logits, not the nonidentifiability of weights from a scalar mixture.
With zero slopes, finite logits represent every strictly positive
simplex vector via log(w)-mean(log(w)); boundary weights are limits.
C01 directly minimizes Brier on the closed simplex. C03 adds
(lambda/2)||A||^2+(0.0001/2)||b-b_ref||^2, with b_ref obtained after
mixing historical simplex weights with 5% uniform mass. Consequently
the regularized constant gate is not necessarily the exact C01 solution,
even for interior weights. The softmax coefficient objective is
nonconvex; gradient certification is numerical stationarity, not a
global optimality certificate.

## Exact loss decomposition

Let s=p_static and d=p_DAME-s. Expanding (s-y+d)^2 gives

(p_DAME-y)^2-(s-y)^2 = 2(s-y)d + d^2.

The quadratic term has a **plus sign**; the minus sign in the requested
draft identity is a typographical error. The cross term is -2(y-s)d.
A negative mean cross term indicates realized alignment with the static
residual; it must outweigh the nonnegative squared change cost for
observed Brier improvement. The same identity holds under any common
weighting (anchor, session, horizon macro). Conditionally on F, replace
y by eta; if s=eta, the conditional risk change is exactly d^2.
The retrospective cross term is not automatically a causal effect.
The identity is not an MCC decomposition. Aggregate Brier differences
cannot identify the two terms separately: paired probabilities are required.
