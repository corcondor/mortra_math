# V11 — Algebraic future opportunity and bounded value learning

Continuation of V8 (317/317 intrinsic teacher replays), V9 shared rank-drop and the local V10 CPU bundle (96-task, 3-seed equal-proposal benchmark: GRPO-like 2797.33, width-two teacher 2786.33). This is MORTRA research, not a competition submission.

## Theorem 1: exact simultaneous rank-one downdate count

For two nonzero slices M=A B^T and N=C D^T over GF(2), choose full-column-rank factorizations. Define U=col(M) intersect col(N), V=row(M) intersect row(N), with dimensions p,q. Write u=U x, v=V y in bases of the intersections. For each slice, pull the coordinate pairing of its rank factorization back to U,V; denote the resulting p-by-q matrices P,Q. A common rank-one downdate uv^T reduces both ranks by exactly one iff x^T P y=x^T Q y=1.

Proof: rank(M+uv^T)=r-1 implies u and v belong to the column and row spaces of M (the sum of the smaller column space and span(u) must have dimension r, and similarly for rows). Write u=A a,v=B b. Full rank of A,B gives rank(I+a b^T), equal to r-1 iff b^T a=1; otherwise I+a b^T is invertible. The pullback gives the claimed condition. The same argument applies to N.

For any p-by-q matrix H, sum over all x,y of (-1)^(x^T H y) equals 2^(p+q-rank(H)): sum first over y, which vanishes unless x is in the left kernel. Expanding the product of the two indicators (1-(-1)^pairing)/2 proves

W(M,N) = [2^(p+q) - 2^(p+q-rank(P)) - 2^(p+q-rank(Q)) + 2^(p+q-rank(P+Q))]/4.

This counts ordered vector pairs, with no zero vectors satisfying the equations. Over GF(2) each such pair is a distinct nonzero rank-one matrix. The count is coordinate invariant. For m slices use their common intersections and the analogous formula
2^(-m) sum_{J subset [m]} (-1)^|J| 2^(p+q-rank(sum_{j in J} P_j)).
The m-slice formula is a mathematical extension, not yet implemented. Pair counts are not additive savings: shared witnesses may overlap and the added XOR slice can affect the net reduction. Current implementation enumerates small factor spans to construct the intersections and is not a polynomial-time intersection implementation.

## Theorem 2: optimal basis cost for a two-dimensional factor subspace

Let active factors be u,v,u+v, with matrix slices A,B,C (absent slice = 0). The restricted tensor equals u tensor (A+C) + v tensor (B+C). The three nonzero dual functionals give A+C, B+C, A+B. Any two distinct nonzero functionals form a dual basis; rank factorization gives the exact minimum cost among representations on a two-vector basis of this subspace. Thus the gain relative to grouped rank cost is rank(A)+rank(B)+rank(C) minus the two smallest of rank(A+C), rank(B+C), rank(A+B). Gain can be negative; do not force a worsening move. This is not a lower bound on unrestricted tensor rank.

## V11 learning design

Use the current and successor slice opportunity statistics: axis regroup gain, sum/max of exact pair witness counts, number of positive-witness pairs, maximum/sum of positive two-space gains, and number of zero-gain two-spaces. Aggregate min/mean/max across the three modes; the rank-based statistics are invariant under invertible transformations of a fixed certificate and mode permutations. This does not imply full generator trajectory equivariance. Use post-state statistics and changes as features, plus immediate rank gain, action type, size and depth.

Train a CPU gradient-boosted value model on training dimensions 4–7. Labels are the additional savings of two bounded greedy future expansions from a legal successor, not optimal value. Evaluation uses new seed 202612041109, dimensions 8–10, 96 tasks, two held-out family types. Same V10 proposal generator, exactly 4 expansions x 24 raw slots per case; STOP/restart uses remaining budget. Predict future gain rather than running successor rollouts at test time. Priority score is current rank minus 0.8 times predicted nonnegative future gain (zero weight at final expansion). Compare greedy, width-two teacher, analytic width-two, learned single path and learned width-two. The feature scans are extra algebraic work, not included in raw slots; record time and feature work, do not claim equal total compute or wall time.

In finite horizon, shaping r'=r+Phi(s',t+1)-Phi(s,t) with terminal potential zero telescopes, preserving the total rank-savings objective up to the fixed initial term. This is a suggested later Halo reward design, not a GPU result. Current regression is not GRPO.

## CPU theory checks

1200 randomly generated nonzero slice pairs (dimensions 2–6), 5261 explicit rank predicates over the intersection vector pairs, and 1200 independent two-space formula comparisons against V10 subspace recomposition: zero mismatches. These finite tests supplement the derivations, not a Lean proof. All evaluation certificates will be verified and compiled to V7-style circuits in the local experiment. No GPU/API/Halo-native training, no external competition submission.

References: [V8 audit](https://github.com/corcondor/mortra_math/tree/main/theory_v8), [V9 research](https://github.com/corcondor/mortra_math/tree/research/mortra-v9-rank-drop-20261203), [Moosbauer & Poole, Flip Graphs with Symmetry](https://arxiv.org/abs/2502.04514), [Ng, Harada & Russell, Policy Invariance Under Reward Transformations](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf). The count derivation here is not asserted to be globally novel.
