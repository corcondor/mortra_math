# V12 — GVQCC-derived quotient bridge and exact multi-slice actions

Based on V11 b438fa326a5122009eeaf48ff6ebcec9bca5ff14 and GVQCC #620 head 436e90528fa12c7bc86eccbe5b0201429904b1d1. Research only, no Halo/Kaggle submission.

## Exact simultaneous rank-drop counts
For m slices M_j=A_j B_j^T, full-column-rank factors, intersect their column spaces and row spaces, with bases U,V. The pulled-back pairing P_j satisfies rank(M_j+uv^T)=rank(M_j)-1 iff u=Ux,v=Vy and x^T P_j y=1 (V11). For fixed x, these are linear equations A(x)y=1. If consistent they contribute 2^(q-rank A(x)); otherwise zero. Sum over nonzero x, optionally transpose to enumerate the smaller space. This agrees with V11's 2^m-term character sum. The code still enumerates small factor spans to construct intersections; no claim of polynomial total complexity. 1500 cases with 2–6 slices, 109545 direct vector-pair checks, 5789 affine systems, zero disagreements. Six identical 4x4 identity slices have 120 witnesses.

## Maximal extraction theorem
For fixed nonzero rank-one X, D={u: rank(M_u+X)=rank(M_u)-1}. For S subset D, replace the slices in S by M_u+X and add X at w=xor(S) if w is nonzero. Tensor identity follows by bilinearity. The grouped cost is C0-|S|+delta(S). delta=0 if w=0; +1 if w in S (the rank drop is reversed); otherwise rank(M_w+X)-rank(M_w) in {-1,0,1}, treating an absent slice as zero. For S=D, delta is nonnegative. If xor(D)=0, any proper S saves at most |S|+1<=|D|. Otherwise |D\S|>=2 gives C(S)>=C0-|D|+1>=C(D). If exactly one e is omitted, delta(S)=-1 would require w=e, implying xor(D)=0, contradiction. Thus C(D)<=C(S) for all S. This is only immediate grouped rank cost for fixed X; tied subsets may have different future potential. 3844 maximal-set tests, 12426 subset cost comparisons, zero violations.

## Quotient bridge (GVQCC #620)
Let f(a) encode the upper triangle of aa^T. An independent dictionary B=(f(a_i)) spans the output slices of the fixed multiplication tensor. For distinct new masks in the same nonzero quotient coset, differences d_j=f(b_j)+f(b_0) lie in span(B), with coordinates D_j. Adding those k masks introduces one quotient direction. Coefficients g_new must XOR to zero to cancel it. The original coefficients at removed old positions must match linear combinations of the k-1 difference coordinates. We test simultaneous consistency and refit all output coefficients; dependent dictionaries are rejected. Enumerate k and k+1 removals from supported positions, plus zero-residual exchanges. This is a restricted move space, not exhaustive tensor-rank search.

The real #620 42 masks and polynomial 0x1053 are pinned. Output masks independently reconstructed from all field multiplication coefficients. BFS: 32 expanded nodes, 1306 distinct states; CX-priority: 64 expanded nodes, 2688 distinct states, max discovered path depth 14. Best neutral move replaces [731,1488,1803] by [888,1431,1775]. Verified moving-frame cost 42 CCX / 432 CX -> 42 CCX / 388 CX, 36 wires. All newly discovered states compiled and independently ANF checked for arbitrary accumulator. No rank-41 candidate. Equal synthesis restart counts (256 randomized + deterministic) keep best 432 vs 388, but quotient selection has extra search cost; randomized means 487.234 vs 488.840, so not an average scheduling improvement. V7 424 CX used a different scheduling portfolio. No full DQI or physical paid claim.

## MORTRA learning direction
Legal state-relative action = quotient coset ID in current dictionary, inserted mask indices, removed dictionary indices; verification refits coefficients, and visited canonical dictionary set suppresses cycles. This is a proposed action encoding, not a trained policy. Use exact terminal rank first, then width and reversible CX. Neutral edges are meaningful when the compiled cost or future value changes. Future evaluation should freeze independent tensor families and compare total wall time, candidate checks, and best-prefix rank/CX under matched budgets. GVQCC #621 measurement lifetime, #623 continuants, #625 weighted Strassen and adaptive codec, #632 conditional cost, and #633 rolling action motivate future boundary/measurement-aware states; those physical semantics are not implemented in this V12.

## Reproduce
Python 3.10+; from theory_v12:
```
python multislice.py
python quotient_bridge.py --nodes 32
python quotient_bridge.py --nodes 64 --priority cx --out quotient_cx_results.json
python paired_synthesis.py
```
The local CPU bundle uses the full copied V11 env.py; this checkout imports its V11 GitHub counterpart, with comments/imports adjusted. The checkout itself has not been rerun in CI. results.json records local receipts. No GPU/API/Halo-native learning, Lean or KickMix run. No claim of mathematical priority.

References: [GVQCC #620](https://github.com/corcondor/gvqcc/pull/620), [#621](https://github.com/corcondor/gvqcc/pull/621), [#623](https://github.com/corcondor/gvqcc/pull/623), [#625](https://github.com/corcondor/gvqcc/pull/625), [#632](https://github.com/corcondor/gvqcc/pull/632), [#633](https://github.com/corcondor/gvqcc/pull/633), [V11](https://github.com/corcondor/mortra_math/blob/b438fa326a5122009eeaf48ff6ebcec9bca5ff14/theory_v11/README.md).
