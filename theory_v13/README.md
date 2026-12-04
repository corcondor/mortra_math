# V13 — Composition of algebraic primitives and learned future value

Research only. Parent: V12 d3e723026c0d296382097b3d04a43bd186613f67. Inspired by the algebraic decompositions in GVQCC [#620](https://github.com/corcondor/gvqcc/pull/620), [#623](https://github.com/corcondor/gvqcc/pull/623), [#625](https://github.com/corcondor/gvqcc/pull/625), and V7's reversible frames. The benchmark is synthetic multi-block bilinear accumulation; it is not an extracted full DQI circuit or a competition submission.

## Exact algebra

For each 2-by-2 product AB, any P,Q,R in GL(2,F2) yield A'=PAQ^-1, B'=QBR^-1, and AB=P^-1 A'B'R. Apply the 8-product classical and 7-product Strassen recipes to A',B' and map the outputs back. Deduplicate the 432 transformations to 63 distinct recipes (27 classical, 36 Strassen). Check the 4x4x4 tensor for every transform. Input and output maps may identify, mix, or delete coordinates. Products with identical ordered input masks (a,b) can be fused by XOR of their output masks; discard the resulting zero mask. Each generated state is checked against a direct classical matrix-product coefficient oracle. Recipe indices are state-relative block choices, not precomputed whole solutions.

Let z_k be the XOR of all output masks for product key k=(a,b). Then grouped cost is C=sum_k [z_k != 0]. Two independent block changes give output-mask increments d1,d2. Their interaction
eta=C12-C1-C2+C0 equals sum over keys in supp(d1) intersect supp(d2) of
[z_k xor d1_k xor d2_k != 0]-[z_k xor d1_k != 0]-[z_k xor d2_k != 0]+[z_k != 0].
Outside the intersection the summand vanishes. Each summand lies between -2 and 2, proving |eta| <= 2 |intersection|. This exact identity explains why single-block improvement cannot characterize joint changes. Checked on 3840 two-change cases (353 negative, 328 positive, zero mismatches). A four-block witness generated with seed 202612041701 has cost 10, all 248 single-neighbors checked, but two changes individually cost 12 and jointly cost 8 (eta=-6). This is a restricted local minimum, not a global rank lower bound.

## Learning and proposal indexing

HistGradientBoostingRegressor trained on 3072 action/next-state features from 96 independent training tensors (dimensions 6–8, 3–5 blocks). Predict additional improvement under two further greedy rounds. Use score C - 0.8 max(0,prediction); preserve best verified certificate even when exploring neutral or worsening states. All policies receive 24 raw proposal slots x 6 rounds, counting repeated/skipped proposals. All local recipes are precomputed for every policy. The single-full, walk and twice-budget greedy controls were added after the first experiment; no model refit. First 96-test split (dimensions 9–11, two held-out generator families) gave mean costs 2434 greedy, 2426 beam, 2418 learned from 2968. Twice-budget greedy gives 2357. This is not equal wall time.

V13b uses postings from a product key or a whole product-support signature to possible local recipes. Prefer single moves sharing a key with another current block and joint moves sharing a key or signature between the two changed blocks; retain random proposals. Test on a new 96-case split, no exact tensor overlap with either earlier split, reusing the trained model without refit. Initial 2980; random learned 2407.67; guided greedy 2319.33; guided beam 2316.33; guided learned 2307.33; twice-budget random greedy 2336. Guided learned beats guided greedy by 12 products on average but takes ~1.55 vs ~0.70 seconds search time per 96-case seed; twice-budget random greedy ~1.41 seconds. Preprocessing is reported separately and local cache effects may influence timing. No equal-wall-time superiority claimed.

## Reversible synthesis

20 representative GF(4) circuits and 4 GF(4096) lifted circuits passed independent symbolic ANF checks. Lift the four-block local-minimum witness using the original #620 rank-42 kernel or V12's exchanged rank-42 dictionary. Fixed 216 wires; no HMR. Before/after original: 420/4318 -> 336/3050 CCX/CX. Before/after V12: 420/4485 -> 336/3001. Four full coefficient comparisons (1,492,992 binary coefficients) and independent ANF checks. No full DQI paid reduction, no Lean/KickMix native run, no official evaluation, no GPU/API/LLM training, no external submission.

## Reproduce

Python 3.13.5, numpy 2.3.5, scikit-learn 1.8.0. From theory_v13, run:

    python search.py
    python diagnostics.py
    python guided.py
    python lift.py

Scripts generate training/test rows, value.pkl, verified circuits, receipts and per-case results. Do not load untrusted pickle files. The GitHub env wrapper uses the pinned V11 implementation of compile_frames and verify_circuit (local run used the V12 copy). This checkout has not been run by GitHub CI. results.json is the compact measurement receipt; full local logs and generated artifacts are in the separately delivered ZIP.
