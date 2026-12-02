# V7 — certified joint primal/dual moving-frame synthesis

## Scope and provenance
MORTRA-Math studies learning to discover verified optimization programs. This experiment connects the public real-circuit-derived GF(4096) tensor from GVQCC PR #620, commit `436e90528fa12c7bc86eccbe5b0201429904b1d1`, `research/q36c_27stage_quotient/quotient_audit.py`. The 42 mask values and reduction polynomial 0x1053 are taken from that source; the output masks are independently reconstructed by binary linear algebra. All code here is an independently implemented scheduler. The pinned GVQCC reference reports the normalized 42-mask tensor shared by 567 extracted multipliers; this is not an independent verification of all 567 placements. No full upstream repository, Kaggle submission, third-party weights or credentials are imported. GVQCC full-circuit paid, HMR semantics, routing, and native KickMix/Lean are not evaluated here. We do not claim a reduction of the existing physical implementation, nor of 42 CCX. This is a Halo research benchmark on a standalone, independently synthesized 36-wire bilinear accumulator.

## Mathematical structure
For a certificate T=sum_i a_i⊗b_i⊗c_i, execute the permutation (x,y,z)→(x,y,z⊕T(x,y)). At term i, the two input frame rows represent a_i,b_i and the relevant column of the inverse output frame represents c_i. Apply a single CCX to the corresponding wires. A row/dual-column shear changes one basis vector by XOR with another. In the input frame it is CX(other,pivot), in the output frame it is CX(pivot,other). After all terms restore every frame to identity. This proves exact equivalence for arbitrary accumulator z, without measurement or phases.

For single-pivot frames, let w(a)=wt(a)-1. Changing masks a→b with the same allowed pivot costs wt(a⊕b); changing pivot by resetting to identity costs w(a)+w(b). Dynamic programming finds minimum CX in this restricted class for fixed term order in O(r n), separately per mode. Joint order is selected by nearest-neighbor/2-opt on relaxed transition costs, then exact DP refinement. The broader GL(n,2) moving-frame method retains all previously modified basis vectors: if v gives the coordinates of the next mask and v_p=1, replace basis vector p with that mask in wt(v)-1 CX. The coordinate of each future mask changes by v⊕e_p iff its p-coordinate was 1. Gaussian elimination restores identity at the end. Randomized greedy scheduling and pivot lookahead explore these trajectories; no claim of global optimality.

## Measured CPU results
- Source certificate: independent per-term synthesis 1196 CX / depth 495 → fixed-order DP 670 CX → nearest-neighbor + DP 514 CX → joint shear 486 CX / depth 242 → moving frames 431 CX / depth 156 (64 restarts) → extended 424 CX / depth 160 (1024 restarts). All variants use 42 CCX, 36 wires, zero scratch wires, no measurement. The 431 and 424 schedules trade depth against CX. Depth assumes all-to-all connectivity and parallel gates on disjoint wires.
- Source tensor plus 12 random invertible input/output basis variants (same tensor orbit): 16276 → 7544 → 6422 aggregate CX, 546 CCX throughout. All 832 moving-frame trials and initial/final schedules symbolically verified (1482624 bilinear coefficient checks), plus explicit checks of input restoration and arbitrary accumulator z. The 64-restart portfolio costs more search than the single-pivot comparison. It is not an equal-budget statistical test or independent-family generalization claim.
- Independent bit-parallel C++ test checks all 2^24 input pairs for both selected schedules, with mixed nonzero initial z and input restoration; zero mismatches. The symbolic verifier covers all z exactly. No GPU or LLM learning result in V7.
- Identical scheduler on nine algebraic decomposition variants: physical seed 42 CCX / 431 CX, finite-field tower 42 / 433 or 453 CX, Karatsuba 54 / 378 CX. Keeping nonlinear cost first avoids a misleading CX-only improvement. See portfolio.json for complete counts.

## Post-training environment
`policy_env.py` accepts arbitrary term permutations and per-mode pivot sequences (each action is [term_index, pivot_x, pivot_y, pivot_z]). A verified deterministic compiler checks the evolving coordinates and returns exact CX including frame restoration. This is a generative program space, not finite pre-listed macro selection. Fixed-rank reward is 1+(fixed_CX-CX)/max(1,fixed_CX,CX), invalid=-1. For a variable-rank circuit use lexicographic correctness, CCX, width and CX; avoid treating CX as paid. Teacher search is a bounded upper bound, not a global oracle. The 96 training instances (dimensions 4–8) and 24 fresh QCC-derived evaluation instances (dimension 12, same GF12 tensor orbit) have 120 exactly replayed teacher programs. Fixed moving-frame policy versus 16-trial teacher: train 9788→9275 CX; test 12276→11832 CX. The test family was used for algorithm development, so use a further independently frozen holdout for a final model claim. No trained model has yet been evaluated on this task.

## References
- GVQCC source: https://github.com/corcondor/gvqcc/blob/436e90528fa12c7bc86eccbe5b0201429904b1d1/research/q36c_27stage_quotient/quotient_audit.py
- Matthew Amy, Parsiad Azimzadeh, Michele Mosca, *On the CNOT-complexity of CNOT-PHASE circuits*, https://arxiv.org/abs/1712.01859 (parity networks and CNOT minimization; our accumulator objective differs).
- Joan Boyar, Philip Matthews, René Peralta, *On the Shortest Linear Straight-Line Program for Computing Linear Forms*, https://doi.org/10.1007/978-3-540-85238-4_13 (linear circuit complexity; our reversible-frame constraints differ).
- Manuel Kauers, Jakob Moosbauer, *Flip Graphs for Matrix Multiplication*, https://arxiv.org/abs/2212.01175 (earlier rank-search stage; V7 instead optimizes a fixed decomposition's reversible synthesis).

## Reproduce (CPU)
From repository root:
```
python theory_v7/parity_walk.py --restarts 24 --cases 12
python theory_v7/moving_frame.py
python theory_v7/extended.py
python theory_v7/verify_exhaustive.py qcc_moving_schedule.json
python theory_v7/verify_exhaustive.py qcc_extended_schedule.json
python theory_v7/portfolio.py
python theory_v7/policy_env.py
```
Requires Python 3.10+ and g++ for independent exhaustive check. Dependencies are existing theory_v3/v4/v6 modules. Training JSONL is reproducibly generated, not a trained adapter.
