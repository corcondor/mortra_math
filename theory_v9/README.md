# V9 — intrinsic shared rank-one extraction and sequential policy

## Scope
This is the continuation of V8 (`e611f29146a41473812bbab634d11bccd9ec33fb`). The V6 GRPO policy was valid on 90/96 tasks but never beat its bounded subspace-search teacher; 210/306 legal steps did not change rank. V9 changes the mathematical move space, not just the network size. It does not yet train a new LLM. No full GVQCC circuit, paid expectation, official Halo score or global tensor-rank record is claimed.

## Exact move
For a fixed mode write T = sum_u u ⊗ M_u over GF(2). If X = a b^T is a rank-one matrix, then for any set S of distinct existing factors,

T = sum_(u outside S) u ⊗ M_u + sum_(u in S) u ⊗ (M_u + X) + (XOR_(u in S) u) ⊗ X.

A factorization M=A B^T with full-column-rank A,B gives rank(M+a b^T)=rank(M)-1 if a=A p, b=B q and q^T p=1. Indeed the middle factor I+p q^T has kernel span(p) when q^T p=1. For k affected slices the rank-one cost decreases by at least k-1 (or k if XOR(S)=0). Existing output factor collisions may improve it further. This is not a claim that the criterion is the only possible general tensor move. The implementation samples common column/row-space witnesses and checks the rank drop explicitly before applying the identity. Every accepted move strictly lowers cost; STOP is always legal. Search caps are not correctness assumptions.

The fixed intrinsic chart takes the first independent factors of each mode in the supplied ordered certificate, extends to a basis if needed, then runs all transformations in these coordinates. For the tested full-spanning certificates, an invertible basis change applied to the ordered certificate yields an identical normalized state and identical deterministic trajectory for the same seed. This is not invariance under arbitrary reorderings, nor a general canonical tensor-orbit test.

## Reproducible CPU results
- Old V6 test (96 problems): initial 5252, bounded V6 teacher 4449, V9 direct 4176, V9 after teacher 4078, portfolio 4039. Direct beats teacher in 83 cases, ties in 10. Portfolio beats teacher in 96 cases; this includes the teacher's certificate as a second starting point and is not an equal-budget comparison.
- Fresh 96 instances (seed 202612030517, dimensions 8/9/10, same synthetic family mix): initial 5250, teacher 4451, direct 4161, after teacher 4063, portfolio 4016. Direct beats teacher in 81 cases, ties in 9; portfolio improves all 96. This is fresh instances, not held-out mathematical families. Training uses disjoint dimensions 4–7 and never consumes either evaluation split.
- 192 exact basis-change trajectory checks. Independent coefficient verification on initial/teacher/direct/post-teacher certificates: 573696 comparisons, zero mismatches. A third run per case checks transformed chart covariance; all exact.
- Compile both teacher and final certificates into 384 actual CX/CCX in-place accumulator circuits, with an independent algebraic-normal-form interpreter verifying all input bits and arbitrary initial z exactly. 8900 -> 8055 CCX, CX 133514 -> 140152, width at most 30. CX increases, so no combined-cost or full-circuit paid improvement is claimed. No HMR or phase gates; native check is additional, not a replacement for ANF.
- The real-circuit-derived GVQCC #620 GF(4096) 42-term seed remains 42 terms under this restricted move. Every initial mode group is rank one with no shared rank-drop witness; 2583 pairs checked. 36-wire accumulator independently ANF checked; no physical improvement claimed. Source pinned at PR #620 and MORTRA V7 `0bacd020881dbc2076043adb17d5450c0e1262f5`.

## Post-training
`policy.py` creates a state-relative one-step action grammar (`extract`, `regroup`, `stop`) instead of an entire open-loop trajectory. Exact checks reject invalid or non-improving steps. 480 fresh training instances produced 1865 SFT states / offline GRPO groups, 11174 legal candidates and 1865 explicit invalid controls. The model sees current certificate in a fixed intrinsic chart, not the list of precomputed teacher actions. This generates complete Halo offline-GRPO rows, not a trained model. A future rollout must re-observe the state after each accepted action, and compare against direct V9 and an equal-budget classical policy on a new frozen test. Do not report the deterministic teacher's improvement as a learning result.

## Formal / native verification
`RankDrop.lean` formalizes the common-factor identity for arbitrary lists and the pointwise kernel characterization of I+u*ell; `FiniteCertificates.lean` gives executable equality certificates for 15 representative fresh tasks and the pinned GVQCC seed. The native workflow pins Lean 4.35.0 and KickMix 1.0.0, checks the actual emitted KMX circuits on basis inputs and 1024 random arbitrary-accumulator states per circuit, and saves receipts. Local environment had neither tool and no package-network access; compilation or native PASS must only be reported from CI receipts. The local exact ANF checker is not KickMix.

## Reproduction
From repository root (Python 3.10+):
```
python theory_v9/rank_drop.py /path/to/original_v6_test.jsonl theory_v9/replay.json
PYTHONPATH=theory_v6:theory_v3 python -c "from program import generate; generate(96,[8,9,10],202612030517,128,'theory_v9/fresh.jsonl')"
python theory_v9/rank_drop.py theory_v9/fresh.jsonl theory_v9/fresh_results.json
python theory_v9/circuit_check.py theory_v9/replay.json theory_v9/fresh_results.json theory_v9/qcc_result.json
python theory_v9/policy.py --count 480
# after installing genuine kickmix==1.0.0:
python theory_v9/circuit_check.py theory_v9/replay.json theory_v9/fresh_results.json theory_v9/qcc_result.json --native --shots 1024
```
The archived result JSONs include initial, old teacher and final certificates. The original Colab V6 test remains held out and in participant storage; its SHA-256 is recorded in replay.json. The fresh split can be regenerated by seed and source version. No credentials, weights or private Drive links are committed.

## References and how they are used
- [MORTRA V8](https://github.com/corcondor/mortra_math/commit/e611f29146a41473812bbab634d11bccd9ec33fb): observed coordinate-only proposals and replay bottleneck.
- [GVQCC #620](https://github.com/corcondor/gvqcc/pull/620), [#625](https://github.com/corcondor/gvqcc/pull/625), [#633](https://github.com/corcondor/gvqcc/pull/633): pin the physical tensor, distinguish local nonlinear savings from phase and full-circuit paid claims, and use independent arbitrary-boundary verification. No upstream third-party implementation is copied. The #633 result reports equal paid, not paid reduction.
- Fawzi et al., *Discovering faster matrix multiplication algorithms with reinforcement learning*, Nature 610 (2022), https://doi.org/10.1038/s41586-022-05172-4 — transfer through synthetic data, basis changes and planning motivate a normalized action environment. Our extraction is a different local move, not a claim of priority.
- Kauers & Moosbauer, *Flip Graphs for Matrix Multiplication*, https://arxiv.org/abs/2212.01175; Moosbauer & Poole, *Flip Graphs with Symmetry and New Matrix Multiplication Schemes*, https://arxiv.org/abs/2502.04514 — motivates equivalence-preserving move spaces and symmetry-aware search; we use shared rank-drop witnesses rather than only pairwise flips.
- Qualtran KickMix format, https://github.com/quantumlib/Qualtran/blob/main/docs/kickmix/kickmix_format.md ; release https://pypi.org/project/kickmix/1.0.0/ — emitted text syntax and native test backend.

## Actual CI receipt and CPU learning extension
First native CI run: [46962672439](https://github.com/corcondor/mortra_math/actions/runs/46962672439), commit `0492fdef2e73c5d8abc23e755ae51e205abaa4b6`. Both jobs succeeded. Lean 4.35.0 compiled the general theorems and 16 concrete `decide` certificates, and `collect`/`witnessInKernel` report no axioms (`kernelSpan` uses standard `propext` and `Quot.sound`). Native KickMix 1.0.0 executed 426912 shots on 386 emitted circuits, zero errors. Details and immutable artifact digests in `ci_receipt_first.json`.

`lookahead.py` learns a small gradient-boosted regression value model predicting the next-step rank reduction from candidate certificate features (including intersections of row/column spaces). Train on 4–7 dimensions (440 independent generated training cases, 3 separately fitted models); evaluate 132 fresh 8–10-dimensional cases on three seeds. Compare the same four-round action search and candidate enumeration budget, without mixing the trained and deterministic choices at evaluation. Aggregate initial 7243, old teacher 6260, random 5975, greedy 5762, learned 5749, explicit one-step lookahead 5722. Both greedy and learned run 528 candidate-generation calls; explicit lookahead runs 4992 calls. Learned wins/ties/losses vs greedy: 35/75/22. Learned runtime (9.02s sum of solver timers) is worse than greedy (2.74s), and explicit lookahead still attains lower cost (23.10s). Therefore the learned effect is weak and does NOT establish superiority to classical lookahead or equal-wall-time search. All 528 CPU certificates independently checked (394416 coefficient comparisons). `learned_circuits.json` includes greedy and learned certificates; independent circuit and additional Lean verification is in the next CI run. No new GPT-OSS or Halo-native training is claimed. Full experimental rows and data in the companion archive.

`notebooks/MORTRA_Math_V9_Colab.ipynb` continues the actual saved V6 GRPO adapter, using a new held-out set and sequentially re-observing the state after each legal action. The online reward explicitly penalizes premature STOP on training states with a known improving action. This is an exploratory Unsloth/TRL notebook, not the official Halo-native pipeline. GPU execution has not yet been performed. For official Halo training, the generated `sft.jsonl` and `offline_grpo.jsonl` already have the native data schemas; the separate native migration recipe needs its dataset path updated and validated on supported GPUs.
