# V5: certificate-preserving flip search and rank-raising bridges

All experiments replay 147 archived V4 tensors. No new LLM training, GPU result, independent distribution test, or global optimality is claimed.

For rank-one terms sharing a factor, the characteristic-two identity
`a*b*c + a*d*e = a*b*(c+e) + a*(b+d)*e`
permits rank-preserving flips. Terms sharing two factors can be merged. All modes are considered. A random walk is compared with a sampled third-term collision witness heuristic (eight proposals per accepted step). Both use the same maximum number of proposed moves; they do not have equal accepted steps or measured compute time. Best-of-three portfolio combines the two strategies and is not an equal-budget comparison to either one alone.

With 8192 proposals per case/seed/strategy, 3 seeds, the V4 cost 5653 decreases to 5537 (best portfolio). All 18 improvements come from random tensors; 90 cases have no initial valid flip. Random-only portfolio is 5542; witness-guided-only is 5550. All 1029 initial and final certificates were independently verified (1,953,714 coefficients).

A rank-raising bridge avoids isolation: `a*b*c + d*e*f = (a+d)*b*c + d*b*(c+f) + d*(b+e)*f`. The search allows an excursion of at most one term above its incumbent best cost. With 2048 proposals per case and two seeds, all 147 cases can be explored. Best cost 5606, 18 random tensors improved; no structured tensor improved. This smaller-budget experiment is not directly comparable to the 8192-proposal search. All 441 certificates verified, 837306 coefficients checked. No lower-bound violations or novel rank records claimed. Follow-up: exploit multi-term identities and subspace-level transformations instead of individual flips; learn which multi-step trajectories are productive, then compare on fresh held-out problems at equal wall-clock or computational budget.

Reproduce from repository root:

```
python theory_v5/benchmark_flip.py --budget 8192 --reps 3
python theory_v5/benchmark_bridge.py --budget 2048 --reps 2
```
