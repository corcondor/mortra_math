# V11 CPU receipt (2026-12-04)

See results.json. The V11 width-2 baseline deduplicates successor states before selecting two, rather than V10's exact duplicate handling. All methods share that generator and budget. Three eval search seeds use one fitted regressor. On new 96-task frozen split, initial 4267; teacher mean 2800, analytic beam 2755, learned single 2778.67, learned beam 2779. The learned policy beats the bounded teacher on average but not on every seed and loses to analytic guidance. Search times show a large slowdown. No equal-wall-time claim. All 1440 emitted CX/CCX circuits passed independent ANF verification. All 54,217,676 counted coefficient comparisons passed. No physical paid claim.

## Exact feature shortcut
If col(A) intersects col(B) trivially, the map (A+B)x to Ax and Bx is well-defined by the direct sum decomposition, so rank(A+B)>=max(rank A,rank B); transpose gives the same result for disjoint row spaces. If the u+v slice is absent, the two-space gain is max(0,max(rank A,rank B)-rank(A+B)); it is therefore zero when either intersection is trivial. Common downdate count is also zero then. Skip those rank evaluations, use rank-only elimination and cache matrix-sum ranks. 1113 distinct initial/first-successor certificates, 780923 pair scans, identical features; isolated cold-cache timing 19.1216 -> 12.0240 seconds (1.59x). This is not a full rollout speedup measurement.

## Reproduce
From this directory in a fresh Python 3.13 environment with numpy==2.3.5 and scikit-learn==1.8.0:
```sh
python learn.py --phase train
python learn.py --phase eval --seed 202612041131
python learn.py --phase eval --seed 202612041132
python learn.py --phase eval --seed 202612041133
python potential_fast.py
```
Use a fresh output directory; fast_potential.py expects the default run/ directory. The potential.py and learn.py Git blobs match the measured local source. env.py is the V10 kernel with shortened comments/docstrings, experiment.py is the subset of the V10 module used by learn.py; the GitHub checkout itself has not been run in CI. The local downloadable bundle contains the full unchanged V10 dependencies and complete measurement rows. No weights or benchmark logs were fabricated. No external submission.
