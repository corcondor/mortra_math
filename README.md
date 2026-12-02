# MORTRA-Math: certified structural discovery (V5)

Competition research archive. V3 centroid decomposition and V2 Colab metrics are preserved separately. V4 adds exact finite-field tower certificates, not a new LLM training run or a new mathematical record.

For a recovered field F=GF(2^n), compute the subfield K=ker(Frobenius^d-I) for d|n. Choose a power basis of K and a K-linear power basis of F. Interpolate products of degree-(m-1) polynomials at 2m-1 distinct projective K-points (m=n/d). Each point uses a verified K multiplication certificate. If infinity is used, the highest coefficient of the product is the product of the highest coefficients. Transport to the original input/output bases. This proves an upper bound (2m-1)*mu_2(d) when 2m-1<=2^d+1. The recursive implementation tries all proper divisors d>=2 satisfying that condition, and retains only verified improvements. The initial V3 certificate is always available as fallback. No family labels are used by the recognizer.

## Results (CPU, coefficient verification)
- Original 126 V3 problems: 4891 -> 4849 products (12 improvements).
- Independent 21 field tensors (7 dimensions, 3 seeds each): 864 -> 804 (15 improvements).
- Both baseline and new certificates independently checked over all 279102 coefficients (558204 coefficient comparisons); zero mismatches, zero worse.
- V4 is a constructive upper bound, not a claim of globally optimal rank or superiority over the best published finite-field multiplication methods.

## Reproduce

```sh
cd theory_v3
PYTHONPATH=../theory_v4 python ../theory_v4/tower_benchmark.py
```

This regenerates the tower results in the current working directory; copy `tower_results.json` and `tower_summary.json` to `../theory_v4/` to replay V5. Existing V3 results and historical proofs are retained. Only CPU work is run by the V4 benchmark. Colab V2 metrics are separately archived in results/colab_v2.json. No external credentials, model weights, or API keys are included. The next learning task should generate compositional transformation programs and compare against the full deterministic tower portfolio rather than only a fixed macro.

## V5 and post-training

See [V5 flip and bridge experiments](theory_v5/README.md) and [V2 Colab metrics](results/colab_v2.json). The model selects from a certified finite candidate portfolio; it has not yet surpassed that portfolio. V3–V5 are CPU mathematical algorithms, not new LLM training. No official Halo score or submission is claimed.

## Restore raw evidence

Run `python restore_evidence.py` from the repository root to restore the archived synthetic benchmark inputs, certificates, and detailed results. Then run the replay commands in the theory directories. Historical local commits: `6e21251` (V3), `0a340c4` (V4), `bdc36a9` (V5). This repository imports their final source snapshot rather than their original Git objects.
