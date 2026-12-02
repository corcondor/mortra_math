# MORTRA-Math — Halo competition migration draft

Track: `ft-gpt-oss`. Goal: post-train a model to generate certificate-preserving, cost-reducing mathematical programs, rather than choose a supplied macro ID. The verifier accepts arbitrary 1–4 dimensional subspaces and up to four transformations, computes exact GF(2) coefficients, and scores the final number of bilinear products. V7's QCC-derived reversible-frame research is a separate downstream benchmark; no full QCC paid/KickMix gain or LLM result is claimed here.

## Verified CPU preparation

Run at the root of the MORTRA research archive:

```sh
python halo_submission/prepare.py --train 480 --test 96 --samples 16 --proposals 16 --out halo_submission/data
```

`data/manifest.json` reports 480 training prompts, 96 dimension-disjoint evaluation prompts, 8,927 independently checked valid training programs, 491 rejected candidates, 469 groups with genuine within-valid cost variation, and zero exact tensor duplication. The deterministic test teacher costs 4,499 vs initial 5,237 (738 fewer products). This is not a learned-model score. The test family distributions are related to the training distributions; this is dimension holdout, not held-out algebra-family generalization. `sft.jsonl` uses native messages and `offline_grpo.jsonl` uses Halo's documented prompt/completions/rewards format. Negative examples are synthetic, not sampled from a model. The teacher is a bounded search, not a global optimum.

## Official training path (not yet GPU executed)

Use a private copy descending from upstream `whitecircle/halo:competition`. Copy `halo_submission`, `theory_v3`, and `theory_v6` into the root of that checkout. Generate data there with the command above. In the official Halo image on a supported GPU, train both independent arms from the same public BF16 gpt-oss-20b checkpoint:

```sh
halo launch sft halo_submission/sft.yaml --nproc 1
halo launch grpo/offline halo_submission/offline_grpo.yaml --nproc 1
python halo_submission/evaluate.py --adapter checkpoints/mortra-offline-grpo/checkpoint-100 --out halo_submission/eval_results.json
```

Check the actual checkpoint export location before evaluating. First smoke-test with `-- --max_steps=10 --save_strategy=no` on a fresh output directory. The YAML is a draft based on the official recipes, not validated on a GPU or by the Halo parser. 480 training prompts is an initial verified dataset, not the final training scale. The SFT and offline-GRPO arms are independent; the latter is **not** continued SFT or online GRPO. No previously trained Unsloth adapter is assumed compatible. Evaluate the same SFT adapter as a separate arm with the same seeds. Eval reports raw correctness, accepted deployment cost, and cases beating the bounded teacher; invalid or worse programs fall back to the original certificate. Run on a supported Hopper/Blackwell GPU; Colab A100/T4 is not in Halo's official supported list. Use a credited cloud account only after the user verifies allocation and approves any potential charges. No API keys in code.

## Submission status

- Official upstream base inspected: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. The actual manifest `base_commit` must be the ancestor of the eventual Halo fork branch, as set by the official setup script.
- Public research repository is **not** the official Halo fork. Create private working repo and public `halo` fork by following official `competition/setup.sh`, and install the competition GitHub App only on the designated repositories. Do not overwrite MORTRA or GVQCC.
- Official training, three-seed comparison against base, fresh evaluation, public Hugging Face data/checkpoint, reproduction command, writeup on HF Space/Lovable and X post are still pending. Do not set `final_review: true` yet. No numerical result in the manifest until native training/evaluation has run. Deadline: Dec 10 23:59 CET = Dec 11 07:59 JST.
- Official sources: https://github.com/whitecircle/halo/tree/competition ; https://github.com/whitecircle/halo/blob/competition/competition/submission.yaml ; https://github.com/whitecircle/halo/blob/competition/agent-docs/training-methods/grpo/offline.md .
