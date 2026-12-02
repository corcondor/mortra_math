# Halo V9 — end-to-end mathematical program discovery

**Scope:** MORTRA-Math, `ft-gpt-oss` research. This is not a GVQCC 900Q circuit optimization or an official Halo submission. No GPU training or Halo runtime execution has taken place in this migration experiment. No 4-bit Unsloth adapter is treated as compatible with the native BF16 training stack.

The task is to generate one exact shared rank-drop rewrite at a time, observe the updated tensor certificate, and decide when to stop. Each accepted action strictly reduces nonlinear cost and preserves the original bilinear tensor. The evaluator checks coefficients independently after every step, retains the last verified certificate on invalid output, and reports failures separately. No teacher is used as a fallback. The six-step horizon applies equally to all rollout policies; the GPU and CPU methods do NOT have equal compute time or candidate-evaluation cost. The goal is to beat the deterministic V9 greedy baseline on a fresh frozen set, not merely the weaker V6 teacher.

## Data and reproducible CPU receipt

`prepare.py` imports V9's existing action generator and rechecks its reward/legality against the original dataset. It deduplicates identical prompts and combines candidate actions. The new reward uses the flattening lower bound to normalize progress; STOP is penalized if a verified improving candidate is available. A terminal STOP label only means no improving candidate was found within the bounded generator, not that the tensor has globally minimum rank. The train dimensions are 4–7; a new test seed 202612030527 gives 96 distinct tensors with dimensions 8–10 from the same five family types (dimension transfer, not family holdout). The eval set does not enter training. The 1,859 groups contain 11,164 valid candidates and 1,859 invalid controls; 2,524,477 coefficients checked. All 576 complete CPU rollouts (96 cases × 3 seeds × greedy/random) and 96 invalid-action controls preserved the original target. The mean cost is 3,940 for greedy, 4,102 for random, from an initial 5,211. See `cpu_summary.json`; this is not a learning result or a wall-time-matched comparison.

```
python halo_v9/prepare.py
python halo_v9/evaluate.py --cpu-only --out halo_v9/cpu_results.json
```

## Official native training route (not yet GPU tested)

Based on [Halo competition README](https://github.com/whitecircle/halo/tree/db5cca3f2f529557a50dc9c76d116469dfbbdb32), [Offline GRPO](https://github.com/whitecircle/halo/blob/db5cca3f2f529557a50dc9c76d116469dfbbdb32/agent-docs/training-methods/grpo/offline.md) and [native merge tool](https://github.com/whitecircle/halo/blob/db5cca3f2f529557a50dc9c76d116469dfbbdb32/scripts/after_training/merge_peft_adapters.py). Use official Halo 1.3.0 on a supported GPU, preferably H200, with enough persistent disk for BF16 base + two merged checkpoints (~120 GB of model weights plus cache/checkpoints). The image is `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Run from the image with the MORTRA checkout and dataset mounted. For a persistent output path that does not yet exist:

```
OUT=/mnt/halo/mortra-v9-run01 HALO_ROOT=/workspace bash /path/to/mortra_math/halo_v9/run_native.sh
```

The runner checks input hashes and tokenizer lengths before training, launches actual Halo SFT (120 steps), merges the SFT LoRA with Halo's tool, launches Halo offline GRPO (100 steps, new LoRA initialized on SFT-merged weights), merges the final adapter, and evaluates base/SFT/GRPO on the same 96 tasks with three seeds. It writes the exact native YAMLs, logs, model checkpoints, and final results. No online GRPO or rollout server is required for this offline phase. `HALO_PYTHON` can explicitly select the interpreter in the official image. The GPU training configurations, model loading, token length preflight, and merge path still require a real native run; local validation covered Python syntax, shell syntax, datasets and CPU evaluator only. Do not report official success until the logs exist.

The contest still requires the official private copy and public Halo fork, the GitHub App, `competition/submission.yaml` and `competition/SUBMISSION.md`, public model/data and writeup. Use the official setup script and install the App; do not substitute this repo for the submission fork. No credentials or private links belong in the repo. GVQCC-derived assets are only independent verifier research examples, not an effort to improve an unrelated Kaggle submission with Halo credits.
