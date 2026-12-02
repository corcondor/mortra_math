#!/usr/bin/env bash
# Run INSIDE the supported official Halo image, with checkout and data mounted.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HALO_ROOT=${HALO_ROOT:-/workspace}
DATA=${DATA:-$ROOT/halo_v9/data}
OUT=${OUT:?Set OUT to a NEW persistent output directory}
OUT=$(realpath -m "$OUT")
if [[ -e "$OUT" ]]; then echo "Refusing to overwrite $OUT" >&2; exit 2; fi
mkdir -p "$OUT"
command -v halo >/dev/null
# Use the Python environment of Halo, not the host's packages.
if [[ -z ${HALO_PYTHON:-} ]]; then
  for candidate in "$HALO_ROOT/.venv/bin/python" "$(dirname "$(command -v halo)")/python"; do
    if [[ -x "$candidate" ]]; then HALO_PYTHON=$candidate; break; fi
  done
fi
HALO_PYTHON=${HALO_PYTHON:?Set HALO_PYTHON to the Halo image interpreter}
export HF_HOME=${HF_HOME:-$OUT/hf-cache}
cd "$HALO_ROOT"
"$HALO_PYTHON" -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.get_device_capability(0)[0]>=9, "Hopper/Blackwell required"; print(torch.cuda.get_device_name(0))'
"$HALO_PYTHON" "$ROOT/halo_v9/preflight.py" --data "$DATA" --halo-root "$HALO_ROOT" | tee "$OUT/preflight.json"
# Use absolute data paths; all other YAML fields are the checked-in recipe.
"$HALO_PYTHON" - "$ROOT" "$DATA" "$OUT" <<'PY'
import sys,yaml,pathlib
root,d,out=map(pathlib.Path,sys.argv[1:]);d=d.resolve()
for mode in ('sft','offline_grpo'):
 c=yaml.safe_load((root/'halo_v9'/f'{mode}.yaml').read_text());c['dataset']=[str(d/f'{mode}.jsonl')];c['output_dir']=str(out/mode)
 if mode=='offline_grpo':c['model_name_or_path']=str(out/'sft_merged')
 (out/f'{mode}.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
PY
halo launch sft "$OUT/sft.yaml" --nproc 1 2>&1 | tee "$OUT/sft.log"
# Merge the SFT adapter with Halo's own tool. GRPO starts a fresh adapter on
# the merged SFT weights, not the unrelated Unsloth 4-bit checkpoint.
find_adapter() {
 "$HALO_PYTHON" - "$1" <<'PY'
import sys,pathlib,re
p=pathlib.Path(sys.argv[1]);files=[x.parent for x in p.rglob('adapter_model.safetensors') if (x.parent/'adapter_config.json').is_file()];assert files,'no adapter'
print(max(files,key=lambda x:(int(re.search(r'checkpoint-(\d+)$',x.name).group(1)) if re.search(r'checkpoint-(\d+)$',x.name) else 10**9,str(x))))
PY
}
halo run merge-peft-adapters --adapter_dir "$(find_adapter "$OUT/sft")" --output_dir "$OUT/sft_merged" --streaming 2>&1 | tee "$OUT/sft_merge.log"
halo launch grpo/offline "$OUT/offline_grpo.yaml" --nproc 1 2>&1 | tee "$OUT/grpo.log"
halo run merge-peft-adapters --adapter_dir "$(find_adapter "$OUT/offline_grpo")" --output_dir "$OUT/grpo_merged" --streaming 2>&1 | tee "$OUT/grpo_merge.log"
"$HALO_PYTHON" "$ROOT/halo_v9/evaluate.py" --data "$DATA/eval.jsonl" --sft-model "$OUT/sft_merged" --grpo-model "$OUT/grpo_merged" --out "$OUT/results.json" 2>&1 | tee "$OUT/eval.log"
echo "Complete: $OUT/results.json"
