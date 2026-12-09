#!/bin/bash
# Coconut baseline (Hao et al.): a curriculum that replaces the written reasoning with latents, one step per stage.
# Stage s (1..k+1) thinks with s groups of m latents and still writes reasoning steps s..k; stage 1 starts from the
# text world model, stage s from stage s-1 (fresh optimizer each stage). No board targets and no bottleneck.
# Evaluate only the last stage, <RUN>-s<k+1>.
#   MODEL=qwen3-vl-4b-thinking TEXT=checkpoints/text-wm/final RUN=coconut bash scripts/coconut.sh
# Options: K (default 4), EPOCHS per stage (default 0.5), NGPU (default 2), START (resume from this stage).
set -eu
: "${MODEL:?set MODEL (a preset in configs/train.yaml)}" "${TEXT:?set TEXT (text world-model checkpoint)}" "${RUN:?set RUN}"
K=${K:-4}; EPOCHS=${EPOCHS:-0.5}; NGPU=${NGPU:-2}; START=${START:-1}; SEED=${SEED:-17}
CK=${PLAR_ROOT:-$(pwd)}/checkpoints
init=$([ "$START" = 1 ] && echo "$TEXT" || echo "$CK/$RUN-s$((START - 1))/final")
for s in $(seq "$START" $((K + 1))); do
  echo "== Coconut stage $s of $((K + 1)) (from $init)"
  torchrun --standalone --nproc_per_node="$NGPU" src/train.py --model "$MODEL" --run "$RUN-s$s" \
    --set coconut_stage=$s epochs=$EPOCHS k=$K seed=$SEED init_from=$init
  init=$CK/$RUN-s$s/final
done
echo "final model: $CK/$RUN-s$((K + 1))/final"
