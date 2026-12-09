#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${STUDENT:?Set STUDENT to the local 2B model directory}"
: "${TEACHER:?Set TEACHER to the local 8B model directory}"
: "${DATA:?Set DATA to the 2101-row JSONL manifest}"
: "${SCHEDULE:?Set SCHEDULE to the frozen 396-update schedule JSON}"
: "${GPUS:?Set GPUS to explicitly allocated device IDs, e.g. 0,1,2,3,4,5,6,7}"
: "${WORK:?Set WORK to a new output directory}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export FLASH_ATTENTION_DETERMINISTIC=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
TAU="${TAU:-0.1}"
NUM_ALTERNATIVES="${NUM_ALTERNATIVES:-4}"
VISUAL_SCALE="${VISUAL_SCALE:-1}"
EPOCHS="${EPOCHS:-3}"
IFS=',' read -r -a devices <<< "$GPUS"
world="${#devices[@]}"
[[ "$world" == 1 || "$world" == 2 || "$world" == 4 || "$world" == 8 ]]
mkdir -p "$WORK"
pids=()
for ((i=0;i<world;i++)); do
  CUDA_VISIBLE_DEVICES="${devices[$i]}" python -B stage1_rollout.py --student "$STUDENT" \
    --data "$DATA" --output "$WORK/rollouts" --shard "$i" --shards "$world" \
    >"$WORK/rollout_$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ "$status" == 0 ]] || exit 1
pids=()
for ((i=0;i<world;i++)); do
  CUDA_VISIBLE_DEVICES="${devices[$i]}" python -B stage1_score.py --teacher "$TEACHER" \
    --data "$DATA" --rollouts "$WORK/rollouts" --output "$WORK/cache" \
    --tau "$TAU" --num-alternatives "$NUM_ALTERNATIVES" \
    --shard "$i" --shards "$world" \
    >"$WORK/score_$i.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ "$status" == 0 ]] || exit 1
CUDA_VISIBLE_DEVICES="$GPUS" torchrun --standalone --nproc_per_node="$world" stage2_train.py \
  --student "$STUDENT" --data "$DATA" --cache "$WORK/cache" --schedule "$SCHEDULE" \
  --output "$WORK/training" --visual-scale "$VISUAL_SCALE" --epochs "$EPOCHS" >"$WORK/train.log" 2>&1
