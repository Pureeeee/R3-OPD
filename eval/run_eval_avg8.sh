#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?Set MODEL to the distilled student checkpoint directory}"
: "${EVAL_DATA:?Set EVAL_DATA to the directory containing <benchmark>.jsonl manifests}"
: "${GPUS:?Set GPUS to explicitly allocated device IDs, e.g. 0,1,2,3,4,5,6,7}"
: "${OUT:?Set OUT to the evaluation output directory}"

BENCHMARKS="${BENCHMARKS:-all}"
REPLICATES="${REPLICATES:-8}"
JUDGE_MODEL="${JUDGE_MODEL:-}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
IFS=',' read -r -a devices <<< "$GPUS"
world="${#devices[@]}"
[[ "$world" -ge 1 ]]
mkdir -p "$OUT/generations" "$OUT/scores" "$OUT/logs"

pids=()
for ((i=0;i<world;i++)); do
  CUDA_VISIBLE_DEVICES="${devices[$i]}" python -B eval/generate_avg8.py \
    --model "$MODEL" \
    --data-dir "$EVAL_DATA" \
    --output "$OUT/generations" \
    --benchmarks "$BENCHMARKS" \
    --replicates "$REPLICATES" \
    --shard "$i" \
    --shards "$world" \
    >"$OUT/logs/gen_shard_${i}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
[[ "$status" == 0 ]] || exit 1

SCORE_ARGS=(
  --data-dir "$EVAL_DATA"
  --generations "$OUT/generations"
  --output "$OUT/scores"
  --benchmarks "$BENCHMARKS"
  --replicates "$REPLICATES"
)
if [[ -n "$JUDGE_MODEL" ]]; then
  CUDA_VISIBLE_DEVICES="${devices[0]}" python -B eval/score_avg8.py "${SCORE_ARGS[@]}" \
    --judge-model "$JUDGE_MODEL" >"$OUT/logs/score.log" 2>&1
else
  python -B eval/score_avg8.py "${SCORE_ARGS[@]}" >"$OUT/logs/score.log" 2>&1
fi
cat "$OUT/logs/score.log"
