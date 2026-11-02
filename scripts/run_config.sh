#!/usr/bin/env bash
# Run one configuration over dataset splits, one process per GPU, then score it.
# The fit split also produces the calibration that later splits are scored with:
#   scripts/run_config.sh configs/multi_view.yaml runs/nutrition5k "0 1 2" fit val
set -euo pipefail

config=$1
output=$2
read -r -a gpus <<<"$3"
shift 3
name=$(basename "$config" .yaml)

for split in "$@"; do
  run_dir="$output/${name}_$split"
  pids=()
  for index in "${!gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${gpus[$index]} weighealthy run --config "$config" --split "$split" \
      --output "$run_dir" --views-root "$output/views" --cache "$output/cache" \
      --shard-index "$index" --shard-count "${#gpus[@]}" &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done

  calibration="$output/${name}_fit/calibration.json"
  if [ "$split" = fit ]; then
    weighealthy calibrate --run-dir "$run_dir" --output "$calibration"
  fi
  weighealthy evaluate --run-dir "$run_dir"
  if [ -f "$calibration" ]; then
    weighealthy evaluate --run-dir "$run_dir" --calibration "$calibration"
  fi
done
