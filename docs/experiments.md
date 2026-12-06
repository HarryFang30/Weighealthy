# Reproducing the experiments

The commands behind [results.md](results.md). Each step uses only the data it names, and a test split runs only after every choice is made.

- [Nutrition5k](#nutrition5k)
- [Transfer to OmniFood8K](#transfer-to-omnifood8k)
- [Baselines](#baselines)
- [Later experiments](#later-experiments)
- [Nutrition5k details the data module handles](#nutrition5k-details-the-data-module-handles)

Set up the environment, the model weights and the data as the [README](../README.md#setup) describes.

## Nutrition5k

```bash
# 1. Compare reconstruction models on fixed Dishes and measure the Rig constants for configs/.
weighealthy benchmark reconstruction --output runs/benchmark --dish-list configs/benchmark_dishes.txt \
    --model vggt=$WEIGHEALTHY_MODELS/VGGT-1B \
    --model vggt_omega=$WEIGHEALTHY_MODELS/VGGT-Omega/vggt_omega_1b_512.pt \
    --side-views 0 --side-views 8

# 2. Fit each configuration's calibration and score it on the validation split, across GPUs 0 to 2.
scripts/run_config.sh configs/multi_view.yaml runs/nutrition5k "0 1 2" fit val
scripts/run_config.sh configs/multi_view_omega.yaml runs/nutrition5k "0 1 2" fit val
scripts/run_config.sh configs/single_view.yaml runs/nutrition5k "0 1 2" fit val

# 3. Run the configurations chosen on validation mass MAE% on the test split and compare them.
scripts/run_config.sh configs/multi_view_omega.yaml runs/nutrition5k "0 1 2" test
scripts/run_config.sh configs/single_view.yaml runs/nutrition5k "0 1 2" test
weighealthy compare --run-a runs/nutrition5k/multi_view_omega_test --run-b runs/nutrition5k/single_view_test \
    --calibration-a runs/nutrition5k/multi_view_omega_fit/calibration.json \
    --calibration-b runs/nutrition5k/single_view_fit/calibration.json

# 4. Add the Direct Estimate and fuse it, then score the fused and the measured-only calibration.
scripts/run_config.sh configs/multi_view_omega_fused.yaml runs/nutrition5k "0 1 2" fit val
weighealthy calibrate --run-dir runs/nutrition5k/multi_view_omega_fused_fit --no-fusion \
    --output runs/nutrition5k/multi_view_omega_fused_fit/calibration_measured.json
weighealthy evaluate --run-dir runs/nutrition5k/multi_view_omega_fused_val \
    --calibration runs/nutrition5k/multi_view_omega_fused_fit/calibration_measured.json
scripts/run_config.sh configs/multi_view_omega_fused.yaml runs/nutrition5k "0 1 2" test
weighealthy compare --run-a runs/nutrition5k/multi_view_omega_fused_test \
    --run-b runs/nutrition5k/multi_view_omega_fused_test --field energy_kcal \
    --calibration-a runs/nutrition5k/multi_view_omega_fused_fit/calibration.json \
    --calibration-b runs/nutrition5k/multi_view_omega_fused_fit/calibration_measured.json
```

Runs resume where they stopped. Recognition, segmentation and Direct Estimates are cached, so configurations that differ only in Reconstruction reuse them. Delete the cache after changing the code of a cached stage.

Metrics follow Nutrition5k's `compute_eval_statistics.py`: MAE and MAE as a percentage of the mean ground truth. A Dish that fails counts as an Estimate of zero and is reported in the failure rate. Pass `--calibration` to `evaluate` to score the Calibrated Estimate. A calibration fitted on a run with Direct Estimates gives the Fused Estimate.

## Transfer to OmniFood8K

Nothing is fitted on OmniFood8K except the one-factor step. Densities come from the depth sensor's Nutrition5k run, which [ADR 0007](adr/0007-work-on-the-volume-model-not-the-reconstruction.md) shows how to make.

```bash
export OMNIFOOD8K=/workspace/datasets/omnifood8k/0-OminiFood8k
weighealthy calibrate --run-dir runs/nutrition5k/sensor_depth_fit --densities-only \
    --output runs/nutrition5k/sensor_depth_fit/physical_densities.json
cat configs/omnifood8k_calibration.txt configs/omnifood8k_validation.txt > runs/omnifood8k_train500.txt
weighealthy run --config configs/omnifood8k_omega_fused.yaml --omnifood8k $OMNIFOOD8K --split train \
    --dish-list runs/omnifood8k_train500.txt --output runs/omnifood8k --cache runs/omnifood8k_cache
weighealthy fit-factor --run-dir runs/omnifood8k --omnifood8k $OMNIFOOD8K \
    --calibration runs/nutrition5k/sensor_depth_fit/physical_densities.json \
    --dish-list configs/omnifood8k_calibration.txt --output runs/omnifood8k/physical_factor.json
weighealthy evaluate --run-dir runs/omnifood8k --omnifood8k $OMNIFOOD8K \
    --calibration runs/omnifood8k/physical_factor.json --dish-list configs/omnifood8k_validation.txt
```

## Baselines

Export a fixed sample of test Dishes, ask ChatGPT through the Codex CLI and Claude through the API, and score the answers against the pipeline on the same Dishes; see [ADR 0017](adr/0017-ask-chat-baselines-through-codex-and-the-api.md). The Claude rows need `pip install anthropic` and `ANTHROPIC_API_KEY`, and the ChatGPT rows `codex login` with a ChatGPT plan.

```bash
weighealthy baseline export --output runs/baseline_kit --dishes 50
python scripts/ask_chat_baselines.py --kit runs/baseline_kit --service chatgpt
python scripts/ask_chat_baselines.py --kit runs/baseline_kit --service claude --model claude-sonnet-5-5
python scripts/ask_chat_baselines.py --kit runs/baseline_kit --service claude --model claude-opus-5-5 \
    --label claude-opus
weighealthy baseline evaluate --results runs/baseline_kit/results.csv \
    --compare-run runs/nutrition5k/multi_view_omega_fused_test \
    --calibration runs/nutrition5k/multi_view_omega_fused_fit/calibration.json \
    --compare-run runs/nutrition5k/single_view_test \
    --calibration runs/nutrition5k/single_view_fit/calibration.json
```

`evaluate` prints the error table, then each baseline minus the first `--compare-run` with a paired bootstrap interval. Each chat answer is kept under `runs/baseline_kit/raw/`, so a stopped script resumes where it left off.

The same prompt is asked on OmniFood8K and on the phone captures. Build the kits where the datasets are, ask from the machine with the Codex login, then score:

```bash
python scripts/build_chat_kits.py --omnifood8k $OMNIFOOD8K --captures captures \
    --prompt runs/baseline_kit/prompt.txt --output runs/chat_kits
python scripts/ask_chat_baselines.py --kit runs/chat_kits/omnifood8k --service chatgpt --modes multi --workers 6
python scripts/ask_chat_baselines.py --kit runs/chat_kits/phone --service chatgpt --modes multi
python scripts/score_chat_kits.py runs/chat_kits
```

The vision-language model's Direct Estimate can also be scored on its own, with no geometry:

```bash
weighealthy baseline vlm --config configs/multi_view.yaml --split test --output runs/nutrition5k/qwen_direct_multi
weighealthy baseline vlm --config configs/single_view.yaml --split test --output runs/nutrition5k/qwen_direct_single
weighealthy evaluate --run-dir runs/nutrition5k/qwen_direct_multi
```

## Later experiments

Each later experiment keeps its commands at the end of the record that reports it. The scripts are described in [scripts/README.md](../scripts/README.md).

| Experiment | Record with the commands | Scripts |
|---|---|---|
| The depth sensor in place of a reconstruction model | [ADR 0007](adr/0007-work-on-the-volume-model-not-the-reconstruction.md) | `run_config.sh` |
| Cards pasted onto Nutrition5k photos | [ADR 0011](adr/0011-fix-the-card-scale-and-the-focal-length-for-captures.md) | `mcard_paste_check.py` |
| Recognition from a Menu and its fine-tune | [ADR 0013](adr/0013-name-foods-from-a-menu.md) | `compare_recognizers.py`, `train_menu_recognizer.py`, `name_plates.py`, `score_recognizers.py`, `score_names.py` |
| The split between foods | [ADR 0014](adr/0014-split-the-food-region-by-scaled-evidence.md) | `compare_recognizers.py`, `score_recognizers.py` |
| The first real captures | [ADR 0015](adr/0015-keep-every-point-of-a-captured-photo.md) | `prepare_food_calibration_test.py`, `capture_trial.py` |
| Densities fitted on weighed Servings | [ADR 0016](adr/0016-fit-a-setups-densities-from-weighed-servings.md) | `prepare_food_calibration_test.py`, then `weighealthy fit-densities` |

## Nutrition5k details the data module handles

- The four side cameras each sweep 90 degrees but barely move during the first half of a video, so frames are selected by accumulated optical flow.
- Videos are raw H.264 with about 30 to 50 frames per camera. The last frame is often damaged, so it is dropped and smeared frames are filtered out.
- Side cameras were mounted upside down until early July 2019. Those frames are rotated upright, as measured by `scripts/audit_side_orientation.py`.
- The overhead sensor is a RealSense D435 with a color focal length of about 615 pixels. The per-pixel area in the Nutrition5k paper implies 465, which does not fit its 4:3 images.
- Some Dishes lack videos or a top-down capture. Experiments use complete Dishes: 401 in the test split.
- Consecutive Dishes are often the same Vessel with one more item. Validation holds out whole Scan Chains to avoid leakage.
