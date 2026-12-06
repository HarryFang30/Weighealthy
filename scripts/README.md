# Scripts

Experiment drivers that sit outside the `weighealthy` command. Each one opens with a docstring that gives its usage, and the record that reports its numbers gives the exact commands; see [docs/experiments.md](../docs/experiments.md).

## Paths

The `weighealthy` command takes its paths as options. The recognition scripts read theirs from the environment, since each reads several earlier runs:

| Variable | Holds | Unset, it is |
|---|---|---|
| `WEIGHEALTHY_DATASETS` | `nutrition5k/` and `omnifood8k/0-OminiFood8k/` | `data/` |
| `WEIGHEALTHY_RUNS` | The Nutrition5k and OmniFood8K runs and their stage caches | `runs/` |
| `WEIGHEALTHY_MODELS` | The model weights, one directory per model | `models/` |

Left unset, the three are read under the working directory. At the repository root Git ignores them.

## Setup and runs

| Script | What it does |
|---|---|
| [`download_models.sh`](download_models.sh) | Downloads model weights into `$WEIGHEALTHY_MODELS/<model name>`, where the configurations read them. |
| [`run_config.sh`](run_config.sh) | Runs one configuration over dataset splits, one process per GPU, then fits its calibration and scores it. |

## Nutrition5k

| Script | What it does | Record |
|---|---|---|
| [`audit_side_orientation.py`](audit_side_orientation.py) | Reports by Dish date whether the side cameras were upright, from reconstructed camera poses. | [docs/experiments.md](../docs/experiments.md#nutrition5k-details-the-data-module-handles) |
| [`mcard_paste_check.py`](mcard_paste_check.py) | Pastes true-size cards onto Top-down Views and checks the card scale and the focal length correction against the depth sensor. | [ADR 0011](../docs/adr/0011-fix-the-card-scale-and-the-focal-length-for-captures.md) |

## Baselines

| Script | What it does | Record |
|---|---|---|
| [`ask_chat_baselines.py`](ask_chat_baselines.py) | Asks ChatGPT through the Codex CLI and Claude through the API for each chat of a baseline kit, and fills its `results.csv`. Needs `anthropic` for Claude and a Codex login for ChatGPT. | [ADR 0017](../docs/adr/0017-ask-chat-baselines-through-codex-and-the-api.md) |
| [`build_chat_kits.py`](build_chat_kits.py) | Builds kits in the same layout for the OmniFood8K transfer samples and the phone-capture test plates, with their true totals. | [results.md](../docs/results.md#a-chat-model-on-the-same-samples) |
| [`score_chat_kits.py`](score_chat_kits.py) | Scores a chat model's answers in those kits: one factor per total on OmniFood8K, the plates as answered. | results.md |

## Recognition from a Menu

These need `requirements-train.txt`.

| Script | What it does | Record |
|---|---|---|
| [`compare_recognizers.py`](compare_recognizers.py) | Measures each Dish's foods with several recognizers and splits on one Reconstruction. | [ADR 0013](../docs/adr/0013-name-foods-from-a-menu.md), [ADR 0014](../docs/adr/0014-split-the-food-region-by-scaled-evidence.md) |
| [`score_recognizers.py`](score_recognizers.py) | Scores that comparison: what each recognizer names, the mass that follows, and the split error food by food. | ADR 0013, ADR 0014 |
| [`train_menu_recognizer.py`](train_menu_recognizer.py) | Fine-tunes Qwen3.5-4B with LoRA to choose a plate's foods from a Menu. | ADR 0013 |
| [`name_plates.py`](name_plates.py) | Names the foods on OmniFood8K plates without measuring them. | ADR 0013 |
| [`score_names.py`](score_names.py) | Scores those names against the weighed dishes. | ADR 0013 |

## Real captures

| Script | What it does | Record |
|---|---|---|
| [`prepare_food_calibration_test.py`](prepare_food_calibration_test.py) | Turns the Food_Calibration_Test download into capture folders with `labels.csv` and `foods.csv`. | [ADR 0015](../docs/adr/0015-keep-every-point-of-a-captured-photo.md) |
| [`capture_trial.py`](capture_trial.py) | Measures captures with their foods named at several confidence quantiles, against each food's weight. | ADR 0015 |
