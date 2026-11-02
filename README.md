# Weighealthy

Estimate the mass and calories of each visible food on a dish from one or more photographs.

![Target output: each food outlined and listed with its grams and calories](docs/images/teaser.png)

*Target output. The values in this figure are illustrative.*

## How it works

```mermaid
flowchart LR
    views[Views] --> recognition[Recognition<br/>Qwen3.5-4B]
    recognition --> segmentation[Segmentation<br/>SAM 3]
    views --> segmentation
    views --> reconstruction[Reconstruction<br/>VGGT-1B]
    reconstruction --> anchor[Scale Anchor<br/>Rig or MCard]
    segmentation --> anchor
    anchor --> volume[Food Volume<br/>height above the Support Surface]
    volume --> nutrition[Mass and calories<br/>Food Table]
```

1. **Recognition** names the visible foods, such as tomato, lettuce and chicken, and maps each name to a Vocabulary entry.
2. **Segmentation** finds all food in every View with the prompt "food", divides it among the names from Recognition, and finds the Vessel and, for self-captured Dishes, the MCard.
3. **Reconstruction** recovers camera poses and depth from the View Set.
4. **Scale** converts the Reconstruction to meters using a Scale Anchor.
5. **Estimation** integrates each Food Item's height above the Support Surface into a volume, then applies density and energy per gram from the Food Table.

The terms above are defined in [GLOSSARY.md](GLOSSARY.md). Design decisions are recorded in [docs/adr](docs/adr).

## Setup

Inference needs Python 3.12 and a CUDA 12.8 GPU. Unit tests need neither.

```bash
conda create -n weighealthy python=3.12
conda activate weighealthy
pip install -r requirements.txt -e .
```

`requirements-benchmark.txt` adds the models that only the benchmark uses. Its first lines show one more command for Depth Anything 3.

### Model weights

Configurations read weights from `$WEIGHEALTHY_MODELS/<model name>`.

| Stage | Model | License | Access |
|---|---|---|---|
| Recognition | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | Apache-2.0 | Open |
| Segmentation | [`facebook/sam3`](https://huggingface.co/facebook/sam3) | SAM License | Request access on Hugging Face |
| Reconstruction | [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B) | CC BY-NC 4.0 | Open |
| Reconstruction, alternative | [`facebook/VGGT-Omega`](https://huggingface.co/facebook/VGGT-Omega), `vggt_omega_1b_512.pt` | FAIR Noncommercial Research | Request access on Hugging Face |
| Benchmark only | [`yyfz233/Pi3X`](https://huggingface.co/yyfz233/Pi3X) | CC BY-NC 4.0 | Open |
| Benchmark only | [`depth-anything/DA3NESTED-GIANT-LARGE-1.1`](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) | CC BY-NC 4.0 | Open |

```bash
export WEIGHEALTHY_MODELS=/workspace/models
scripts/download_models.sh Qwen/Qwen3.5-4B facebook/VGGT-1B facebook/sam3 facebook/VGGT-Omega:vggt_omega_1b_512.pt
```

Gated models need `hf auth login` first. Where Hugging Face is unreachable, set `HF_ENDPOINT=https://hf-mirror.com` for the open models. The script does not send your token to a mirror, so fetch gated models on a machine with direct access and copy their directories over.

### Data

[Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) downloads over anonymous HTTPS and resumes if stopped. The test split takes about 13 GB and the training split about 63 GB.

```bash
export WEIGHEALTHY_DATA=/workspace/datasets/nutrition5k
weighealthy data download --split depth_test_ids --split depth_train_ids
```

## Usage

### Estimate your own Dish

Photograph the Dish with an MCard lying flat beside the Vessel:

```
captures/lunch/top.jpg           Top-down View
captures/lunch/views/*.jpg       Side Views
```

```bash
weighealthy estimate --config configs/capture_mcard.yaml --capture captures/lunch --output out/lunch
```

This writes `breakdown.png` and `estimate.json`. Use `configs/capture_mcard_single.yaml` to estimate from `top.jpg` alone. The command stops with an error if it cannot measure the card. `--fallback-metric` uses a metric model's own scale instead, which is rough at this distance; see [the benchmark record](docs/adr/0001-select-reconstruction-models-by-benchmark.md).

To score many Dishes, add `captures/labels.csv` with the columns `dish_id,mass_g,energy_kcal`, weighing each Dish on a kitchen scale:

```bash
weighealthy run --config configs/capture_mcard.yaml --captures captures --output runs/captures
weighealthy evaluate --run-dir runs/captures --captures captures
```

### Reproduce the Nutrition5k experiments

Each step uses only the data it names, and the test split runs once, after every choice is made.

```bash
# 1. Compare reconstruction models on fixed Dishes and measure the Rig constants for configs/.
weighealthy benchmark reconstruction --output runs/benchmark --dish-list configs/benchmark_dishes.txt \
    --model vggt=$WEIGHEALTHY_MODELS/VGGT-1B --side-views 0 --side-views 8

# 2. Fit each configuration's calibration and score it on the validation split, across GPUs 0 to 2.
scripts/run_config.sh configs/multi_view.yaml runs/nutrition5k "0 1 2" fit val
scripts/run_config.sh configs/multi_view_omega.yaml runs/nutrition5k "0 1 2" fit val
scripts/run_config.sh configs/single_view.yaml runs/nutrition5k "0 1 2" fit val

# 3. Run the configurations chosen on validation mass MAE% on the test split and compare them.
scripts/run_config.sh configs/multi_view.yaml runs/nutrition5k "0 1 2" test
scripts/run_config.sh configs/single_view.yaml runs/nutrition5k "0 1 2" test
weighealthy compare --run-a runs/nutrition5k/multi_view_test --run-b runs/nutrition5k/single_view_test
```

Runs resume where they stopped. Recognition and segmentation results are cached, so configurations that differ only in Reconstruction reuse them. Delete the cache after changing either stage's code.

Metrics follow Nutrition5k's `compute_eval_statistics.py`: MAE and MAE as a percentage of the mean ground truth. A Dish that fails counts as an Estimate of zero and is reported in the failure rate. Pass `--calibration` to `evaluate` to score the Calibrated Estimate.

### Baselines

Claude and ChatGPT are run by hand. Export a fixed sample of test Dishes, paste each Dish's images and `prompt.txt` into a chat, and record the answers in `results.csv`:

```bash
weighealthy baseline export --output runs/baseline_kit --dishes 50
weighealthy baseline evaluate --results runs/baseline_kit/results.csv --compare-run runs/multi_view_test
```

The vision-language model can also estimate Dish totals directly, with no geometry:

```bash
weighealthy baseline vlm --config configs/multi_view.yaml --split test --output runs/qwen_direct
```

## Modules

Each module sits behind a small interface, so models can be swapped through configuration and tests can replace them with fakes.

| Module | Responsibility |
|---|---|
| [`domain.py`](src/weighealthy/domain.py) | Core types shared by every stage |
| [`data/`](src/weighealthy/data) | Nutrition5k labels, downloads and Side View selection; self-captured Dishes; Scan Chains |
| [`recognition/`](src/weighealthy/recognition) | `Recognizer` interface, Qwen3.5 model, Vocabulary matching |
| [`segmentation/`](src/weighealthy/segmentation) | `Segmenter` interface, SAM 3 model, Food Mask merging |
| [`reconstruction/`](src/weighealthy/reconstruction) | `Reconstructor` interface, model adapters, image preparation, camera geometry |
| [`scale/`](src/weighealthy/scale) | `ScaleAnchor` interface with MCard, Rig, model-metric and fallback anchors |
| [`estimation/`](src/weighealthy/estimation) | Labeled points, Support Surface, Food Volume, Food Table, nutrition |
| [`pipeline/`](src/weighealthy/pipeline) | Configuration, stage orchestration, stage cache |
| [`experiments/`](src/weighealthy/experiments) | Splits, resumable runs, calibration, reconstruction benchmark |
| [`evaluation/`](src/weighealthy/evaluation) | Metrics, paired comparison, result tables |
| [`baselines/`](src/weighealthy/baselines) | Hand-run baseline kit and direct vision-language baseline |
| [`viz/`](src/weighealthy/viz) | Teaser-style overlay and result panel |
| [`resources/`](src/weighealthy/resources) | Packaged Food Table data |
| [`cli.py`](src/weighealthy/cli.py) | The `weighealthy` command |

## Nutrition5k details the data module handles

- The four side cameras each sweep 90 degrees but barely move during the first half of a video, so frames are selected by accumulated optical flow.
- Videos are raw H.264 with about 30 to 50 frames per camera. The last frame is often damaged, so it is dropped and smeared frames are filtered out.
- Side cameras were mounted upside down until early July 2019. Those frames are rotated upright, as measured by `scripts/audit_side_orientation.py`.
- The overhead sensor is a RealSense D435 with a color focal length of about 615 pixels. The per-pixel area in the Nutrition5k paper implies 465, which does not fit its 4:3 images.
- Some Dishes lack videos or a top-down capture. Experiments use complete Dishes: 401 in the test split.
- Consecutive Dishes are often the same Vessel with one more item. Validation holds out whole Scan Chains to avoid leakage.

## Development

```bash
pip install -r requirements-dev.txt -e .
pre-commit install
ruff check . && ruff format --check . && pytest
```

Branch and commit conventions are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Sources and licenses

- Nutrition5k: Thames et al., *Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food*, CVPR 2021. CC BY 4.0. Nutrition values in `resources/food_nutrition.csv` come from its ingredient table.
- Densities in `resources/food_groups.yaml` come from the FAO/INFOODS Density Database v2.0.
- Model weights carry their own licenses, listed in the table above. Several restrict commercial use.
