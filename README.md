# Weighealthy

[![CI](https://github.com/HarryFang30/Weighealthy/actions/workflows/ci.yml/badge.svg)](https://github.com/HarryFang30/Weighealthy/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

Estimate the mass and calories of each visible food on a dish from one or more photographs.

![Each food outlined on the Top-down View and listed with its grams and calories](docs/images/example_breakdown.png)

*A validation Dish with a typical error, estimated from nine photographs. The Raw Estimate is 262 g and 301 kcal; the Dish weighed 329 g and held 406 kcal.*

## Contents

- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Setup](#setup)
- [Usage](#usage)
- [Configurations](#configurations)
- [Modules](#modules)
- [Documentation](#documentation)
- [Development](#development)
- [Sources and licenses](#sources-and-licenses)

## Results at a glance

Mean absolute error per Dish, with that error over the mean true value in brackets.

| Data | Dishes | Method | Mass | Energy |
|---|---|---|---|---|
| Nutrition5k, test split | 401 | Pipeline fused with the Direct Estimate, nine photos | **50.2 g (24.3%)** | **88.9 kcal (32.7%)** |
| | | Pipeline, measured totals only | 63.8 g (30.9%) | 120.1 kcal (44.2%) |
| | | Qwen3.5-4B Direct Estimate | 77.8 g (37.7%) | 104.5 kcal (38.5%) |
| OmniFood8K, transfer with one factor per total | 400 | Pipeline, measured totals | **35.8 g (18.8%)** | 181.8 kcal (59.8%) |
| Real phone captures with an MCard | 13 | Foods named, packaged densities | 36.7 g (23%) | not labeled |
| | | Foods named, densities fitted on weighed Servings | **24.9 g (15%)** | not labeled |

- **Nutrition5k.** Fusing the measured totals with the Direct Estimate lowers their errors by 13.6 g and 31.3 kcal, and the Fused Estimate beats the Direct Estimate alone by 27.6 g and 15.6 kcal.
- **Chat models.** On 50 of the test Dishes, the Fused Estimate's mass error is 49.8 g, Claude Opus 5.5's with nine photos 51.1 g and ChatGPT's 62.8 g. No chat model differs clearly from the pipeline on 50 Dishes.
- **OmniFood8K.** Nothing but one factor per total is fitted on it. The measured mass is then 26.6 g closer than the Direct Estimate given the same factor. Energy does not carry over, since the Food Table leaves out the oil of Chinese cooking.
- **Real captures.** Five phone photos and a card beside the plate. With each plate left out of its own density fit, 8 of 13 plates come within 20 g. A Serving photographed again on a second plate measured a median 1.14 times more or less Food Volume, which is what limits mass next.
- **The demo service** estimates a Dish in about 5 s with its foods named, on one RTX 4090.

[docs/results.md](docs/results.md) holds every table, the comparisons with their intervals, how each test split was used, and what limits each number.

## How it works

```mermaid
flowchart LR
    views[Views] --> recognition[Recognition<br/>Qwen3.5-4B]
    recognition --> segmentation[Segmentation<br/>SAM 3]
    views --> segmentation
    views --> reconstruction[Reconstruction<br/>VGGT-Omega or VGGT-1B]
    reconstruction --> anchor[Scale Anchor<br/>Rig or MCard]
    segmentation --> anchor
    anchor --> volume[Food Volume<br/>height above the Support Surface]
    volume --> nutrition[Mass and calories<br/>Food Table]
    views --> direct[Direct Estimate<br/>Qwen3.5-4B]
    nutrition --> fusion[Fused Estimate<br/>calibration]
    direct --> fusion
```

1. **Recognition** names the visible foods, such as tomato, lettuce and chicken, and maps each name to a Vocabulary entry. The foods can also be named by hand.
2. **Segmentation** finds all food in every View with the prompt "food", divides it among the names from Recognition, and finds the Vessel and, for self-captured Dishes, the MCard.
3. **Reconstruction** recovers camera poses and depth from the View Set.
4. **Scale** converts the Reconstruction to meters using a Scale Anchor: the MCard for a capture, the Rig's constant on Nutrition5k.
5. **Estimation** integrates each Food Item's height above the Support Surface into a volume, measured on the Top-down View's points while the other Views help reconstruct the scene. It then applies density and energy per gram from the Food Table. On Nutrition5k, a calibration fitted on training Dishes then corrects densities and Dish totals.
6. **Fusion** asks Qwen3.5-4B for the Dish totals from the Top-down View, the Direct Estimate, and weighs them against the measured totals. The weights are fitted on the same training Dishes, so fusion is used on Nutrition5k only.

The terms above are defined in [GLOSSARY.md](GLOSSARY.md). Design decisions are recorded in [docs/adr](docs/adr/README.md).

## Setup

Inference needs Python 3.12 and a CUDA 12.8 GPU. Unit tests need neither.

```bash
conda create -n weighealthy python=3.12
conda activate weighealthy
pip install -r requirements.txt -e .
```

| Requirements file | Adds |
|---|---|
| `requirements.txt` | The full GPU environment for inference |
| `requirements-core.txt` | The package's own dependencies, enough for the unit tests |
| `requirements-demo.txt` | The demo service |
| `requirements-benchmark.txt` | The models that only the reconstruction benchmark compares. Its first lines show one more command for Depth Anything 3. |
| `requirements-train.txt` | Fine-tuning and scoring the Menu recognizer |
| `requirements-dev.txt` | Tests and lint |

### Model weights

Configurations read weights from `$WEIGHEALTHY_MODELS/<model name>`.

| Stage | Model | License | Access |
|---|---|---|---|
| Recognition | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | Apache-2.0 | Open |
| Segmentation | [`facebook/sam3`](https://huggingface.co/facebook/sam3) | SAM License | Request access on Hugging Face |
| Reconstruction, several Views | [`facebook/VGGT-Omega`](https://huggingface.co/facebook/VGGT-Omega), `vggt_omega_1b_512.pt` | FAIR Noncommercial Research | Request access on Hugging Face |
| Reconstruction, Top-down View only | [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B) | CC BY-NC 4.0 | Open |
| Benchmark only | [`yyfz233/Pi3X`](https://huggingface.co/yyfz233/Pi3X) | CC BY-NC 4.0 | Open |
| Benchmark only | [`depth-anything/DA3NESTED-GIANT-LARGE-1.1`](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) | CC BY-NC 4.0 | Open |

```bash
export WEIGHEALTHY_MODELS=/workspace/models
scripts/download_models.sh Qwen/Qwen3.5-4B facebook/VGGT-1B facebook/sam3 facebook/VGGT-Omega:vggt_omega_1b_512.pt
```

Gated models need `hf auth login` first. Where Hugging Face is unreachable, set `HF_ENDPOINT=https://hf-mirror.com` for the open models. The script does not send your token to a mirror, so fetch gated models on a machine with direct access and copy their directories over.

### Data

Estimating your own Dishes needs no dataset. The experiments use two:

- [Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) downloads over anonymous HTTPS and resumes if stopped. The test split takes about 13 GB and the training split about 63 GB.

  ```bash
  export WEIGHEALTHY_DATA=/workspace/datasets/nutrition5k
  weighealthy data download --split depth_test_ids --split depth_train_ids
  ```

- [OmniFood8K](https://yudongjian.github.io/OmniFood8K-food/) is one 2.7 GB zip on Google Drive, linked from its project page, under CC BY-NC 4.0. Unpack it anywhere; commands take the folder that holds `8036/`.

## Usage

### Estimate your own Dish

Photograph the Dish with an MCard lying flat beside the Vessel, as [docs/capture.md](docs/capture.md) describes:

```
captures/lunch/top.jpg           Top-down View
captures/lunch/views/*.jpg       Side Views
```

```bash
weighealthy estimate --config configs/capture_mcard.yaml --capture captures/lunch --output out/lunch
```

This prints the mass and energy, then each food's Food Volume, the density it took and its mass, and writes `breakdown.png` and `estimate.json`. The command stops with an error if it cannot measure the card. `--fallback-metric` uses a metric model's own scale instead, which is rough at this distance.

To name the foods yourself instead of having Qwen3.5-4B recognize them, repeat `--food`:

```bash
weighealthy estimate --config configs/capture_mcard.yaml --capture captures/lunch --output out/lunch \
    --food "white rice" --food "scrambled eggs"
```

SAM 3 finds each food by its name, and the name's Vocabulary entry gives its density, so name the food in English as it sits on the Vessel. Naming the foods is the more accurate way: on the first real captures, recognition named a filled bun a burger, which takes more than three times a bun's density.

### Score your captures

Add `captures/labels.csv` with the columns `dish_id,mass_g,energy_kcal`, weighing each Dish on a kitchen scale:

```bash
weighealthy run --config configs/capture_mcard.yaml --captures captures --output runs/captures
weighealthy evaluate --run-dir runs/captures --captures captures
```

### Fit densities for your own foods

The packaged densities were measured on Nutrition5k's foods. To measure your own, weigh each food before it goes on the Vessel, photograph the Dish as above, and list the weights in `captures/foods.csv`, one row per food:

```
dish_id,food,grams,names
fries_1,fries,75.3,french fries
lunch,rice,51.1,
lunch,melon,81.4,cantaloupe;honeydew melon
```

`names` holds the names the food is given to the pipeline under, separated by semicolons. Left empty, it is `food` with spaces for underscores. A Dish can hold one food or several.

```bash
weighealthy fit-densities --config configs/capture_mcard.yaml --captures captures --output densities.json
weighealthy estimate --config configs/capture_mcard.yaml --capture captures/lunch --output out/lunch \
    --food rice --food "french fries" --densities densities.json
```

A food's density is its grams divided by the Food Volume measured for it, and its Vocabulary entry takes the median over the Dishes it was weighed on. `--densities` gives the file to `estimate` and `serve`, where its entries replace the configuration's. The densities hold for the configuration they were fitted with and for food served the same way.

The command prints each fitted density beside the packaged one, and each Dish's mass with the packaged densities, with the fitted ones, and with the Dish left out of its own fit. The last is what to expect on a new Dish, and it says something only for a food weighed as two or more Servings, so weigh three of each. A second photo set of the same Serving is left out together with the first. A Serving that comes out above 1.6 g/ml is not used, since most of it was hidden, and a fitted density above 1.2 g/ml is flagged for the same reason.

### Run the demo service

`weighealthy serve` loads the models once and estimates each upload on them, behind a web page for a laptop or a phone:

```bash
pip install -r requirements-demo.txt
weighealthy serve --config configs/capture_mcard.yaml --output runs/demo
```

Open `http://127.0.0.1:8000`, add the photos, name the foods or leave them to be recognized, and read each food's Food Volume, density and mass beside the overlay. Add `--densities densities.json` to weigh with [densities fitted on your own foods](#fit-densities-for-your-own-foods).

[docs/demo.md](docs/demo.md) covers the page, the options, time and memory, reaching a GPU machine over SSH, and the HTTP interface.

### Reproduce the experiments

[docs/experiments.md](docs/experiments.md) gives the commands for the Nutrition5k results, the transfer to OmniFood8K and the baselines, and points to the record that holds the commands of each later experiment.

## Configurations

| Configuration | For | Photos | Reconstruction | Scale Anchor |
|---|---|---|---|---|
| [`capture_mcard.yaml`](configs/capture_mcard.yaml) | Your own Dishes | Top-down and the Side Views in `views/` | VGGT-Omega | MCard |
| [`capture_mcard_single.yaml`](configs/capture_mcard_single.yaml) | Your own Dishes from one photo | Top-down | VGGT-1B, stretched to the EXIF focal length | MCard |
| [`multi_view_omega_fused.yaml`](configs/multi_view_omega_fused.yaml) | Nutrition5k, the reported result | Top-down and 8 side | VGGT-Omega | Rig |
| [`multi_view_omega.yaml`](configs/multi_view_omega.yaml) | Nutrition5k, without the Direct Estimate | Top-down and 8 side | VGGT-Omega | Rig |
| [`multi_view.yaml`](configs/multi_view.yaml) | Nutrition5k, compared on validation | Top-down and 8 side | VGGT-1B | Rig |
| [`single_view.yaml`](configs/single_view.yaml) | Nutrition5k from one photo | Top-down | VGGT-1B | Rig |
| [`sensor_depth.yaml`](configs/sensor_depth.yaml) | Diagnosis: the depth sensor as geometry | Top-down | Depth sensor | Metric |
| [`omnifood8k_omega_fused.yaml`](configs/omnifood8k_omega_fused.yaml) | OmniFood8K transfer | Six cameras | VGGT-Omega | Camera height |

Use `capture_mcard.yaml` when accuracy matters: on the first real captures the Top-down View alone was 102.0 g off where five photos were 36.7 g off. The `.txt` files in `configs/` list the fixed Dishes of the benchmark and of the OmniFood8K samples.

## Modules

Each module sits behind a small interface, so models can be swapped through configuration and tests can replace them with fakes.

| Module | Responsibility |
|---|---|
| [`domain.py`](src/weighealthy/domain.py) | Core types shared by every stage |
| [`data/`](src/weighealthy/data) | Nutrition5k labels, downloads and Side View selection; OmniFood8K plates; self-captured Dishes with their EXIF focal length and weighed foods; Scan Chains |
| [`recognition/`](src/weighealthy/recognition) | `Recognizer` and `DirectEstimator` interfaces, Qwen3.5 model, Vocabulary matching, recognition from a Menu and its training examples |
| [`segmentation/`](src/weighealthy/segmentation) | `Segmenter` interface, SAM 3 model, Food Mask merging |
| [`reconstruction/`](src/weighealthy/reconstruction) | `Reconstructor` interface, model adapters, the depth sensor for diagnosis, image preparation, camera geometry, focal length correction |
| [`scale/`](src/weighealthy/scale) | `ScaleAnchor` interface with MCard (measured by its corners), Rig, camera-height, model-metric and fallback anchors |
| [`estimation/`](src/weighealthy/estimation) | Labeled points, Support Surface, Food Volume, Food Table, nutrition |
| [`pipeline/`](src/weighealthy/pipeline) | Configuration, stage orchestration, stage cache |
| [`experiments/`](src/weighealthy/experiments) | Splits, resumable runs, calibration and fusion, densities fitted on weighed Servings, reconstruction benchmark, recognition scores |
| [`evaluation/`](src/weighealthy/evaluation) | Metrics, per-food scores, paired comparison, result tables |
| [`baselines/`](src/weighealthy/baselines) | Hand-run baseline kit and direct vision-language baseline |
| [`viz/`](src/weighealthy/viz) | Teaser-style overlay and result panel; the report a person reads |
| [`demo/`](src/weighealthy/demo) | The demo service: uploads stored as captures, one loaded pipeline, the web page's requests |
| [`resources/`](src/weighealthy/resources) | Packaged Food Table data and the demo service's page |
| [`cli.py`](src/weighealthy/cli.py) | The `weighealthy` command |

Outside the package, [`configs/`](configs) holds the configurations, [`scripts/`](scripts/README.md) the experiment drivers, and [`tests/`](tests) the unit tests, which mirror the package's layout.

## Documentation

| Document | Holds |
|---|---|
| [docs/results.md](docs/results.md) | Every reported number, by dataset, and how each test split was used |
| [docs/experiments.md](docs/experiments.md) | The commands that reproduce the results |
| [docs/capture.md](docs/capture.md) | How to photograph a Dish with an MCard and label it |
| [docs/demo.md](docs/demo.md) | The demo service, its page and its HTTP interface |
| [docs/adr](docs/adr/README.md) | The design decisions, each with what was measured to make it |
| [GLOSSARY.md](GLOSSARY.md) | The project's terms, used the same way in code and documents |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each version |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Branch, commit, check and release conventions |

## Development

```bash
pip install -r requirements-dev.txt -e .
pre-commit install
ruff check . && ruff format --check . && pytest
```

Unit tests replace every model with a fake, so they run without a GPU. Branch and commit conventions are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Sources and licenses

- Nutrition5k: Thames et al., *Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food*, CVPR 2021. CC BY 4.0. Nutrition values in `resources/food_nutrition.csv` come from its ingredient table.
- Densities in `resources/food_groups.yaml` come from the FAO/INFOODS Density Database v2.0. Those in `resources/sensor_densities.json` are fitted on Nutrition5k's depth sensor; `weighealthy.estimation.food_table` says how to remake them.
- Model weights carry their own licenses, listed in the table above. Several restrict commercial use.
