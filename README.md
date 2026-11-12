# Weighealthy

Estimate the mass and calories of each visible food on a dish from one or more photographs.

![Each food outlined on the Top-down View and listed with its grams and calories](docs/images/example_breakdown.png)

*A validation Dish with a typical error, estimated from nine photographs. The Raw Estimate is 262 g and 301 kcal; the Dish weighed 329 g and held 406 kcal.*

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

1. **Recognition** names the visible foods, such as tomato, lettuce and chicken, and maps each name to a Vocabulary entry.
2. **Segmentation** finds all food in every View with the prompt "food", divides it among the names from Recognition, and finds the Vessel and, for self-captured Dishes, the MCard.
3. **Reconstruction** recovers camera poses and depth from the View Set.
4. **Scale** converts the Reconstruction to meters using a Scale Anchor.
5. **Estimation** integrates each Food Item's height above the Support Surface into a volume, measured on the Top-down View's points while the other Views help reconstruct the scene. It then applies density and energy per gram from the Food Table. On Nutrition5k, a calibration fitted on training Dishes then corrects densities and Dish totals.
6. **Fusion** asks Qwen3.5-4B for the Dish totals from the Top-down View, the Direct Estimate, and weighs them against the measured totals. The weights are fitted on the same training Dishes, so fusion is used on Nutrition5k only.

The terms above are defined in [GLOSSARY.md](GLOSSARY.md). Design decisions are recorded in [docs/adr](docs/adr).

## Results

These are Nutrition5k's 401 complete test Dishes. Each cell is the mean absolute error per Dish, with that error as a percentage of the mean true value (206 g and 272 kcal) in brackets. The test split has been scored twice, each time after every choice was made on the validation split: first with v0.1.0, then with the Fused Estimate in v0.2.0.

### Second look: the Fused Estimate, v0.2.0

| Method | Photos | Mass | Energy |
|---|---|---|---|
| Pipeline fused with the Direct Estimate | Top-down and 8 side | **50.2 g (24.3%)** | **88.9 kcal (32.7%)** |
| Pipeline, measured totals only | Top-down and 8 side | 63.8 g (30.9%) | 120.1 kcal (44.2%) |
| Qwen3.5-4B Direct Estimate | Top-down | 77.8 g (37.7%) | 104.5 kcal (38.5%) |

Both pipeline rows use VGGT-Omega and a calibration fitted on the 2014 fit Dishes of the full training download, with Effective Density and corrections fitted by least absolute deviation. The Fused Estimate weighs the measured totals against Qwen3.5-4B's Direct Estimate from the Top-down View, with weights of 0.47 and 0.51 for mass and 0.37 and 0.54 for energy. One Dish failed because no food was recognized, and it counts as 0 g and 0 kcal.

Paired bootstrap comparisons, from `weighealthy compare`:

- Fusion lowers the errors of the measured totals by 13.6 g (95% CI 9.4 to 18.0) and 31.3 kcal (23.3 to 39.9).
- Against the Direct Estimate alone, the Fused Estimate's errors are 27.6 g (22.4 to 32.9) and 15.6 kcal (6.4 to 24.5) lower.

This is a second look at the same Dishes. The first look showed the Direct Estimate ahead on energy, which led to trying fusion on the validation split; see [ADR 0006](docs/adr/0006-fuse-the-measured-totals-with-the-direct-estimate.md). On the 215 validation Dishes the errors were 50.3 g and 89.5 kcal for the Fused Estimate, 65.5 g and 104.1 kcal for the measured totals, and 68.1 g and 114.7 kcal for the Direct Estimate.

The measured totals also improved on v0.1.0's 71.3 g and 128.5 kcal. The calibration now uses 2014 fit Dishes instead of 897, and its correction is fitted by least absolute deviation instead of least squares, because the metrics are mean absolute errors and a few Dishes with very large errors pulled the least-squares line. On the earlier validation split, the switch to least absolute deviation alone lowered the energy error from 119.5 to 108.8 kcal (95% CI of the difference -18.5 to -1.9).

### First look: v0.1.0

| Method | Photos | Mass | Energy |
|---|---|---|---|
| Pipeline with VGGT-Omega | Top-down and 8 side | **71.3 g (34.5%)** | 128.5 kcal (47.3%) |
| Pipeline with VGGT-1B | Top-down | 88.6 g (42.9%) | 141.3 kcal (52.0%) |
| Qwen3.5-4B asked for the totals | Top-down | 77.8 g (37.7%) | **104.5 kcal (38.5%)** |
| Qwen3.5-4B asked for the totals | Top-down and 3 side | 94.7 g (45.9%) | 125.1 kcal (46.1%) |

The pipeline rows are Calibrated Estimates, with Effective Density and a Dish-level linear correction fitted by least squares on 897 fit Dishes from a 1000-Dish sample of the training split. Raw Estimates, which use FAO/INFOODS densities only, have errors of 74.2 g and 160.7 kcal with nine photos, and 107.7 g and 187.0 kcal with the Top-down View alone. In both pipeline configurations one Dish failed because no food was recognized, and it counts as 0 g and 0 kcal.

Paired bootstrap comparisons, from `weighealthy compare`:

- Nine photos beat the Top-down View alone, with a mass error 17.4 g lower (95% CI 10.8 to 23.5) and an energy error 12.8 kcal lower (0.9 to 23.9). So the pipeline uses nine photos.
- Against Qwen's direct answer from the Top-down View, the pipeline's mass error is 6.5 g lower (95% CI -1.0 to 13.9), which is not a clear difference, and its energy error is 24.0 kcal higher (10.7 to 37.5).

Validation chose VGGT-Omega for nine photos: with calibration, its mass error was 67.5 g, against 83.9 g for VGGT-1B with the same photos and 85.5 g for VGGT-1B with the Top-down View alone. See [ADR 0001](docs/adr/0001-select-reconstruction-models-by-benchmark.md). The hand-run Claude and ChatGPT baselines use 50 of the test Dishes; see [Baselines](#baselines).

### Transfer to OmniFood8K

[OmniFood8K](https://yudongjian.github.io/OmniFood8K-food/) photographs Chinese dishes on one plate with six cameras above the table and weighs each dish. The pipeline runs on it as it comes from Nutrition5k, with densities fitted on the depth sensor's volumes. These are 400 samples of its training split (`configs/omnifood8k_validation.txt`), with mean true values of 190 g and 304 kcal. This table has not been run on its test split, which has been used only to compare recognizers and splits; see below.

| Method | Fitted on OmniFood8K | Mass | Energy |
|---|---|---|---|
| Pipeline, measured totals | nothing | 238.9 g (125.6%) | 280.4 kcal (92.3%) |
| Pipeline fused with the Direct Estimate, Nutrition5k weights | nothing | 118.3 g (62.2%) | 145.2 kcal (47.8%) |
| Qwen3.5-4B Direct Estimate | nothing | 88.9 g (46.8%) | 127.2 kcal (41.9%) |
| Pipeline, measured totals | one factor per total | **35.8 g (18.8%)** | 181.8 kcal (59.8%) |
| Qwen3.5-4B Direct Estimate | one factor per total | 62.4 g (32.8%) | **127.2 kcal (41.8%)** |

With nothing fitted, the scale comes from the cameras' quoted height of 50 cm and VGGT-Omega's focal length, and the measured mass is 2.2 times the true mass for the median plate. OmniFood8K shows nothing of known size, which is why real captures need an MCard. One factor per total, fitted on 100 other samples (`configs/omnifood8k_calibration.txt`) as a Rig constant would be, fixes the scale. The measured mass is then 26.6 g closer than the Direct Estimate given the same treatment (95% CI 19.2 to 33.7), and 7.1 g closer than a learned head trained on Nutrition5k (2.1 to 12.3); see [ADR 0009](docs/adr/0009-fix-a-new-setups-scale-with-one-factor.md).

Energy does not carry over: these dishes hold 1.70 kcal/g at the median, against 0.99 kcal/g from the Food Table, whose Nutrition5k ingredients leave out the oil of Chinese cooking.

### Recognition from a Menu

Recognition can also choose each food from a Menu: Vocabulary entries that are one food in one form share a Menu Item, and each OmniFood8K dish is an item of its own. A LoRA fine-tune of Qwen3.5-4B, trained for one pass on 5,039 OmniFood8K training plates and 1,989 Nutrition5k fit Dishes (`scripts/train_menu_recognizer.py`), learns to choose. It settles naming but not mass:

| Recognizer | Main food named, OmniFood8K test | Mass, Nutrition5k validation | Mass, OmniFood8K validation |
|---|---|---|---|
| Free naming, as shipped | 44.2% | 50.9 g | 40.1 g |
| Choosing from the Menu | 54.2% | 60.3 g | 38.9 g |
| Choosing from the Menu, fine-tuned | **94.3%** | 57.6 g | 39.0 g |
| True visible foods | 100% | 55.8 g | 40.4 g |

On the 2,351 OmniFood8K test plates, the fine-tuned model names the exact main dish on 91.8%, against 32.3% before fine-tuning. Mass here comes from one Reconstruction per Dish, a perfect card on Nutrition5k and one factor on OmniFood8K, with one density per Menu Item, so it differs from the tables above. Even true names leave mass error where it was: SAM 3 gives less than 5 ml to a quarter to a third of the named foods, and their volume is measured at a neighbor's density. So work on mass goes to the split between foods; see [ADR 0013](docs/adr/0013-name-foods-from-a-menu.md). The OmniFood8K test split has been used twice: for these names, and for the split below.

The split now has a second rule, `segmenter.split: softnorm`. Instead of keeping each name's detections above a score and giving the rest to the nearest, it gives every pixel of the food region to the name with the most evidence there, after scaling each name's evidence to its peak. On the validation plates it nearly halves the mass placed on the wrong OmniFood8K dish, from 0.364 to 0.188 of a plate's mass with the fine-tuned names, and lowers mass error by 1.2 to 7.2 g. On the 2,368 test plates, whose mass was scored here for the first time, that share falls from 0.553 to 0.300 and mass error from 43.3 to 41.7 g. The capture configurations use it; see [ADR 0014](docs/adr/0014-split-the-food-region-by-scaled-evidence.md).

### Real captures

[Food_Calibration_Test](https://huggingface.co/datasets/HenryZ07/Food_Calibration_Test) holds the first real captures: 19 Dishes on a table with an MCard beside them, each photographed five times with a phone and each food weighed. `configs/capture_mcard.yaml` measured them with the foods named. A cola in a clear cup is left out.

| Points kept | Calibration foods, 5 Dishes | Test plates, 13 Dishes |
|---|---|---|
| The more confident half of each View, as before | 62.1 g | 66.9 g (41%) |
| Every point | **14.0 g** | **36.7 g (23%)** |

A phone photo's table outscores its food, so keeping the more confident half of a View dropped about half of the food's points and left every plate too light. The calibration foods chose to keep every point, and `capture_mcard.yaml` now does. On the test plates, whose mean is 162 g, 6 of 13 then come within 20 g where none did.

Rice, chicken, melon, cucumber, scrambled eggs and mashed potatoes come out within 15 g with the packaged densities. The largest errors left are foods whose density is their food group's median, such as a pile of fries or a bun, and fillings that no View shows. The card's scale agreed across a Dish's photos, within 3.4% of the Dish's median for 95% of them. The Top-down View alone was 102.0 g off, and Qwen3.5-4B's Direct Estimate 195 g; see [ADR 0015](docs/adr/0015-keep-every-point-of-a-captured-photo.md).

Each food on these Dishes was weighed, so `weighealthy fit-densities` can fit their densities there: french fries come to 0.42 g/ml against the packaged 0.74, and buns to 0.14 against 0.30.

| Densities | Test plates, 13 Dishes | Within 20 g |
|---|---|---|
| Packaged | 36.7 g | 6 |
| Fitted, each plate left out of its own fit | **24.9 g** | 8 |
| Fitted on every Dish, the plate included | 17.3 g | 10 |

The left-out row is what to expect on a new plate. It is 11.8 g better than the packaged densities, with a 95% interval from 33.3 g better to 4.8 g worse over the plates' 8 independent groups, so 13 plates do not settle it. A density cannot fix the measurement itself: a Serving photographed again on a second plate measured a median 1.14 times more or less Food Volume, and about twice for cherry tomatoes and sliced mushrooms; see [ADR 0016](docs/adr/0016-fit-a-setups-densities-from-weighed-servings.md).

### Context and remaining errors

The Nutrition5k paper trains networks on its own training Dishes. From the overhead RGB image it reports 40.4 g (18.8%) and 70.6 kcal (26.1%), and 29.4 g (13.7%) and 41.3 kcal (16.5%) when it also reads the depth sensor. This pipeline fits only the calibration on Nutrition5k.

Most of the energy error of the measured totals comes from mass. On the validation split, multiplying the true mass by the pipeline's energy per gram would leave an energy error of 63.1 kcal.

In the training Dishes with the largest errors, three causes stood out:

- A topping is counted all the way down to the plate, because each column of the height grid goes to the food seen on top. In one Dish, parmesan was estimated at 486 g against 36 g.
- The density of the matched food can be far from the real one, as for egg whites.
- Recognition sometimes names a food wrongly.

Since v0.2.0 the Support Surface rests on the floor beside the food, where a raised rim had held it about a centimeter too high, and no longer sinks below the lowest point seen in a bowl; see [ADR 0008](docs/adr/0008-rest-the-support-on-the-floor-beside-the-food.md). On the validation split this lowers VGGT-Omega's measured-only mass error from 65.5 to 59.2 g (paired difference -6.4 g, 95% CI -10.4 to -2.4), while the Fused Estimate barely changes, at 49.6 against 50.3 g. The test split has not been scored with this change.

Splitting a stacked column between the foods in it was also tried, and it did not help. On Nutrition5k most apparent layers are mixed foods that segmentation splits into patches, so each column still goes to the food on top; see [ADR 0010](docs/adr/0010-keep-whole-columns-for-the-food-on-top.md).

Food is measured on the Top-down View's points, because side Views' points widen and raise it once the scale is true. With a perfect card, a lateral scale fitted per Dish to the depth sensor, nine-View Food Volume was 1.46 times the sensor's on the validation split and the Top-down View's 0.97. With densities fitted on sensor volumes and nothing else fitted, the mass error fell from 93.1 to 50.0 g; see [ADR 0012](docs/adr/0012-measure-food-on-the-top-down-views-points.md). The Rig scale had hidden this: it aligns depth, and VGGT-Omega places the scene about 10% too far for its size, so the Rig scale shrank each Dish by about as much as side Views widened it. With the Rig scale and calibration, Nutrition5k results barely change: 57.3 against 59.2 g for the measured totals, and 49.1 against 49.6 g for the Fused Estimate. The test split has not been scored with this change.

## Setup

Inference needs Python 3.12 and a CUDA 12.8 GPU. Unit tests need neither.

```bash
conda create -n weighealthy python=3.12
conda activate weighealthy
pip install -r requirements.txt -e .
```

`requirements-benchmark.txt` adds the models that only the benchmark uses. Its first lines show one more command for Depth Anything 3.

`requirements-train.txt` adds what fine-tuning and scoring the Menu recognizer need; see [ADR 0013](docs/adr/0013-name-foods-from-a-menu.md).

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

[Nutrition5k](https://github.com/google-research-datasets/Nutrition5k) downloads over anonymous HTTPS and resumes if stopped. The test split takes about 13 GB and the training split about 63 GB.

```bash
export WEIGHEALTHY_DATA=/workspace/datasets/nutrition5k
weighealthy data download --split depth_test_ids --split depth_train_ids
```

[OmniFood8K](https://yudongjian.github.io/OmniFood8K-food/) is one 2.7 GB zip on Google Drive, linked from its project page, under CC BY-NC 4.0. Unpack it anywhere; commands take the folder that holds `8036/`.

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

This prints the mass and energy, then each food's Food Volume, the density it took and its mass, and writes `breakdown.png` and `estimate.json`. Use `configs/capture_mcard_single.yaml` to estimate from `top.jpg` alone. The command stops with an error if it cannot measure the card. `--fallback-metric` uses a metric model's own scale instead, which is rough at this distance; see [the benchmark record](docs/adr/0001-select-reconstruction-models-by-benchmark.md).

To name the foods yourself instead of having Qwen3.5-4B recognize them, repeat `--food`:

```bash
weighealthy estimate --config configs/capture_mcard.yaml --capture captures/lunch --output out/lunch \
    --food "white rice" --food "scrambled eggs"
```

SAM 3 finds each food by its name, and the name's Vocabulary entry gives its density, so name the food in English as it sits on the Vessel. Qwen3.5-4B does not load when the foods are given, unless the configuration asks for a Direct Estimate. Names matter: with a perfect card on the validation split, single-food Dishes whose main food was recognized were off by a median 13% in mass, and the others by 33%, or by 16% once given their true names.

With true-size cards pasted onto 95 Nutrition5k validation photos, the card gives VGGT-Omega's scale within 0.7% for the median Dish. Measured from the Top-down View's points, VGGT-Omega with nine Views then matches the depth sensor: 26.4 g against 29.0 g of mass error, with sensor-fitted densities and nothing fitted to the model. The pipeline measures food on the Top-down View's points, so `capture_mcard.yaml` no longer reads the 1.6 times too much Food Volume that every View's points gave; see [ADR 0012](docs/adr/0012-measure-food-on-the-top-down-views-points.md). `capture_mcard_single.yaml` stretches VGGT-1B's Reconstruction to the photo's EXIF focal length, since VGGT-1B draws food too tall. See [ADR 0011](docs/adr/0011-fix-the-card-scale-and-the-focal-length-for-captures.md). The first photos of a real card are under [Real captures](#real-captures).

Both capture configurations take those sensor-fitted densities (`estimation.densities: sensor`), because the card gives food its true size. On the 74 pasted-card Dishes of ADR 0011's table, `capture_mcard.yaml`'s geometry has a mass error of 26.4 g with them against 40.3 g with literature densities (-13.9 g, 95% CI -21.7 to -7.2), and its median Dish is off by 16% against 26%. For `capture_mcard_single.yaml` the difference is not clear (+5.4 g, -5.9 to 20.3), since VGGT-1B's single View reads food too large, so use `capture_mcard.yaml` when accuracy matters. With a perfect card on all 215 validation Dishes, the sensor-fitted densities give 50.0 g against 61.6 g. Foods that Nutrition5k serves in bowls, such as yogurt, oatmeal and cottage cheese, reach the densities' cap of 1.6 g/ml, because the bowl hides much of their volume, so their mass in another bowl is unreliable.

They also split the food region by `segmenter.split: softnorm`, which gives each pixel to the food with the most scaled SAM 3 evidence, so a food the text prompt scores weakly keeps its own region instead of losing it to a neighbor. On plates of several dishes this matters most; see [ADR 0014](docs/adr/0014-split-the-food-region-by-scaled-evidence.md).

To score many Dishes, add `captures/labels.csv` with the columns `dish_id,mass_g,energy_kcal`, weighing each Dish on a kitchen scale:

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

`weighealthy estimate` loads the models on every run. `weighealthy serve` loads them once and estimates each upload on them, behind a web page:

```bash
pip install -r requirements-demo.txt
weighealthy serve --config configs/capture_mcard.yaml --output runs/demo
```

Add `--densities densities.json` to weigh with [densities fitted on your own foods](#fit-densities-for-your-own-foods).

Open `http://127.0.0.1:8000` on a laptop or a phone. The page works in two steps and then shows the result:

- **Add the photos.** Choose the photo from above and the side photos, or drop all of them on the page at once: the first by name becomes the photo from above, and any side photo can be made the one from above. A photo the browser cannot read, such as a HEIC file outside Safari, is marked before anything is sent.
- **Name the foods.** Type each food and pick it from the Vocabulary's suggestions, or leave the field empty to have the foods recognized. A name outside the Vocabulary is marked, since it takes a similar food's density. The names of earlier Dishes are offered again.
- **The result.** The Dish's mass, then each food with its Food Volume, density and mass, numbered and coloured like its marker on the overlay. From there, change the foods and weigh the same photos again, or start another Dish. If the Dish could not be measured, the page says what to change in the photos.

Each upload is kept under `runs/demo/` as a capture folder with its `estimate.json` and `breakdown.jpg`. Photos are saved upright and no longer than 2048 px, the size the first real captures were measured at, and the page shrinks them to that as they are chosen.

On those captures and one RTX 4090, a Dish takes about 5 s with its foods named and 8 to 9 s when Qwen3.5-4B recognizes them; the first Dish after starting takes longer. The models load in about 25 s and hold 23 GB of GPU memory. `--no-recognize` leaves out the vision-language model, which brings that to 10 GB, and every Dish's foods must then be named.

The service listens on its own machine only, and nothing asks who is uploading. To use a GPU machine from a laptop, forward a port over SSH instead of opening the service to a network:

```bash
ssh -L 8000:127.0.0.1:8000 gpu-host
```

A program can send the photos itself and read the same answer as JSON:

```bash
curl -F top=@captures/lunch/top.jpg -F sides=@captures/lunch/views/01.jpg \
    -F sides=@captures/lunch/views/02.jpg -F "foods=white rice, scrambled eggs" \
    http://127.0.0.1:8000/estimate
```

### Reproduce the Nutrition5k experiments

Each step uses only the data it names, and the test split runs only after every choice is made.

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

### Transfer to OmniFood8K

Nothing is fitted on OmniFood8K except the one-factor step. Densities come from the depth sensor's Nutrition5k run, which [ADR 0007](docs/adr/0007-work-on-the-volume-model-not-the-reconstruction.md) shows how to make.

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

### Baselines

Claude and ChatGPT are run by hand. Export a fixed sample of test Dishes, paste each Dish's images and `prompt.txt` into a chat, and record the answers in `results.csv`:

```bash
weighealthy baseline export --output runs/baseline_kit --dishes 50
weighealthy baseline evaluate --results runs/baseline_kit/results.csv \
    --compare-run runs/nutrition5k/multi_view_omega_fused_test \
    --calibration runs/nutrition5k/multi_view_omega_fused_fit/calibration.json \
    --compare-run runs/nutrition5k/single_view_test \
    --calibration runs/nutrition5k/single_view_fit/calibration.json
```

The vision-language model's Direct Estimate can also be scored on its own, with no geometry:

```bash
weighealthy baseline vlm --config configs/multi_view.yaml --split test --output runs/nutrition5k/qwen_direct_multi
weighealthy baseline vlm --config configs/single_view.yaml --split test --output runs/nutrition5k/qwen_direct_single
weighealthy evaluate --run-dir runs/nutrition5k/qwen_direct_multi
```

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
- Densities in `resources/food_groups.yaml` come from the FAO/INFOODS Density Database v2.0. Those in `resources/sensor_densities.json` are fitted on Nutrition5k's depth sensor; `weighealthy.estimation.food_table` says how to remake them.
- Model weights carry their own licenses, listed in the table above. Several restrict commercial use.
