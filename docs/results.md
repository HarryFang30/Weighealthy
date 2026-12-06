# Results

Every number the project reports, by dataset, with the configuration that gave it and the record that explains it. Errors are mean absolute errors per Dish. A percentage in brackets is that error over the mean true value.

- [Summary](#summary)
- [How the test data was used](#how-the-test-data-was-used)
- [Nutrition5k](#nutrition5k)
- [OmniFood8K](#omnifood8k)
- [Captures with an MCard](#captures-with-an-mcard)
- [The demo service](#the-demo-service)

## Summary

| Data | Dishes | Method | Mass | Energy |
|---|---|---|---|---|
| Nutrition5k, test split | 401 | Fused Estimate, nine photos | **50.2 g (24.3%)** | **88.9 kcal (32.7%)** |
| | | Measured totals, nine photos | 63.8 g (30.9%) | 120.1 kcal (44.2%) |
| | | Qwen3.5-4B Direct Estimate, one photo | 77.8 g (37.7%) | 104.5 kcal (38.5%) |
| OmniFood8K, training samples | 400 | Measured totals, one factor per total | **35.8 g (18.8%)** | 181.8 kcal (59.8%) |
| | | Qwen3.5-4B Direct Estimate, one factor per total | 62.4 g (32.8%) | 127.2 kcal (41.8%) |
| Real captures with an MCard | 13 | Foods named, packaged densities | 36.7 g (23%) | not labeled |
| | | Foods named, densities fitted on weighed Servings | **24.9 g (15%)** | not labeled |

The fitted-density row scores each plate with densities fitted without it.

## How the test data was used

Choices are made on validation or calibration data, and a test split is scored only after them. Each use of a test split is listed here.

| Test data | Uses | For |
|---|---|---|
| Nutrition5k test split, 401 Dishes | 3 | v0.1.0's configurations, then the Fused Estimate of v0.2.0, then the chat baselines on 50 of its Dishes, which changed no choice ([ADR 0017](adr/0017-ask-chat-baselines-through-codex-and-the-api.md)) |
| OmniFood8K test split | 2 | The recognizers' naming ([ADR 0013](adr/0013-name-foods-from-a-menu.md)), then the split between foods ([ADR 0014](adr/0014-split-the-food-region-by-scaled-evidence.md)) |
| Food_Calibration_Test, 13 test plates | 3 | The points kept, chosen on its calibration foods, with a Support Surface study that changed nothing ([ADR 0015](adr/0015-keep-every-point-of-a-captured-photo.md)), then the density fit, each plate scored without itself ([ADR 0016](adr/0016-fit-a-setups-densities-from-weighed-servings.md)), then GPT-6 Astra's answers, which changed no choice |

Changes made after v0.2.0 are scored on validation splits only, and each section says so.

## Nutrition5k

The test split holds 401 complete Dishes, with mean true values of 206 g and 272 kcal. Metrics follow Nutrition5k's `compute_eval_statistics.py`. A Dish that fails counts as an Estimate of zero.

### Second look: the Fused Estimate, v0.2.0

| Method | Photos | Mass | Energy |
|---|---|---|---|
| Pipeline fused with the Direct Estimate | Top-down and 8 side | **50.2 g (24.3%)** | **88.9 kcal (32.7%)** |
| Pipeline, measured totals only | Top-down and 8 side | 63.8 g (30.9%) | 120.1 kcal (44.2%) |
| Qwen3.5-4B Direct Estimate | Top-down | 77.8 g (37.7%) | 104.5 kcal (38.5%) |

Both pipeline rows use VGGT-Omega and a calibration fitted on the 2014 fit Dishes of the full training download, with Effective Density and corrections fitted by least absolute deviation. The Fused Estimate weighs the measured totals against Qwen3.5-4B's Direct Estimate from the Top-down View, with weights of 0.47 and 0.51 for mass and 0.37 and 0.54 for energy. One Dish failed because no food was recognized.

Paired bootstrap comparisons, from `weighealthy compare`:

- Fusion lowers the errors of the measured totals by 13.6 g (95% CI 9.4 to 18.0) and 31.3 kcal (23.3 to 39.9).
- Against the Direct Estimate alone, the Fused Estimate's errors are 27.6 g (22.4 to 32.9) and 15.6 kcal (6.4 to 24.5) lower.

The first look showed the Direct Estimate ahead on energy, which led to trying fusion on the validation split; see [ADR 0006](adr/0006-fuse-the-measured-totals-with-the-direct-estimate.md). On the 215 validation Dishes the errors were 50.3 g and 89.5 kcal for the Fused Estimate, 65.5 g and 104.1 kcal for the measured totals, and 68.1 g and 114.7 kcal for the Direct Estimate.

The measured totals also improved on v0.1.0's 71.3 g and 128.5 kcal. The calibration uses 2014 fit Dishes instead of 897, and its correction is fitted by least absolute deviation instead of least squares, because the metrics are mean absolute errors and a few Dishes with very large errors pulled the least-squares line. On the earlier validation split, the switch to least absolute deviation alone lowered the energy error from 119.5 to 108.8 kcal (95% CI of the difference -18.5 to -1.9).

### First look: v0.1.0

| Method | Photos | Mass | Energy |
|---|---|---|---|
| Pipeline with VGGT-Omega | Top-down and 8 side | **71.3 g (34.5%)** | 128.5 kcal (47.3%) |
| Pipeline with VGGT-1B | Top-down | 88.6 g (42.9%) | 141.3 kcal (52.0%) |
| Qwen3.5-4B asked for the totals | Top-down | 77.8 g (37.7%) | **104.5 kcal (38.5%)** |
| Qwen3.5-4B asked for the totals | Top-down and 3 side | 94.7 g (45.9%) | 125.1 kcal (46.1%) |

The pipeline rows are Calibrated Estimates, with Effective Density and a Dish-level linear correction fitted by least squares on 897 fit Dishes from a 1000-Dish sample of the training split. Raw Estimates, which use FAO/INFOODS densities only, have errors of 74.2 g and 160.7 kcal with nine photos, and 107.7 g and 187.0 kcal with the Top-down View alone. In both pipeline configurations one Dish failed because no food was recognized.

Paired bootstrap comparisons:

- Nine photos beat the Top-down View alone, with a mass error 17.4 g lower (95% CI 10.8 to 23.5) and an energy error 12.8 kcal lower (0.9 to 23.9). So the pipeline uses nine photos.
- Against Qwen's direct answer from the Top-down View, the pipeline's mass error is 6.5 g lower (95% CI -1.0 to 13.9), which is not a clear difference, and its energy error is 24.0 kcal higher (10.7 to 37.5).

Validation chose VGGT-Omega for nine photos: with calibration, its mass error was 67.5 g, against 83.9 g for VGGT-1B with the same photos and 85.5 g for VGGT-1B with the Top-down View alone; see [ADR 0001](adr/0001-select-reconstruction-models-by-benchmark.md).

### Chat models on 50 test Dishes

The baseline kit holds 50 test Dishes, sampled across energy quartiles, with mean true values of 200 g and 248 kcal. Each chat got the kit's prompt and either the Top-down View or all nine photos. ChatGPT was asked through the Codex CLI on a ChatGPT plan, where the newest model offered is `gpt-6-astra`, and Claude through the API, both at effort `high`; see [ADR 0017](adr/0017-ask-chat-baselines-through-codex-and-the-api.md).

| Method | Photos | Mass | Energy |
|---|---|---|---|
| Pipeline fused with the Direct Estimate | Top-down and 8 side | **49.8 g (24.9%)** | 74.2 kcal (29.9%) |
| Claude Opus 5.5 | Top-down and 8 side | 51.1 g (25.6%) | **68.6 kcal (27.7%)** |
| Claude Opus 5.5 | Top-down | 54.5 g (27.2%) | 76.9 kcal (31.1%) |
| Claude Sonnet 5.5 | Top-down | 60.9 g (30.4%) | 71.2 kcal (28.7%) |
| ChatGPT, gpt-6-astra | Top-down and 8 side | 62.8 g (31.4%) | 91.7 kcal (37.0%) |
| Claude Sonnet 5.5 | Top-down and 8 side | 63.8 g (31.9%) | 84.0 kcal (33.9%) |
| ChatGPT, gpt-6-astra | Top-down | 66.8 g (33.4%) | 85.4 kcal (34.5%) |
| Pipeline | Top-down | 94.1 g (47.1%) | 147.8 kcal (59.6%) |

No chat model differs clearly from the Fused Estimate. Against it, Claude Opus 5.5 with nine photos is +1.4 g (95% CI -15.7 to +17.0) and -5.6 kcal (-31.2 to +18.2), and the closest to a clear difference is ChatGPT from the Top-down View, +17.0 g (-0.8 to +33.1). More photos changed the chat models' mass error by less than 5 g either way. ADR 0017 lists every comparison.

### Since v0.2.0, on the validation split

The test split has not been scored with these changes.

| Change | Measured totals, mass | Fused Estimate, mass | Record |
|---|---|---|---|
| v0.2.0 | 65.5 g | 50.3 g | |
| The Support Surface rests on the floor beside the food | 59.2 g | 49.6 g | [ADR 0008](adr/0008-rest-the-support-on-the-floor-beside-the-food.md) |
| Food is measured on the Top-down View's points | 57.3 g | 49.1 g | [ADR 0012](adr/0012-measure-food-on-the-top-down-views-points.md) |

- **Support Surface.** A raised rim had held the Support Surface about a centimeter too high, and in a bowl it sank below the lowest point seen. Resting it on the floor beside the food lowers the measured-only mass error by 6.4 g (95% CI 2.4 to 10.4).
- **Top-down points.** Side Views' points widen and raise food once the scale is true. With a perfect card, a lateral scale fitted per Dish to the depth sensor, nine-View Food Volume was 1.46 times the sensor's and the Top-down View's 0.97. With densities fitted on sensor volumes and nothing else fitted, the mass error fell from 93.1 to 50.0 g. The Rig scale had hidden this: it aligns depth, and VGGT-Omega places the scene about 10% too far for its size, so the Rig scale shrank each Dish by about as much as side Views widened it.
- **Stacked columns.** Splitting a stacked column between the foods in it was tried, and it did not help. Most apparent layers on Nutrition5k are mixed foods that segmentation splits into patches, so each column still goes to the food on top; see [ADR 0010](adr/0010-keep-whole-columns-for-the-food-on-top.md).
- **Names.** With a perfect card, single-food Dishes whose main food was recognized were off by a median 13% in mass, and the others by 33%, or by 16% once given their true names.

### Context and remaining errors

The Nutrition5k paper trains networks on its own training Dishes. From the overhead RGB image it reports 40.4 g (18.8%) and 70.6 kcal (26.1%), and 29.4 g (13.7%) and 41.3 kcal (16.5%) when it also reads the depth sensor. This pipeline fits only the calibration on Nutrition5k.

Most of the energy error of the measured totals comes from mass. On the validation split, multiplying the true mass by the pipeline's energy per gram would leave an energy error of 63.1 kcal.

In the training Dishes with the largest errors, three causes stood out:

- A topping is counted all the way down to the plate, because each column of the height grid goes to the food seen on top. In one Dish, parmesan was estimated at 486 g against 36 g.
- The density of the matched food can be far from the real one, as for egg whites.
- Recognition sometimes names a food wrongly.

## OmniFood8K

[OmniFood8K](https://yudongjian.github.io/OmniFood8K-food/) photographs Chinese dishes on one plate with six cameras above the table and weighs each dish.

### Transfer from Nutrition5k

The pipeline runs on it as it comes from Nutrition5k, with densities fitted on the depth sensor's volumes. These are 400 samples of the training split (`configs/omnifood8k_validation.txt`), with mean true values of 190 g and 304 kcal.

| Method | Fitted on OmniFood8K | Mass | Energy |
|---|---|---|---|
| Pipeline, measured totals | nothing | 238.9 g (125.6%) | 280.4 kcal (92.3%) |
| Pipeline fused with the Direct Estimate, Nutrition5k weights | nothing | 118.3 g (62.2%) | 145.2 kcal (47.8%) |
| Qwen3.5-4B Direct Estimate | nothing | 88.9 g (46.8%) | 127.2 kcal (41.9%) |
| Pipeline, measured totals | one factor per total | **35.8 g (18.8%)** | 181.8 kcal (59.8%) |
| Qwen3.5-4B Direct Estimate | one factor per total | 62.4 g (32.8%) | **127.2 kcal (41.8%)** |

With nothing fitted, the scale comes from the cameras' quoted height of 50 cm and VGGT-Omega's focal length, and the measured mass is 2.2 times the true mass for the median plate. OmniFood8K shows nothing of known size, which is why real captures need an MCard. One factor per total, fitted on 100 other samples (`configs/omnifood8k_calibration.txt`) as a Rig constant would be, fixes the scale. The measured mass is then 26.6 g closer than the Direct Estimate given the same treatment (95% CI 19.2 to 33.7), and 7.1 g closer than a learned head trained on Nutrition5k (2.1 to 12.3); see [ADR 0009](adr/0009-fix-a-new-setups-scale-with-one-factor.md).

Energy does not carry over: these dishes hold 1.70 kcal/g at the median, against 0.99 kcal/g from the Food Table, whose Nutrition5k ingredients leave out the oil of Chinese cooking.

### A chat model on the same samples

GPT-6 Astra was asked about the same 400 samples with all six photos and the baseline kit's prompt, through the Codex CLI at effort `high` (ADR 0017). Like the pipeline, it then gets one factor per total, fitted by least absolute deviation on the 100 calibration samples: 0.692 for mass and 0.826 for energy. Every sample got an answer.

| Method | Fitted on OmniFood8K | Mass | Energy |
|---|---|---|---|
| Pipeline, measured totals | one factor per total | **35.8 g (18.8%)** | 181.8 kcal (59.8%) |
| GPT-6 Astra, six photos | nothing | 82.1 g (43.2%) | 116.8 kcal (38.4%) |
| GPT-6 Astra, six photos | one factor per total | 44.1 g (23.2%) | **108.1 kcal (35.6%)** |

The pipeline's mass error is lower and its energy error higher, for the oil above.

### Recognition from a Menu

Recognition can choose each food from a Menu: Vocabulary entries that are one food in one form share a Menu Item, and each OmniFood8K dish is an item of its own. A LoRA fine-tune of Qwen3.5-4B, trained for one pass on 5,039 OmniFood8K training plates and 1,989 Nutrition5k fit Dishes (`scripts/train_menu_recognizer.py`), learns to choose. It settles naming but not mass:

| Recognizer | Main food named, OmniFood8K test | Mass, Nutrition5k validation | Mass, OmniFood8K validation |
|---|---|---|---|
| Free naming, as shipped | 44.2% | 50.9 g | 40.1 g |
| Choosing from the Menu | 54.2% | 60.3 g | 38.9 g |
| Choosing from the Menu, fine-tuned | **94.3%** | 57.6 g | 39.0 g |
| True visible foods | 100% | 55.8 g | 40.4 g |

On the 2,351 OmniFood8K test plates, the fine-tuned model names the exact main dish on 91.8%, against 32.3% before fine-tuning. Mass here comes from one Reconstruction per Dish, a perfect card on Nutrition5k and one factor on OmniFood8K, with one density per Menu Item, so it differs from the tables above.

Even true names leave mass error where it was: SAM 3 gives less than 5 ml to a quarter to a third of the named foods, and their volume is measured at a neighbor's density. So work on mass went to the split between foods; see [ADR 0013](adr/0013-name-foods-from-a-menu.md).

### The split between foods

`segmenter.split: softnorm` gives every pixel of the food region to the name with the most SAM 3 evidence there, after scaling each name's evidence to its peak. The earlier rule kept each name's detections above a score and gave the rest to the nearest.

| Plates | Measure, fine-tuned names | Earlier split | `softnorm` |
|---|---|---|---|
| OmniFood8K validation | Mass on the wrong dish, share of a plate | 0.364 | **0.188** |
| OmniFood8K test, 2,368 plates | Mass on the wrong dish, share of a plate | 0.553 | **0.300** |
| OmniFood8K test, 2,368 plates | Mass error | 43.3 g | **41.7 g** |

On the validation plates it lowers mass error by 1.2 to 7.2 g. The test plates' mass was scored here for the first time. The capture configurations use `softnorm`; see [ADR 0014](adr/0014-split-the-food-region-by-scaled-evidence.md).

## Captures with an MCard

### Cards pasted onto Nutrition5k photos

Before any real capture, true-size cards were pasted onto 95 Nutrition5k validation photos (`scripts/mcard_paste_check.py`); see [ADR 0011](adr/0011-fix-the-card-scale-and-the-focal-length-for-captures.md).

- **Scale.** The card gives VGGT-Omega's scale within 0.7% for the median Dish.
- **Geometry.** Measured from the Top-down View's points, VGGT-Omega with nine Views matches the depth sensor: 26.4 g against 29.0 g of mass error, with sensor-fitted densities and nothing fitted to the model. Every View's points read 1.6 times too much Food Volume, which is why the pipeline measures on the Top-down View's points.
- **One photo.** `capture_mcard_single.yaml` stretches VGGT-1B's Reconstruction to the photo's EXIF focal length, since VGGT-1B draws food too tall. Its mass error is still three times the nine-photo one, 81.5 against 26.4 g.
- **Densities.** Both capture configurations take densities fitted on the depth sensor's Food Volumes (`estimation.densities: sensor`), because the card gives food its true size. On the 74 pasted-card Dishes of ADR 0011's table, `capture_mcard.yaml` has a mass error of 26.4 g with them against 40.3 g with literature densities (-13.9 g, 95% CI -21.7 to -7.2), and its median Dish is off by 16% against 26%. For `capture_mcard_single.yaml` the difference is not clear (+5.4 g, -5.9 to 20.3). With a perfect card on all 215 validation Dishes, the sensor-fitted densities give 50.0 g against 61.6 g.

Foods that Nutrition5k serves in bowls, such as yogurt, oatmeal and cottage cheese, reach the densities' cap of 1.6 g/ml, because the bowl hides much of their volume. Their mass in another bowl is unreliable.

### The first real captures

[Food_Calibration_Test](https://huggingface.co/datasets/HenryZ07/Food_Calibration_Test) holds 19 Dishes on a table with an MCard beside them, each photographed five times with a phone, once from above and four times from the side, and each food weighed on its own. Six Dishes hold one food, the calibration foods, and 13 are test plates of two to four foods, with a mean of 162 g. `configs/capture_mcard.yaml` measured them with the foods named. A cola in a clear cup is left out.

| Points kept | Calibration foods, 5 Dishes | Test plates, 13 Dishes |
|---|---|---|
| The more confident half of each View, as before | 62.1 g | 66.9 g (41%) |
| Every point | **14.0 g** | **36.7 g (23%)** |

A phone photo's table outscores its food, so keeping the more confident half of a View dropped about half of the food's points and left every plate too light. The calibration foods chose to keep every point, and `capture_mcard.yaml` now does. On the test plates, 6 of 13 then come within 20 g where none did; see [ADR 0015](adr/0015-keep-every-point-of-a-captured-photo.md).

- **The card held.** Its scale agreed across a Dish's photos, within 3.4% of the Dish's median for 95% of them.
- **Foods that came out right.** Rice, chicken, melon, cucumber, scrambled eggs and mashed potatoes are within 15 g with the packaged densities.
- **The largest errors left.** Foods whose packaged density is their food group's median, such as a pile of fries or a bun, and fillings that no View shows.
- **One photo is not enough.** The Top-down View alone was 102.0 g off.
- **The Direct Estimate does not guard.** Qwen3.5-4B was 195 g too heavy on average.

### Densities fitted on weighed Servings

Each food on these Dishes was weighed, so `weighealthy fit-densities` fits their densities there: a food's grams over the Food Volume measured for it, the median per Vocabulary entry; see [ADR 0016](adr/0016-fit-a-setups-densities-from-weighed-servings.md).

| Densities | Test plates, 13 Dishes | Bias | Median | Within 20 g |
|---|---|---|---|---|
| Packaged | 36.7 g | +28.4 g | 20.3 g | 6 |
| Fitted, each plate left out of its own fit | **24.9 g** | +5.8 g | 14.4 g | 8 |
| Fitted on every Dish, the plate included | 17.3 g | +1.4 g | 11.6 g | 10 |

The left-out row is what to expect on a new plate, and the last row is too good by construction. Left out means fitted without the plate and without the plates that hold one of its Servings: five pairs of the test plates are one plate photographed again with a food added, so the 13 plates are 8 independent groups. The left-out fit is 11.8 g better than the packaged densities, with a 95% interval from 33.3 g better to 4.8 g worse when the 8 groups are resampled, so 13 plates do not settle it.

The fitted densities, in g/ml. Dishes counts the Dishes an entry was measured on, and Servings the portions weighed:

| Vocabulary entry | Dishes | Servings | Packaged | Fitted |
|---|---|---|---|---|
| brisket | 2 | 1 | 0.71 | 0.94 |
| buns | 3 | 2 | 0.30 | 0.14 |
| cantaloupe | 2 | 2 | 0.78 | 0.88 |
| cherry tomatoes | 2 | 1 | 0.88 | 1.14 |
| chicken | 1 | 1 | 0.67 | 0.70 |
| chicken wings | 2 | 1 | 0.71 | 0.62 |
| cookies | 1 | 1 | 0.29 | 0.43 |
| cucumbers | 2 | 2 | 0.60 | 0.65 |
| french fries | 3 | 2 | 0.74 | 0.42 |
| green beans | 4 | 4 | 0.49 | 0.35 |
| honeydew melons | 1 | 1 | 0.89 | 0.90 |
| lettuce | 3 | 2 | 0.10 | 0.05 |
| mashed potatoes | 2 | 1 | 0.74 | 0.86 |
| mushroom | 2 | 1 | 0.72 | 0.30 |
| pepperoni pizza | 1 | 1 | 0.49 | 0.44 |
| rice | 4 | 3 | 0.53 | 0.52 |
| scrambled eggs | 1 | 1 | 0.68 | 0.70 |
| tofu | 3 | 2 | 0.75 | 0.96 |
| turkey | 1 | 1 | 0.71 | 1.52 |

Two Servings gave no density: the cola matches no Vocabulary entry, and a beef patty inside a bun weighed 51.3 g on 6.7 ml of measured Food Volume. Turkey inside a bun fitted 1.52 g/ml, which no food has, so it holds only for turkey served that way again. Eleven of the 19 entries were weighed as one Serving. Left out, they take the packaged density, so the left-out row understates what several Servings of each food would give.

Each test plate's mass in grams:

| Test plate | Weighed | Packaged | Fitted, left out | Fitted on every Dish |
|---|---|---|---|---|
| Brisket and rice | 103.3 | 102 | 102 | 115 |
| Brisket, green beans and rice | 145.0 | 147 | 131 | 140 |
| Bun and fries | 116.1 | 232 | 142 | 122 |
| Turkey bun and fries | 189.1 | 257 | 164 | 189 |
| Lettuce, bun, beef and thick-cut fries | 182.6 | 263 | 134 | 134 |
| Mushroom with tofu | 155.7 | 226 | 264 | 210 |
| Mushroom, tofu, cucumber and green beans | 253.8 | 246 | 257 | 240 |
| Tofu and rice | 140.2 | 120 | 128 | 138 |
| Cherry tomato and lettuce | 112.2 | 159 | 155 | 155 |
| Melon, cherry tomato and lettuce | 193.6 | 182 | 189 | 176 |
| Chicken, green beans and rice | 125.8 | 114 | 107 | 110 |
| Fried chicken wings, mashed potatoes and green beans | 217.5 | 245 | 226 | 219 |
| Fried chicken wings and mashed potatoes | 174.6 | 186 | 186 | 180 |

Fries and buns gained most: the plate of a bun and fries went from 115.4 g too heavy to 25.8 g. The plates that stay far off show what a density cannot fix:

- **Fillings.** The plate with the beef patty stays 48.4 g too light.
- **The same Serving measures differently on another plate.** Ten Servings sit on two plates each, where the food may also lie differently. The plate of tofu and mushrooms is 108.1 g too heavy when left out.

The Food Volume of those ten Servings on their two plates:

| Serving | First plate | Second plate | Larger over smaller |
|---|---|---|---|
| Fried chicken wings, 104.5 g | 166.3 ml | 172.1 ml | 1.03 |
| Rice, 51.1 g | 106.0 ml | 98.6 ml | 1.08 |
| Lettuce, 33.7 g | 708.5 ml | 645.6 ml | 1.10 |
| Mashed potatoes, 70.1 g | 77.8 ml | 86.1 ml | 1.11 |
| Bun, 40.8 g | 266.1 ml | 301.9 ml | 1.13 |
| Fries, 75.3 g | 205.2 ml | 179.5 ml | 1.14 |
| Brisket, 52.2 g | 64.0 ml | 49.4 ml | 1.30 |
| Tofu, 132.0 g | 178.6 ml | 136.8 ml | 1.31 |
| Cherry tomatoes, 78.5 g | 102.7 ml | 51.5 ml | 1.99 |
| Sliced mushrooms, 23.7 g | 127.7 ml | 56.1 ml | 2.28 |

The median factor is 1.14. Whatever a density is fitted on, a food that reads twice the Food Volume on its next plate comes out twice as heavy, so this spread is the limit on mass once the densities fit. Rice, lettuce, mashed potatoes and chicken wings repeat within 11%.

### A chat model on the same plates

GPT-6 Astra was asked about the 13 test plates with their five photos and the baseline kit's prompt, which does not mention the card, through the Codex CLI at effort `high`. It named the foods itself, where the pipeline had them named by hand. The plates have no energy label, so energy is scored against each food's weighed grams times its Food Table energy per gram, which favours the pipeline. The mean true values are 162.3 g and 233.4 kcal.

| Method | Mass | Energy |
|---|---|---|
| Pipeline, foods named, packaged densities | **36.7 g (22.6%)** | **78.3 kcal (33.6%)** |
| GPT-6 Astra, five photos | 130.0 g (80.1%) | 214.8 kcal (92.0%) |

GPT-6 Astra overestimated every plate, by 130.0 g on average.

## The demo service

`weighealthy serve` on the first real captures and one RTX 4090; see [demo.md](demo.md).

| | Time or memory |
|---|---|
| A Dish with its foods named | about 5 s |
| A Dish whose foods Qwen3.5-4B recognizes | 8 to 9 s |
| Loading the models | about 25 s |
| GPU memory, with recognition | 23 GB |
| GPU memory, with `--no-recognize` | 10 GB |

The first Dish after starting takes longer. On a GPU that another job was using in full, a Dish took 8.4 s.
