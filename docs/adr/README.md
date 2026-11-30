# Decision records

Each record states one decision, what was measured to make it, and what it costs. Records are numbered in the order the decisions were made. A record is not rewritten when a later one changes its decision: the later record says so. The numbers they report are collected in [results.md](../results.md).

## Models and scale

| Record | Decision |
|---|---|
| [0001](0001-select-reconstruction-models-by-benchmark.md) | Reconstruction models are chosen by a benchmark against Nutrition5k's depth sensor: VGGT-Omega for several Views, VGGT-1B for the Top-down View alone. |
| [0002](0002-rig-calibration-for-nutrition5k-scale.md) | On Nutrition5k, one factor per model and View Set, measured on the Rig, converts a Reconstruction to meters. |
| [0004](0004-sam3-image-model-through-transformers.md) | Segmentation uses the SAM 3 image model through Transformers, not SAM 3.1's video predictor. |
| [0009](0009-fix-a-new-setups-scale-with-one-factor.md) | A new capture setup without an object of known size has its scale fixed by one factor per total. |
| [0011](0011-fix-the-card-scale-and-the-focal-length-for-captures.md) | The MCard is measured by its corners, and VGGT-1B's Reconstruction is stretched to the photo's focal length. |

## Segmentation and recognition

| Record | Decision |
|---|---|
| [0005](0005-food-prompt-decides-the-food-region.md) | The prompt "food" decides where food is, and the names divide that region. |
| [0013](0013-name-foods-from-a-menu.md) | Recognition can choose from a Menu. It settles naming but not mass, so the pipeline keeps free naming. |
| [0014](0014-split-the-food-region-by-scaled-evidence.md) | The capture configurations give each pixel of the food region to the name with the most scaled evidence (`softnorm`). |

## Volume and density

| Record | Decision |
|---|---|
| [0007](0007-work-on-the-volume-model-not-the-reconstruction.md) | With nine Views the Reconstruction already matches the depth sensor, so work goes to the volume model. |
| [0008](0008-rest-the-support-on-the-floor-beside-the-food.md) | The Support Surface rests on the floor seen beside the food. |
| [0010](0010-keep-whole-columns-for-the-food-on-top.md) | Each column of the height grid goes whole to the food on top. |
| [0012](0012-measure-food-on-the-top-down-views-points.md) | Food is measured on the Top-down View's points, and the other Views shape the Reconstruction. |
| [0015](0015-keep-every-point-of-a-captured-photo.md) | A captured photo keeps every point with a reading. |
| [0016](0016-fit-a-setups-densities-from-weighed-servings.md) | A setup fits its own densities from Servings weighed apart. Nothing fitted is packaged. |

## Evaluation

| Record | Decision |
|---|---|
| [0003](0003-baselines-run-by-hand.md) | Claude and ChatGPT baselines are run by hand through their chat products. Replaced by 0017. |
| [0006](0006-fuse-the-measured-totals-with-the-direct-estimate.md) | On Nutrition5k the calibration weighs the measured totals against the Direct Estimate. |
| [0017](0017-ask-chat-baselines-through-codex-and-the-api.md) | ChatGPT is asked through the Codex CLI on a ChatGPT plan, and Claude through the API. |
