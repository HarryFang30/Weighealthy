# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- The demo service's stage page, `/stage`, presents a Dish live on a projector. A camera on the computer shows the plate, each photo is taken with a key or a presentation clicker, and the page guides where to stand. Each photo's slot shows its foods and whether its card can be measured, and the page measures by itself after the last photo. It compares the result with a kitchen scale's reading, keeps the last plate to show if the server cannot be reached, and takes dropped photos without a camera. Every photo is sent at most 2048 px long, the size the service measures at.
- Live captures: `POST /live` opens one, `POST /live/{capture_id}/photos/{slot}` stores and segments one photo at a time, and `POST /live/{capture_id}/measure` measures it without segmenting those photos again. Through an SSH tunnel to a shared RTX 4090, the grams appeared 2.5 s after the last photo.
- `Pipeline.segment_view` segments one View ahead, and `Pipeline.run` takes Food Masks already found.
- `serve --warm-up` runs the models once on a capture folder before serving.
- Each food in the demo service's answer gives `at`, where its marker sits on the overlay.

## [0.3.0] - 2026-11-13

### Added

#### Real captures and the demo

- Results: the first real captures, 13 plates photographed five times each with an MCard. With the foods named, mass error is 36.7 g (23%), and 6 plates come within 20 g. The Top-down View alone is 102.0 g off and the Direct Estimate 195 g; see [ADR 0015](docs/adr/0015-keep-every-point-of-a-captured-photo.md).
- `weighealthy fit-densities` fits each food's density from captures whose foods were weighed apart, listed in `captures/foods.csv`: a food's grams over the Food Volume measured for it, the median per Vocabulary entry. It reports each Dish's mass with the packaged densities, the fitted ones, and the Dish left out of its own fit. `estimate --densities` and `serve --densities` weigh with the fitted file.
- Results: on the first real captures, fitted densities lower the 13 test plates' mass error from 36.7 to 24.9 g with each plate left out of its own fit, and 8 plates come within 20 g where 6 did. The interval is wide (-33.3 to +4.8 g over 8 independent groups). The same Serving on a second plate measured a median 1.14 times more or less Food Volume; see [ADR 0016](docs/adr/0016-fit-a-setups-densities-from-weighed-servings.md).
- `weighealthy serve` runs a demo service: a web page that takes a Dish's photos and food names, estimates them on models loaded once, and shows each food's Food Volume, density and mass with the overlay. A Dish takes about 5 s with its foods named. `requirements-demo.txt` lists what it adds.
- The demo page takes photos by choosing, dropping or pasting, suggests food names from the Vocabulary, shows the upload and the measurement as they progress, and lists each food beside the overlay under the number and color of its marker. It works on a phone and in light and dark mode.
- `estimate --food` names the foods instead of recognizing them, and the vision-language model then loads only for a Direct Estimate. `estimate` prints each food's Food Volume, the density it took and its mass.
- `Pipeline.with_foods` names a Dish's foods on a pipeline that is already loaded, and `build_pipeline(recognize=False)` loads no recognizer.
- `Pipeline.with_confidence_quantile` keeps other points on a pipeline that is already loaded, which `scripts/capture_trial.py` now measures with.
- `scripts/prepare_food_calibration_test.py` turns the Food_Calibration_Test download into capture folders, and `scripts/capture_trial.py` measures captures with their foods named at several confidence quantiles, against each food's weight.
- Docs: [docs/capture.md](docs/capture.md) explains how to photograph a Dish with an MCard.

#### MCard scale

- Reconstruction: a View can state its focal length. Nutrition5k's Top-down View states the overhead camera's, and a capture reads the photo's EXIF 35 mm equivalent. With `reconstructor.known_focal_length`, the Reconstruction is stretched to match it, because the models read the focal length too long and an MCard then leaves food too tall; see [ADR 0011](docs/adr/0011-fix-the-card-scale-and-the-focal-length-for-captures.md).
- `scripts/mcard_paste_check.py` pastes true-size cards onto Nutrition5k's Top-down View to check the card scale and the focal length correction against the depth sensor. Measured from the Top-down View's points, VGGT-Omega with nine Views then matches the sensor, while every View's points, which the pipeline measured on until ADR 0012, read 1.6 times too much Food Volume.

#### Recognition

- Recognition from a Menu: `MenuRecognizer` chooses each food from a Menu, `resources/menu_items.yaml` merges near-identical Vocabulary entries into Menu Items, and `fit_item_densities` fits one density per item. `scripts/train_menu_recognizer.py` fine-tunes Qwen3.5-4B with LoRA to choose, and `scripts/compare_recognizers.py`, `name_plates.py`, `score_recognizers.py` and `score_names.py` compare recognizers by naming and by mass. `requirements-train.txt` lists what they add.
- Results: on OmniFood8K's test split, the fine-tuned recognizer names the main dish on 91.8% of plates, against 32.3% before fine-tuning. No recognizer lowered mass error, true names included, because SAM 3 gives a quarter to a third of named foods no volume; see [ADR 0013](docs/adr/0013-name-foods-from-a-menu.md).

#### OmniFood8K

- OmniFood8K: a reader for its plates and weighed dishes, a camera-height Scale Anchor, `--omnifood8k` for `run`, `evaluate` and `compare`, and `configs/omnifood8k_omega_fused.yaml`.
- `run --dish-list` and `evaluate --dish-list` work on a fixed subset. `calibrate --densities-only` keeps Effective Density alone, and `fit-factor` fits one factor per total for another capture setup.
- Results: transfer to 400 OmniFood8K training samples. With one factor per total, the measured mass error is 35.8 g (18.8%), the lowest of the methods compared. With nothing fitted, the quoted camera height leaves the mass 2.2 times too high; see [ADR 0009](docs/adr/0009-fix-a-new-setups-scale-with-one-factor.md).

#### Diagnosis and evaluation

- Diagnosis: `configs/sensor_depth.yaml` runs the pipeline on Nutrition5k's overhead depth sensor instead of a reconstruction model. With nine Views, VGGT-Omega already matches the sensor on calibrated mass, so the reconstruction models stay as they are; see [ADR 0007](docs/adr/0007-work-on-the-volume-model-not-the-reconstruction.md).
- Evaluation: on Nutrition5k, `evaluate` also scores each Food Item against the Dish's Ingredients, and reports the group split, the share of mass placed in the wrong food group.

#### Documentation

- [docs/results.md](docs/results.md) holds every reported number by dataset, with each fitted density and each test plate of the first real captures, and lists how each test split was used. [docs/experiments.md](docs/experiments.md) holds the commands that reproduce them, and [docs/demo.md](docs/demo.md) the demo service, its options and its HTTP interface.
- [docs/adr/README.md](docs/adr/README.md) indexes the decision records and [scripts/README.md](scripts/README.md) the experiment scripts.

### Changed

- `capture_mcard.yaml` keeps every point with a reading (`confidence_quantile: 0.0`). A phone photo's table outscores its food, so keeping the more confident half of the View dropped about half of the food's points: mass error on the first real captures falls from 66.9 to 36.7 g.
- Segmentation: `segmenter.split: softnorm` gives every pixel of the food region to the name with the most SAM 3 evidence there, scaled to that name's peak, instead of keeping detections above a score and filling the rest from the nearest. The capture configurations use it. On validation it cuts the mass placed on the wrong OmniFood8K dish from 0.364 to 0.188 of a plate, and on the test split from 0.553 to 0.300, with mass error 1.6 to 2.0 g lower; see [ADR 0014](docs/adr/0014-split-the-food-region-by-scaled-evidence.md). `scripts/score_recognizers.py` reports the split error food by food, with the definition `evaluate` uses for its group split.
- Food and Vessel are measured on the Top-down View's points when it shows food; side Views still shape the Reconstruction. With a true scale, nine-View Food Volume fell from 1.46 to 0.97 times the depth sensor's on the validation split; see [ADR 0012](docs/adr/0012-measure-food-on-the-top-down-views-points.md).
- Capture configurations use densities fitted on the depth sensor's Food Volumes, packaged as `resources/sensor_densities.json` and chosen by `estimation.densities: sensor`, instead of literature densities. On ADR 0011's 74 pasted-card Dishes, `capture_mcard.yaml`'s mass error falls from 40.3 to 26.4 g, and `capture_mcard_single.yaml` shows no clear change. With a perfect card on all 215 validation Dishes, it falls from 61.6 to 50.0 g.
- Support Surface: a flat support drops below a raised rim to the floor seen within 2 cm of the food, and a curved one stops at the lowest point seen instead of continuing below it. On the validation split, VGGT-Omega's measured-only mass error falls from 65.5 to 59.2 g; see [ADR 0008](docs/adr/0008-rest-the-support-on-the-floor-beside-the-food.md).
- MCard: the card is measured from sub-pixel corners cast onto its plane instead of the spread of its points, and a card cut off by the frame is rejected. Segmentation keeps the strongest card detection above a score of 0.1, since a capture holds one card.
- `capture_mcard_single.yaml` stretches VGGT-1B's Reconstruction to the photo's focal length, which lowers its mass error on pasted cards by 14.0 g. `capture_mcard.yaml` leaves VGGT-Omega's alone, whose long focal length is a wrong distance with the shape intact.
- Calibration recomputes Food Item masses with Effective Density, not only the Dish totals.
- Points with zero confidence, which mark missing sensor readings, are no longer collected.
- The README is shorter: the results at a glance, a table of the configurations and an index of the documents. The full results, the reproduction commands and the demo service's details moved to `docs/`.
- The experiment scripts read datasets, earlier runs and weights from `$WEIGHEALTHY_DATASETS`, `$WEIGHEALTHY_RUNS` and `$WEIGHEALTHY_MODELS`, which default to `data/`, `runs/` and `models/` under the working directory instead of one server's paths. `scripts/download_models.sh` asks for `WEIGHEALTHY_MODELS`.
- `load_capture` takes the configuration's View Set as a `ViewSetSpec`, which now lives in `domain.py` with the `UNKNOWN` entry and the totals' field names.

### Fixed

- Segmentation: a food name longer than the 32 tokens SAM 3's text encoder reads loses words from the end instead of failing the Dish.
- A Rig configuration without `meters_per_unit` is refused when the pipeline is built, instead of failing every Dish of the run.
- `serve`, `fit-densities` and `run` report a configuration no pipeline can be built from in one line, as `estimate` does.
- `scripts/train_menu_recognizer.py` logs the mean loss of a run's last, shorter window and the learning rate that window used.

## [0.2.0] - 2026-11-02

### Added

- Fusion: the pipeline can ask Qwen3.5-4B for a Direct Estimate from the Top-down View, and the calibration weighs it against the measured totals to give the Fused Estimate. `configs/multi_view_omega_fused.yaml` uses it, and `calibrate --no-fusion` leaves it out. See [ADR 0006](docs/adr/0006-fuse-the-measured-totals-with-the-direct-estimate.md).
- Results: a second look at the test split with the Fused Estimate, calibrated on all 2014 fit Dishes. It has errors of 50.2 g and 88.9 kcal, against 63.8 g and 120.1 kcal for the measured totals alone.

### Changed

- Calibration: the Dish-level correction is fitted by least absolute deviation instead of least squares, the loss the metrics measure. On the validation split this lowers the nine-photo pipeline's energy error from 119.5 to 108.8 kcal.
- `evaluate --calibration` names its metrics file after the calibration, such as `metrics_calibration.json`, instead of `metrics_calibrated.json`.

## [0.1.0] - 2026-11-02

### Added

- Data: Nutrition5k labels, resumable downloads, motion-based Side View selection, self-captured Dishes, and Scan Chain validation splits.
- Reconstruction: adapters for VGGT, VGGT-Omega, Pi3X and Depth Anything 3, with a benchmark against the overhead depth sensor on fixed Dishes. VGGT-Omega handles several Views and VGGT-1B the Top-down View alone, as chosen on the validation split.
- Recognition: Qwen3.5 food naming, read from JSON or a Markdown list, and Vocabulary matching.
- Segmentation: SAM 3 Food Masks through Transformers, with the "food" prompt deciding where food is.
- Scale: MCard, Rig and model-metric Scale Anchors, and `--fallback-metric` for Dishes with no measurable MCard.
- Estimation: Support Surface, Food Volume, and a Food Table with FAO/INFOODS densities.
- Pipeline: YAML configuration, stage orchestration and a stage cache.
- Experiments: resumable runs, calibration, MAE metrics, paired bootstrap comparison of Raw or Calibrated Estimates, and a script that shares a configuration across GPUs.
- Results on the Nutrition5k test split in the README, with a real example overlay.
- Baselines: a kit for hand-run chat baselines and a direct vision-language baseline.
- Visualization: teaser-style overlay and result panel.
- Repository scaffold, tooling and continuous integration.

[Unreleased]: https://github.com/HarryFang30/Weighealthy/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/HarryFang30/Weighealthy/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/HarryFang30/Weighealthy/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/HarryFang30/Weighealthy/releases/tag/v0.1.0
