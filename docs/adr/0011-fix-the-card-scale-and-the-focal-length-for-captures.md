# Fix the card scale and the focal length for captures

ADR 0001 pasted true-size MCards onto Nutrition5k's Top-down View and found the card scale 10% above the sensor's for the median Dish with VGGT-Omega, and 50% above it with VGGT-1B. That gap came from the models, not the card. Checking it exposed a larger error in how the pipeline measures several Views.

## How it was measured

On the validation Dishes, a true-size card was pasted flat onto the table or the Vessel in the Top-down View, at least 10 pixels from any food. It was sized by the sensor's depth where it lies, and placed only where that surface is flat to 4 mm. 95 of the 215 Dishes had such a spot. The 8 Side Views stayed unchanged.

- SAM 3 found the pasted card with a median IoU of 0.994.
- The other masks came from the validation run's stage cache.
- Mass used the densities fitted on sensor volumes (ADR 0007), so no factor was fitted to any model.

The width truth of a Reconstruction is the scale that aligns its Top-down depth to the sensor, times the ratio of its focal length to the camera's 615 pixels. It is the scale a perfect card would give.

## The card measures widths

The Top-down View's focal length read long for the median Dish:

- by 12% with VGGT-Omega and nine Views (10th to 90th percentile: 2% to 26%);
- by 25% with VGGT-1B and the Top-down View alone.

A card lying flat measures widths, so its scale follows the width truth rather than the depth scale. That accounts for ADR 0001's gap.

The card anchor used to measure the spread of the card's points. It now:

1. fits a line to the middle of each side of the card's mask;
2. takes the sub-pixel corners where the lines meet;
3. casts the corners' camera rays onto a plane fitted to the card's points.

In synthetic scenes, a card leaning 40 degrees and turned 26 degrees is measured within 1%.

| Reconstruction | Card scale / width truth, corners | Old anchor |
|---|---|---|
| VGGT-Omega, nine Views | 1.001 (median error 0.7%) | 0.995 (1.0%) |
| VGGT-1B, Top-down View | 1.066 (6.6%) | 1.044 (4.5%) |

With VGGT-Omega, the corners are closer by 0.5% on average (95% CI 0.1 to 0.9).

VGGT-1B reads the card small with either method. The width truth comes from the depth around the Dish while the card lies on the table, and VGGT-1B's single-View depth scale varies across the image. It also could not measure the card on 20 of the 95 Dishes. The corners do worse there, by 3.2% (2.1 to 4.6).

SAM 3 scored cards on Nutrition5k's table between 0.16 and 0.63, below the shared 0.5 threshold. A capture holds one card, so segmentation keeps the strongest detection above 0.1, and the anchor still rejects the wrong shape. A card touching the frame is rejected, since it may be cut off.

## A long focal length is either a wrong distance or a wrong shape

A model can read the focal length too long in two ways:

- **Wrong distance.** It places the scene too far but keeps its shape. The card then fixes widths and heights together.
- **Wrong shape.** It keeps the depth along each ray but draws the rays too close together. Food then comes out too tall by the ratio of the focal lengths.

`reconstructor.known_focal_length` corrects a wrong shape. It stretches the Reconstruction across the Top-down View's line of sight until its rays match the View's known focal length: 615 pixels for Nutrition5k, or a photo's EXIF 35 mm equivalent converted over the image diagonal.

On the 74 Dishes that every variant measured, with a mean true mass of 126.5 g:

| Geometry, scaled by the card | Food Volume / sensor | Footprint | Mean height | Mass error | Median signed error |
|---|---|---|---|---|---|
| Depth sensor, Top-down View | 1 | 1 | 1 | 29.0 g (22.9%) | -1.9 g |
| VGGT-Omega, nine Views, Top-down View's points | 1.00 | 1.00 | 0.98 | 26.4 g (20.9%) | -0.8 g |
| the same, with the known focal length | 0.87 | 1.00 | 0.89 | 27.5 g (21.7%) | -12.4 g |
| VGGT-Omega, nine Views, every View's points | 1.61 | 1.26 | 1.26 | 84.0 g (66.4%) | +64.8 g |
| the same, with the known focal length | 1.42 | 1.27 | 1.12 | 67.4 g (53.3%) | +49.2 g |
| VGGT-1B, Top-down View | 1.31 | 1.18 | 1.09 | 95.5 g (75.5%) | +21.4 g |
| the same, with the known focal length | 1.13 | 1.21 | 0.89 | 81.5 g (64.4%) | +4.4 g |

**VGGT-Omega's error is a wrong distance.** Measured from the Top-down View's points, its footprint and mean height already match the sensor's, and the correction only makes the food too low. The correction does not change its mass error clearly: +1.1 g (95% CI -2.4 to 4.6).

**VGGT-1B's error is a wrong shape.** Its food is 9% too tall. The correction lowers its mass error by 14.0 g (95% CI 0.5 to 28.7) and brings its median Dish within 4.4 g. Its mean error stays high because its single View fails on some Dishes.

## Side Views' points inflate Food Volume

The pipeline measures food from every View's points. With VGGT-Omega, the Side Views widen the footprint by 26% and raise the mean height by 26%, so the median Dish reads 1.61 times the sensor's volume.

From the Top-down View's points of the same Reconstruction, the mass error falls by 57.6 g (95% CI 42.8 to 73.0). It then equals the sensor's: the difference is -2.6 g (-8.8 to 3.2). With nine Views, the card and nothing fitted, VGGT-Omega's Reconstruction is thus as good as the depth sensor.

The Rig scale had hidden this. It comes from aligning depths, and VGGT-Omega places the scene 12% too far for its size, so the Rig scale shrinks the whole Reconstruction by that ratio. 1.61 divided by 1.12 cubed is 1.15, close to the 1.07 that ADR 0007 found against the sensor. A calibration fitted on Nutrition5k absorbs the rest. A capture measured with literature densities does not.

## Decision

- The card anchor measures corners, and segmentation keeps the strongest card detection.
- `capture_mcard_single.yaml` stretches VGGT-1B's Reconstruction to the photo's focal length. `capture_mcard.yaml` leaves VGGT-Omega's Reconstruction as it is.
- Measuring from the Top-down View's points changes the volume model. [ADR 0012](0012-measure-food-on-the-top-down-views-points.md) makes that change, so `capture_mcard.yaml` no longer reads about 1.6 times too much Food Volume on captures.

These numbers come from pasted cards and Nutrition5k's camera, whose focal length is known. Photos of real cards remain to be tested. [docs/capture.md](../capture.md) describes how to take them.

The old anchor's column was measured with the code before this change. To reproduce the rest, after the validation run of `multi_view_omega_fused.yaml` and the densities-only calibration that [experiments.md](../experiments.md#transfer-to-omnifood8k) shows:

```bash
python scripts/mcard_paste_check.py "$WEIGHEALTHY_DATA" runs/nutrition5k/multi_view_omega_fused_val \
    runs/nutrition5k/cache runs/nutrition5k/views \
    runs/nutrition5k/sensor_depth_fit/physical_densities.json runs/mcard_paste_check
```
