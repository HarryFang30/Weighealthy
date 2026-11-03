# Measure food on the Top-down View's points

With true-size cards pasted onto validation Dishes, the MCard work found VGGT-Omega's nine-View Food Volume at 1.9 to 3.4 times the depth sensor's, once the card fixed the scale. The Rig scale had hidden this.

To separate the cause from card detection, every fit and validation Dish was reconstructed again with a perfect card: a lateral scale fitted per Dish so that the Top-down View's widths match the sensor's, using its 615 px focal length. Food Volume was then measured from different sets of points. Mass uses densities fitted on sensor volumes, with nothing else fitted, which is how a Dish outside Nutrition5k would be measured. Calibrated mass refits Effective Density and the linear correction on the fit split, as for Nutrition5k results.

| Scale | Points | Volume over sensor, median (IQR) | Mass, nothing fitted | Mass, calibrated |
|---|---|---|---|---|
| Rig | All nine Views | 1.13 (0.94 to 1.33) | 62.2 g, bias +29.3 g | 59.2 g |
| Rig | Top-down View only | 0.74 (0.61 to 0.86) | 68.9 g, bias -37.7 g | 57.3 g |
| Perfect card | All nine Views | 1.46 (1.28 to 1.73) | 93.1 g, bias +86.5 g | 56.9 g |
| Perfect card | Top-down food, all Views' Vessel | 1.21 (1.05 to 1.40) | 62.1 g, bias +44.0 g | 49.0 g |
| Perfect card | **Top-down View only** | **0.97 (0.90 to 1.06)** | **50.0 g, bias +2.0 g** | 50.2 g |

Two errors were at work.

- **Side Views widen and raise the food.** Their points do not line up exactly with the Top-down View's, so each Food Item covers more cells and stands higher.
- **The Rig scale offset this.** It aligns depth, but VGGT-Omega places the scene about 10% too far for its size: its Top-down focal length reads 1.10 times the sensor's (IQR 1.05 to 1.17) while the shape stays right. The Rig scale therefore shrank the whole Dish by about that much, and on Nutrition5k the two errors roughly cancelled.

With a true lateral scale and only the Top-down View's points, Food Volume matches the sensor's to within 20% on 81% of Dishes. Mass then comes out right with sensor-fitted densities alone, which a new capture setup needs.

So food and Vessel are measured on the Top-down View's points whenever it shows food. Side Views still shape the Reconstruction, and recognition and the MCard still use them. A View Set without a Top-down View is measured on every View.

On Nutrition5k the pipeline was rerun on fit and validation with the Rig scale and calibration:

- The measured totals scored 57.3 g and 97.7 kcal, against 59.2 g and 100.6 kcal before (mass -1.9 g, 95% CI -10.2 to 7.9).
- The Fused Estimate scored 49.1 g and 88.7 kcal, against 49.6 g and 87.5 kcal (mass -0.5 g, -6.7 to 6.4).
- The share of mass in the wrong food group moved from 0.329 to 0.333.
- Per-food error in grams rose from 267.9 to 322.5 g. Food Items take Effective Density but not the Dish-level correction, and their sum now runs 26% above the corrected total. Scaled to that total, the rise is from 264.1 to 280.4 g.

With the Rig scale, the Top-down View's volume reads 0.74 of the sensor's, the shrinkage above, and Nutrition5k's calibration absorbs it. A card measures width, so it fixes VGGT-Omega's size without any focal length correction. The MCard work confirmed this with pasted cards (ADR 0011): stretching Omega to the true focal length made volumes 13% low.
