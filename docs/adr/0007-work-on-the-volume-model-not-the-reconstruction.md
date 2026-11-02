# Work on the volume model, not the reconstruction

To see how much better geometry could buy, the pipeline ran on Nutrition5k's overhead depth sensor in place of a reconstruction model (`configs/sensor_depth.yaml`), with the same Top-down View and Food Masks as `single_view.yaml`. Calibrations were fitted on the 2014 fit Dishes, and every score below is on the 215 validation Dishes.

| Geometry | Mass, literature density | Mass, calibrated | Group split, calibrated |
|---|---|---|---|
| Depth sensor, Top-down View | 77.3 g | 65.7 g | 0.363 |
| VGGT-1B, Top-down View | 94.6 g | 73.8 g | 0.375 |
| VGGT-Omega, nine Views | 70.9 g | 65.5 g | 0.335 |

Group split is the share of a Dish's mass placed in the wrong food group, from `weighealthy evaluate`. It does not depend on the Dish total.

- With nine Views, VGGT-Omega is as good as the sensor: calibrated mass differs by 0.2 g (95% CI -14.1 to 16.1). Its Food Volume matches the sensor's at a median ratio of 1.07, though single Dishes spread by about a quarter (IQR 0.88 to 1.33).
- With the Top-down View alone, VGGT-1B reads 0.70 of the sensor's volume. Perfect depth lowers its error by 17.3 g with literature densities (95% CI 4.6 to 29.2), and by 8.1 g after calibration, which is not a clear difference (-8.0 to 21.7).
- Perfect depth does not split Dishes better (0.363 against 0.375). VGGT-Omega splits best because it recognizes and segments with more Views. Only 43% to 49% of the true mass sits in Vocabulary entries the pipeline named.
- Even on sensor depth, foods underneath are undercounted and foods on top overcounted. On the fit Dishes, spinach, kale and lettuce reach 0.42 to 0.49 of their true mass, while chicken, beef, cucumbers and zucchini reach 1.25 to 1.76. Each column of the height grid goes to the food seen on top, so this comes from the volume model.
- Densities fitted on sensor volumes are 1.41 times the FAO/INFOODS values for the median food. Some are physically too high, such as 1.36 g/ml for grapes and 1.21 for almonds, which lie in one layer on small paper plates with a raised rim. On eight such fit Dishes the sensor reads 97% to 99% of the food pixels, but 58% to 84% of the Vessel points lie on the rim, so the Support Surface is fitted there. The floor is about 12 mm lower, and settling the surface under the food stops at the lowest visible point of the round items, a few millimeters above the floor. A layer 5 to 10 mm thick then loses about a third of its volume.
- The sensor-fitted densities, applied to VGGT-Omega volumes with a single factor of 0.96, gave 66.9 g, against 72.3 g with Omega's own Effective Density, both before the Dish-level correction. So food density and reconstruction bias can be calibrated apart, and only the density needs the sensor.

The reconstruction models are therefore not fine-tuned. Work goes to the volume model (foods on top of others, Support Surfaces of rimmed plates and bowls), to recognition and segmentation, which decide the split, and to densities fitted on sensor volumes, which carry over to Dishes without a Rig.

To reproduce:

```bash
scripts/run_config.sh configs/sensor_depth.yaml runs/nutrition5k "0 1 2" fit val
scripts/run_config.sh configs/single_view.yaml runs/nutrition5k "0 1 2" fit val
```
