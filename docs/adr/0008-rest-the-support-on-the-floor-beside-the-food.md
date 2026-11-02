# Rest the support on the floor beside the food

ADR 0007 found the Support Surface misplaced on Nutrition5k, in opposite directions:

- **Rimmed plates.** Most visible Vessel points lie on the rim, so the plane sits about a centimeter above the floor the food rests on, and thin layers lose about a third of their volume.
- **Bowls.** Qwen3.5-4B, asked what holds the food in each Top-down View, named a bowl for 235 of the 2229 fit and validation Dishes, against 1986 plates. On sensor depth the 219 fit bowls were over-estimated by 87.6 g on average. The quadratic support continued its curve to half its height range below the lowest point it was fitted on. At the median bowl it reached 36 mm below the Vessel's dominant plane under the food's center, about 2 cm deeper than any point the sensor saw.

Five rules were compared on sensor depth, each with calibration refitted on the fit split:

| Rule | Fit | Fit, bowls | Validation |
|---|---|---|---|
| Unchanged | 66.8 g | 127.4 g | 65.7 g |
| Quadratic stops at the lowest point seen | 60.7 g | 81.9 g | 64.6 g |
| Also, a plane drops to the 5th percentile of all Vessel points | 57.4 g | 73.4 g | 57.0 g |
| One horizontal plane at the lowest point seen | 72.7 g | 93.8 g | 63.7 g |
| **Also, a plane drops to the 5th percentile of Vessel points within 2 cm of the food** | **51.4 g** | 74.0 g | **54.8 g** |

So a flat support now drops to the floor seen beside the food, and a curved one stops at the lowest point it was fitted on. Keeping to points near the food leaves out a Vessel's outer side, which side Views see. A 1 cm radius did about as well, at 53.8 g on validation, and the 10th and 20th percentiles did worse. Densities fitted on sensor volumes became plausible: 1.03 g/ml for grapes, 0.79 for almonds and 0.73 for berries, from 1.36, 1.21 and 1.01.

Against the old support on the 215 validation Dishes, each configuration with its own calibration:

| Configuration | Mass error | Paired difference |
|---|---|---|
| Depth sensor, Top-down View | 65.7 to 54.8 g | -10.9 g (95% CI -15.6 to -6.9) |
| VGGT-1B, Top-down View | 73.8 to 68.6 g | -5.2 g (-9.3 to -0.7) |
| VGGT-Omega, nine Views | 65.5 to 59.2 g | -6.4 g (-10.4 to -2.4) |
| Fused Estimate | 50.3 to 49.6 g | -0.7 g (-3.4 to 1.8) |

The support now never reaches below what some View shows, so a deep bowl filled to the brim is undercounted. On the 16 validation bowls, VGGT-Omega's mean error moved from -34.7 to -46.1 g. In Nutrition5k the surface around a Vessel lies about 5 cm below it, so the table cannot bound a bowl's floor there. On a real table it can, and that is the next step for bowls. One flat square plate, dish_1559841781, got worse: its sensor volume went from 37 to 70 ml for 43 g of food.
