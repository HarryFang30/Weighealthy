# Select reconstruction models by a benchmark on Nutrition5k

Published results do not settle this choice: they use larger scenes, where errors of a few millimeters hardly count, and food height is made of such errors. So VGGT-1B, VGGT-Omega, Pi3X and Depth Anything 3 were compared on 50 training Dishes against the overhead depth sensor, with the Top-down View alone and with 4, 8 and 16 Side Views. The rule was set in advance: the lowest height error wins, and VGGT-1B, the easiest to obtain, wins when the gap is not clear.

## Benchmark

| Model | Median height error, Top-down only | Best with Side Views | Scale spread with 8 Side Views |
|---|---|---|---|
| VGGT-1B | 6.6 mm | 4.6 mm (8 views) | 1.8% |
| VGGT-Omega | 6.9 mm | 3.6 mm (16 views) | 2.8% |
| Pi3X | 8.1 mm | 4.7 mm (4 views) | 8.3% |
| Depth Anything 3 | 8.1 mm | 9.1 mm (4 views) | 22.6% |

Side Views clearly help: eight of them lower VGGT-1B's mean error by 3.8 mm (95% CI 2.0 to 6.7). Four do about as well as eight.

The benchmark made VGGT-1B the default for both View Sets, because no model beats it clearly in a paired comparison. The closest is VGGT-Omega with 16 Side Views, 0.3 mm lower (95% CI -0.4 to 1.0). Its volumes are closer to the sensor's before calibration (ratio 0.80 against 0.54 with 8 Side Views), so it also went to the validation split, which decides on mass. Pi3X is no more accurate and its scale is four times less stable. Depth Anything 3 is clearly worse and gets worse with more Views.

## Validation

On the 103 validation Dishes, with calibration fitted on the fit split, VGGT-Omega with 8 Side Views had a mass error of 67.5 g (31.8%) against 83.9 g (39.5%) for VGGT-1B, a paired difference of -16.4 g (95% CI -31.7 to -2.6). Its energy error was also lower, 119.5 against 138.2 kcal. So VGGT-Omega replaces VGGT-1B for several Views, in `multi_view_omega.yaml`. VGGT-1B stays the model for the Top-down View alone.

VGGT-Omega keeps the points above its median confidence instead of the lower quartile. On the 897 fit Dishes this lowers Raw mass error by 5.6 g (95% CI 2.0 to 9.1).

VGGT-Omega also measures the MCard better. A true-size card was pasted onto the Top-down View of 11 training Dishes, with the 8 Side Views unchanged. Its card scale was 10% larger than the sensor's for the median Dish, and 1% to 34% larger across Dishes. VGGT-1B read 50% larger for the median Dish and could not measure the card in 2 of the 11. So `capture_mcard.yaml` uses VGGT-Omega too.

## Metric models

Neither metric model measures plate distance well: Pi3X reads 5 to 10 times too large, and Depth Anything 3 reads 2 to 5 times too large with a spread of 20 to 30%. `--fallback-metric` is therefore a rough last resort, and it needs `metric_correction` set to the `scale` column of the full table, [docs/results/reconstruction_benchmark.csv](../results/reconstruction_benchmark.csv).
