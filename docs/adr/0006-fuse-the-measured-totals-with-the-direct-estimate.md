# Fuse the measured totals with the Direct Estimate

At v0.1.0 the pipeline and Qwen3.5-4B's Direct Estimate from the Top-down View were close on test mass, and the Direct Estimate was clearly better on energy. Their errors are only partly correlated, at 0.34 for mass and 0.54 for energy on the validation split, so a combination can beat both. Most of the pipeline's energy error comes from mass: with the true mass and the pipeline's energy per gram, the validation energy error would be 63.1 kcal.

On the 103 validation Dishes, with weights fitted on the 897 fit Dishes by least absolute deviation:

| Estimate | Mass | Energy |
|---|---|---|
| Measured totals with the linear correction | 65.1 g | 108.8 kcal |
| Direct Estimate | 76.0 g | 131.0 kcal |
| Fused Estimate | **51.0 g** | **95.0 kcal** |

Against the measured totals, fusion lowered the mass error by 14.1 g (95% CI 7.3 to 21.3) and the energy error by 13.8 kcal (0.2 to 27.9). The fitted weights were about half and half for mass, and 0.38 on the measured energy against 0.56 on the Direct Estimate for energy. Two simpler combinations did worse: the plain mean of the two (57.0 g, 102.1 kcal), and the measured mass times the Direct Estimate's energy per gram (127.1 kcal). After the full training download, refitted on 2014 fit Dishes and scored on 215 validation Dishes, fusion still lowered the errors from 65.5 g and 104.1 kcal to 50.3 g and 89.5 kcal before the test split was scored again.

So the pipeline asks the vision-language model a second question, for the Dish totals from the Top-down View, and the calibration weighs them against the measured totals. The model is already loaded for Recognition, so this adds about 0.8 s per Dish. A Dish whose answer cannot be read keeps the linear correction.

This moves a baseline into the method. Results therefore report the measured totals alone, the Direct Estimate alone, and the Fused Estimate. Fusion was chosen after the test split had been scored once at v0.1.0, so its test results are a second look. Like Effective Density, the weights hold only for the configuration they were fitted on, and self-captured Dishes, which have no training Dishes, get no fusion.
