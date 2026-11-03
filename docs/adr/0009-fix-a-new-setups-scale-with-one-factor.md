# Fix a new capture setup's scale with one factor

OmniFood8K tests whether the pipeline carries over to another kitchen: Chinese dishes, other plates, and a rig of six cameras looking down at one plate. Everything comes from Nutrition5k unchanged, including the densities fitted on its depth sensor's volumes. Scores are on 400 samples of OmniFood8K's training split, and its test split has not been run.

With nothing fitted, the scale comes from the cameras' height, quoted as 50 cm, and VGGT-Omega's focal length. The measured mass is then 2.2 times the true mass for the median plate, and plates measure about 30 cm across, larger than common dinner plates. Both point to a linear scale about 1.3 times too large, from the quoted height or from VGGT-Omega's focal length on these nearly flat, low-parallax scenes. OmniFood8K shows nothing of known size, so the two cannot be told apart.

So transfer is scored twice. First with nothing fitted, then with one factor each for mass and energy, fitted on 100 other training samples (`configs/omnifood8k_calibration.txt`) as a Rig constant would be. The same single factors go to every method it is compared with.

| Method, 400 samples | Nothing fitted | One factor per total |
|---|---|---|
| Pipeline, measured totals | 238.9 g, 280.4 kcal | **35.8 g**, 181.8 kcal |
| Qwen3.5-4B Direct Estimate | 88.9 g, 127.2 kcal | 62.4 g, **127.2 kcal** |
| Ridge and MLP head on frozen Qwen3.5-4B features, trained on Nutrition5k | 56.8 g, 211.3 kcal | 43.0 g, 155.9 kcal |

With its scale fixed, the geometry measures mass best: 7.1 g below the learned head (95% CI 2.1 to 12.3) and 26.6 g below the Direct Estimate (19.2 to 33.7). The head is an exploratory reference whose scripts are not in the package.

Energy does not carry over. These dishes hold 1.70 kcal/g at the median, against 0.99 kcal/g from the Food Table for the foods the pipeline named. The Food Table's energy per gram barely ranks the samples (Spearman 0.11, against 0.31 for Qwen's), because it comes from Nutrition5k's ingredients and leaves out the oil of Chinese cooking. The measured mass times Qwen's energy per gram gives 138.1 kcal, still behind Qwen alone.

A new setup therefore needs a known scale before its geometry can be trusted: an MCard in real captures, or one factor measured once for a fixed rig. Energy for another cuisine needs a food table for that cuisine.
