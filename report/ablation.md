# Ablation study

Every number here already appears in [docs/results.md](../docs/results.md) or an ADR; this page only groups them by the part of the pipeline they test. Errors are mean absolute errors per Dish. "Δ" is a paired bootstrap difference with its 95% CI; "n.s." means the interval contains 0.

The splits differ between tables, so compare rows only within a table:

| Split | Dishes | Used for |
|---|---|---|
| Nutrition5k test | 401 | Table 1 (scored twice before these changes, a third time for the chat baselines) |
| Nutrition5k validation | 215 (103 in ADR 0001) | Tables 2 to 4 |
| OmniFood8K validation / test | 400 / 2,368 | Table 5 |
| Food_Calibration_Test plates | 13 | Table 6 |

## 1. Main ablation: Nutrition5k test, adding one part at a time

| # | Configuration | Mass | Energy | Δ against the row above | Source |
|---|---|---|---|---|---|
| 1 | Top-down View only (VGGT-1B), calibrated | 88.6 g | 141.3 kcal | | v0.1.0 |
| 2 | + 8 side Views (VGGT-Omega) | 71.3 g | 128.5 kcal | −17.4 g (−23.5 to −10.8), −12.8 kcal (−23.9 to −0.9) | v0.1.0 |
| 3 | + calibration on 2014 fit Dishes, fitted by LAD | 63.8 g | 120.1 kcal | not paired | v0.2.0 |
| 4 | + fusion with the Direct Estimate | **50.2 g** | **88.9 kcal** | −13.6 g (−18.0 to −9.4), −31.3 kcal (−39.9 to −23.3) | v0.2.0 |
| – | Qwen3.5-4B Direct Estimate alone, Top-down View | 77.8 g | 104.5 kcal | row 4 is 27.6 g (22.4 to 32.9) and 15.6 kcal (6.4 to 24.5) better | v0.2.0 |

Raw Estimates (literature densities, no calibration) for rows 1 and 2: 107.7 g / 187.0 kcal and 74.2 g / 160.7 kcal. Calibration matters most for energy.

Takeaways:
- **Multi-view is the answer to the proposal's central question.** Nine photos beat one by 17.4 g, with a clear interval.
- **Fusion is the largest single gain.** The measured totals and the Direct Estimate err in partly different ways (error correlation 0.34 for mass, 0.54 for energy on validation).
- Between rows 2 and 3 two things changed at once (more fit Dishes, LAD instead of least squares). On validation, LAD alone lowered energy error from 119.5 to 108.8 kcal (Δ −10.7, −18.5 to −1.9).

## 2. Geometry changes after v0.2.0: Nutrition5k validation (215)

| Configuration | Measured totals, mass | Fused, mass | Δ measured | Source |
|---|---|---|---|---|
| v0.2.0 | 65.5 g | 50.3 g | | |
| + Support Surface on the floor beside the food | 59.2 g | 49.6 g | −6.4 g (−10.4 to −2.4) | ADR 0008 |
| + measure food on the Top-down View's points only | 57.3 g | 49.1 g | n.s. | ADR 0012 |
| + split stacked columns between foods (rejected) | +1.4 g worse on sensor depth, significant | | | ADR 0010 |

With a true-size card instead of the Rig scale, measuring on Top-down points instead of all nine Views' points cut mass error from 93.1 to 50.0 g (sensor-fitted densities, nothing else fitted; nine-View volume was 1.46× the sensor's, Top-down 0.97×). The Rig scale hid this on Nutrition5k, so the gain shows only once scale is true, which is the capture case.

## 3. Oracle ablations: which stage limits accuracy

| Stage replaced by ground truth | Pipeline | Oracle | Conclusion | Source |
|---|---|---|---|---|
| Depth: VGGT-Omega nine Views → depth sensor | 65.5 g | 65.7 g | Δ 0.2 g (−14.1 to 16.1): reconstruction is not the bottleneck | ADR 0007 |
| Depth: VGGT-1B Top-down → depth sensor | 73.8 g | 65.7 g | n.s. after calibration; −17.3 g (4.6 to 29.2) before | ADR 0007 |
| Names: free naming → true visible foods | 50.9 g | 55.8 g | true names do not help mass; SAM 3 gives under 5 ml to 25–33% of named foods | ADR 0013 |

All on Nutrition5k validation; the names row uses one Reconstruction per Dish and a perfect card, so it differs from Table 2. Remaining error sits in the volume model and segmentation: on sensor depth, leafy bases reach only 0.42–0.49 of true mass and foods on top 1.25–1.76.

## 4. Design choices compared with alternatives

| Choice | Chosen | Alternative | Split | Source |
|---|---|---|---|---|
| Reconstruction model, 8 side Views | VGGT-Omega 67.5 g | VGGT-1B 83.9 g (Δ −16.4, −31.7 to −2.6) | val (103) | ADR 0001 |
| Depth model, height error | VGGT-1B 6.6 mm, 4.6 mm with 8 side Views | Depth Anything 3: 8.1 mm, 9.1 mm with 4 Views, scale spread 22.6% | 50 training Dishes | ADR 0001 |
| Points kept, VGGT-Omega | above median confidence | lower quartile: +5.6 g raw (2.0 to 9.1) | fit (897) | ADR 0001 |
| Calibration fit | LAD 108.8 kcal | least squares 119.5 kcal | val | results.md |
| Combining with the Direct Estimate | fitted weights 51.0 g / 95.0 kcal | plain mean 57.0 g / 102.1 kcal; measured mass × Direct kcal/g 127.1 kcal | val | ADR 0006 |

The Depth Anything 3 row explains why the proposal's single-view model was replaced by VGGT-1B.

## 5. Recognition and segmentation: OmniFood8K

| Recognizer | Main food named (test) | Mass, N5k val | Mass, OmniFood8K val |
|---|---|---|---|
| Free naming | 44.2% | 50.9 g | 40.1 g |
| Choose from the Menu | 54.2% | 60.3 g | 38.9 g |
| Choose from the Menu, LoRA fine-tuned | **94.3%** | 57.6 g | 39.0 g |
| True visible foods | 100% | 55.8 g | 40.4 g |

| Split between foods | Mass on the wrong dish (val) | Mass on the wrong dish (test) | Mass error (test) |
|---|---|---|---|
| Score threshold, nearest name (earlier) | 0.364 | 0.553 | 43.3 g |
| `softnorm` | **0.188** | **0.300** | **41.7 g** |

Fine-tuning solves naming but not mass; `softnorm` halves misallocated mass but moves total mass little. Sources: ADR 0013, 0014.

## 6. Real phone captures with an MCard (13 test plates)

| # | Configuration | Mass | Within 20 g | Source |
|---|---|---|---|---|
| 1 | Top-down photo only (`capture_mcard_single`) | 102.0 g | – | ADR 0015 |
| 2 | Five photos, keep the more confident half of points | 66.9 g | 0 / 13 | ADR 0015 |
| 3 | + keep every point | 36.7 g | 6 / 13 | ADR 0015 |
| 4 | + densities fitted on weighed Servings, plate left out | **24.9 g** | 8 / 13 | ADR 0016 |
| – | Fitted on every plate, plate included (upper bound) | 17.3 g | 10 / 13 | ADR 0016 |
| – | Table-plane support (rejected) | 49.0 g | – | ADR 0015 |
| – | Qwen3.5-4B Direct Estimate | +195 g bias | – | results.md |

Row 3→4 is Δ −11.8 g with a 95% interval from −33.3 to +4.8 over 8 plate groups, so 13 plates do not settle it. The keep-every-point choice was made on the 5 calibration foods (62.1 → 14.0 g), not on the test plates.

## Multi-view, pipeline against chat models (50 test Dishes)

| Method | Top-down | Nine photos |
|---|---|---|
| Pipeline | 94.1 g | 49.8 g (fused) |
| Claude Opus 5.5 | 54.5 g | 51.1 g |
| Claude Sonnet 5.5 | 60.9 g | 63.8 g |
| ChatGPT, gpt-6-astra | 66.8 g | 62.8 g |

More photos change the chat models' mass error by less than 5 g; geometry is what turns extra Views into accuracy. The pipeline's nine-photo cell includes fusion, so the one-to-nine gain without fusion is Table 1's 17.4 g. Source: ADR 0017 (PR #30, not merged yet).

## What to put where

- **Report (2 pages):** Table 1 as the main ablation, plus one compact table merging the oracle rows (Table 3) and the capture rows (Table 6). Mention Tables 2, 4 and 5 in one sentence each.
- **Slides:** Table 1 as a bar chart; the oracle result ("perfect depth does not help") as its own slide; the capture table as the real-world story.
- **Results that fall short, to explain:** the demo goal of under 20 g is not met (24.9 g); energy does not transfer to OmniFood8K (dishes hold 1.70 kcal/g against 0.99 from the Food Table, which leaves out cooking oil); better names do not improve mass.
