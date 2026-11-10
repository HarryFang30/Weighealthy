# Keep every point of a captured photo

Until now the capture path had only seen cards pasted onto Nutrition5k photos (ADR 0011). [Food_Calibration_Test](https://huggingface.co/datasets/HenryZ07/Food_Calibration_Test) is the first set of real captures: 19 Dishes on a table with an MCard beside them, each photographed five times with a phone, once from above and four times from the side, and each food weighed on its own. Six Dishes hold one food (its calibration set) and 13 are plates of two to four foods (its test set). A cola in a clear cup is left out, since it shows no food surface to measure. The photos carry no focal length.

The 18 Dishes were measured with `configs/capture_mcard.yaml`, with each food named, so recognition plays no part.

## What held

- **The card.** It gave a scale in 84 of the 90 photos. For the median View that scale lay within 0.9% of its Dish's median, and for 95% of Views within 3.4%. The plate that 14 of the Dishes share measured 188 to 201 mm across.
- **Time.** A Dish took 3 to 5 s with its foods named and 6 to 9 s with recognition, once the models were loaded.

## The filter that dropped the food

Mass came out 66.9 g off on the test plates, whose mean is 162 g, and every plate was too light.

`estimation.confidence_quantile: 0.5` kept the points whose confidence was at or above the median of their View, a setting taken over from the Nutrition5k runs. In a phone photo the table fills most of the View and usually scores higher than the food. On the test plates the filter kept 45% of the food's pixels on the Top-down View, and as little as 4% of a salad. Food Volume shrank with them.

| Quantile | Calibration foods, 5 Dishes | Test plates, 13 Dishes | Food's pixels kept, test |
|---|---|---|---|
| **0.0** | **14.0 g**, bias -5.9 g | 36.7 g, bias +28.4 g | 100% |
| 0.05 | 19.3 g, bias -13.3 g | 23.1 g, bias +11.7 g | 95% |
| 0.1 | 29.2 g, bias -23.3 g | 28.8 g, bias +15.4 g | 90% |
| 0.25 | 41.3 g, bias -36.3 g | 33.7 g, bias -4.7 g | 73% |
| 0.5, as shipped | 62.1 g, bias -57.0 g | 66.9 g, bias -43.8 g | 45% |

So `capture_mcard.yaml` takes 0.0: every point with a reading counts. The calibration foods choose it, and the test plates were not used to choose. On them the error falls from 66.9 to 36.7 g, and 6 of 13 plates come within 20 g where none did.

The Nutrition5k and OmniFood8K configurations keep 0.5, because their calibrations were fitted with it. `capture_mcard_single.yaml` keeps its 0.25, which drops 1 to 3% of the food on VGGT-1B and changes its error little.

## What is left at 0.0

- **Densities that are group medians.** French fries take the tubers' 0.74 g/ml and a bun the breads' 0.30 g/ml, since Nutrition5k has too few Dishes of either. These plates needed 0.37 to 0.58 and 0.09 to 0.15. Sliced mushrooms (0.72 against 0.19 to 0.42) and a tossed salad's lettuce (0.10 against 0.05) are also too heavy. The calibration set holds none of these foods, so it could not correct them.
- **Fillings that no View shows.** Turkey inside a bun was measured at 34 of its 73 g, and a beef patty at 5 of 51 g.
- **Foods that came out right.** Rice was within 5 g on all four plates, and chicken, melon, cucumber, scrambled eggs and mashed potatoes within 15 g.

## Also seen

- **One photo is not enough.** `capture_mcard_single.yaml` was 102.0 g off on the test plates, and two of the 18 Dishes failed because the Top-down View alone gave no card scale. Without a focal length in the photos, its correction of VGGT-1B could not apply.
- **The Direct Estimate does not guard.** Qwen3.5-4B put every test plate between 280 and 450 g, 195 g too heavy on average.
- **Recognition misnames.** It named a filled bun a burger, which takes 0.99 g/ml where a bun takes 0.30, and its "fries" matched fritters. Before the change, its names gave 90.6 g against 66.9 g with the foods named. A demo should name the foods or choose them from a Menu.

## A support on the table plane was tried and not adopted

The card lies on the table, which reconstructs as a plane: 94 to 100% of its points lie within 3 mm of it, and the card reads 0.5 to 3.4 mm above it. Resting the Support Surface a fixed height above that plane looked steadier than finding the Vessel's floor beside the food (ADR 0008), and would not lose the floor of a covered plate.

It did not help. Across the 14 captures of one plate, the rim reads 19 to 24 mm above the table in all but one, but the floor reads from 5.5 to 14.3 mm. So the table is no better a reference for the floor than the floor's own points. At quantile 0.0:

| Support Surface | Calibration plates, 3 Dishes | Test plates, 13 Dishes |
|---|---|---|
| Floor beside the food, as shipped | 16.9 g | 36.7 g |
| The same floor, measured along the table's normal | 17.3 g | 34.9 g |
| 6 mm above the table | 16.9 g | 49.0 g |
| 8 mm above the table | 17.2 g | 37.0 g |

The three calibration plates cannot tell these apart. On the test plates a fixed height does no better than the floor beside the food, and measuring along the table's normal changes little. So the Support Surface stays as it is. The study ran on saved Top-down geometry, with `scripts/table_support/` on the unmerged branch `experiment/table-support`.

## To reproduce

```bash
python scripts/prepare_food_calibration_test.py Food_Calibration_Test captures
python scripts/capture_trial.py --captures captures --out runs/capture_trial --skip cal_02_cocacola
python scripts/capture_trial.py --captures captures --out runs/capture_trial_single \
    --config configs/capture_mcard_single.yaml --quantiles 0,0.25,0.5 --skip cal_02_cocacola
```
