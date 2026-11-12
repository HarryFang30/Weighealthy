# Fit a setup's densities from weighed Servings

On the first real captures (ADR 0015), most of the error left was density. Fries and buns take their food group's median, and every packaged density was measured on Nutrition5k's foods, cooked and plated its way. A setup that serves its own foods can weigh them.

## Decision

`weighealthy fit-densities` measures each Dish of a captures directory with its foods named. `foods.csv` gives each food's weight, and the food's density on that Dish is its grams divided by the Food Volume measured for it: its Effective Density in this setup. A Vocabulary entry takes the median over the Dishes it was weighed on. `estimate` and `serve` read the fitted file with `--densities`, and the entries it names take its densities instead of the configuration's.

- **A Serving outside 0.02 to 1.6 g/ml is not used.** Most of it was out of sight. A beef patty in a bun weighed 51.3 g on 6.7 ml of measured Food Volume.
- **A density above 1.2 g/ml is kept and flagged.** Turkey inside a bun fitted 1.52 g/ml, which holds only for turkey served that way again. The flag was added after seeing that number, and it changes no density.
- **Nothing fitted is packaged.** The densities hold for one setup's foods and its way of serving them. `capture_mcard.yaml` keeps the sensor densities.

## What it gives on Food_Calibration_Test

The fit ran on all 19 Dishes with `configs/capture_mcard.yaml`. Its report scores each Dish three ways. Left out means fitted without that Dish and without the Dishes that hold one of its Servings: five pairs of the test plates are one plate photographed again with a food added, so the 13 plates are 8 independent groups.

| Densities | Test plates, 13 Dishes | Within 20 g |
|---|---|---|
| Packaged | 36.7 g, bias +28.4 g | 6 |
| Fitted, each plate left out of its own fit | 24.9 g, bias +5.8 g | 8 |
| Fitted on every Dish, the plate included | 17.3 g, bias +1.4 g | 10 |

The left-out row is what to expect on a new plate, and the last row is too good by construction. The left-out fit is 11.8 g better than the packaged densities, with a 95% interval from 33.3 g better to 4.8 g worse when the 8 groups are resampled, so 13 plates do not settle it.

These are the test plates that ADR 0015 kept out of every choice. This fit uses them, each scored without itself, and nothing else was chosen on them.

- **Fries and buns gained most.** French fries fitted 0.42 g/ml against the packaged 0.74, and buns 0.14 against 0.30. The plate of a bun and fries went from 115.4 g too heavy to 25.8 g, and the one with turkey added from 68.4 g too heavy to 24.8 g too light.
- **Eleven of the 19 entries were weighed as one Serving.** Left out, they take the packaged density, so the left-out row understates what several Servings of each food would give.

## What a density cannot fix

- **The same Serving measures differently on another plate.** Ten Servings sit on two plates each, where the food may also lie differently. Their two Food Volumes differ by a median factor of 1.14, and by 2.0 for cherry tomatoes and 2.3 for sliced mushrooms. The plate of tofu and mushrooms stays the worst, 108.1 g too heavy when left out.
- **Fillings.** The plate with the beef patty stays 48.4 g too light.

## To reproduce

```bash
python scripts/prepare_food_calibration_test.py Food_Calibration_Test captures
weighealthy fit-densities --config configs/capture_mcard.yaml --captures captures \
    --output runs/capture_densities/densities.json
```
