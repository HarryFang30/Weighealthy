# Split the food region by each name's scaled evidence

ADR 0013 found that the split between foods, not their names, limits mass. Given the true names, SAM 3's text prompts gave less than 5 ml to a quarter to a third of the named foods, and their volume was measured at a neighbor's density.

The default split, `text`, keeps each name's detections above a score of 0.25 and gives the rest of the food region to the nearest named mask, so a name that SAM 3 scores weakly loses its food. Four other splits were tried on the same Reconstructions with `scripts/compare_recognizers.py --splits`. In each, a name's evidence at a pixel is its best instance's score times that instance's mask probability:

- `soft` gives each pixel to the name with the most evidence there.
- `softnorm` does the same after scaling each name's evidence to its peak inside the food region. The recognizer says every name is on the Dish, and SAM 3's scores differ between prompts, so a name that scores low everywhere still claims the region where it scores best.
- `semantic` uses SAM 3's semantic map times its presence score as the evidence.
- `assign` matches SAM 3's food instances one to one with names by `softnorm` evidence, then gives every other instance to its best name.

The split error is the share of a Dish's mass placed on the wrong food: half the summed difference between the estimated and true mass shares. OmniFood8K scores it dish by dish against each weighed dish, and Nutrition5k between Menu Items against the visible Ingredients. Mass uses one density per Menu Item, with a perfect card on Nutrition5k and one factor on OmniFood8K, as in ADR 0013. All scores are on the validation Dishes: 215 from Nutrition5k and 400 from OmniFood8K.

| Split error | Nutrition5k, true names | Nutrition5k, fine-tuned names | OmniFood8K, true names | OmniFood8K, fine-tuned names |
|---|---|---|---|---|
| `text`, the default | 0.239 | 0.339 | 0.342 | 0.364 |
| `soft` | 0.201 | 0.305 | 0.275 | 0.303 |
| **`softnorm`** | **0.160** | 0.265 | 0.155 | 0.188 |
| `semantic` | 0.162 | **0.264** | 0.203 | 0.236 |
| `assign` | 0.250 | 0.333 | **0.138** | **0.173** |

`softnorm` and `assign` about halve the mass placed on the wrong OmniFood8K dish. `assign` fails on Nutrition5k, where SAM 3 often returns one instance for a whole mixed salad, which then takes a single name.

Mass improves less, because every split shares the same food region and so the same total volume; only the density each part gets changes. Against `text` with the same names, `softnorm` changed mass error by:

| Names | Nutrition5k | OmniFood8K |
|---|---|---|
| Free naming, as shipped | 50.9 to 47.9 g, -3.0 g (95% CI -7.8 to 1.7) | 40.1 to 38.6 g, -1.6 g (-3.1 to -0.1) |
| Fine-tuned Menu recognizer | 57.6 to 50.4 g, -7.2 g (-13.7 to -0.9) | 39.0 to 37.7 g, -1.2 g (-2.7 to 0.2) |
| True visible foods | 55.8 to 54.1 g, -1.7 g (-6.6 to 3.2) | 40.4 to 38.8 g, -1.6 g (-3.1 to 0.0) |

`semantic` did about as well on mass, with 46.5 g on Nutrition5k with free names and 37.0 g on OmniFood8K with fine-tuned names, but it splits OmniFood8K plates worse. `softnorm` was chosen for the split, which this work set out to fix.

So `Sam3Segmenter` takes `split: softnorm`, set by `segmenter.split` in a configuration. The capture configurations, which the demo runs, use it. The Nutrition5k and OmniFood8K configurations keep `text`, because their calibrations and the Nutrition5k test results were fitted with it, and the default leaves stage-cache keys unchanged.

OmniFood8K's test split confirmed the choice. ADR 0013 had scored only names on it, so this was the first look at its mass. Every test plate was measured under both splits with the names already stored, and each split took its own factor from the same 100 calibration plates. The mass on the wrong dish counts the 2,351 plates whose dishes are weighed one by one.

| OmniFood8K test, 2,368 plates | `text` | `softnorm` | Difference (95% CI) |
|---|---|---|---|
| Mass on the wrong dish, fine-tuned names | 0.553 | 0.300 | -0.253 (-0.260 to -0.245) |
| Mass error, fine-tuned names | 43.3 g | 41.7 g | -1.6 g (-2.3 to -0.8) |
| Mass error, free naming | 46.1 g | 44.1 g | -2.0 g (-2.8 to -1.2) |

Both splits place more mass on the wrong dish here than on validation, because the test plates are harder to split: they hold 4.3 weighed dishes on average against 3.0, and the largest dish carries 35% of a plate's mass against 53%. `softnorm` still cuts that mass by 46%.

To reproduce, after the runs in ADR 0013:

```bash
for dataset in nutrition5k omnifood8k; do
  python scripts/compare_recognizers.py --dataset $dataset --variants "" \
      --splits soft,softnorm,semantic,assign --names-from truth,tuned,free \
      --out runs/recognition/compare
done
python scripts/score_recognizers.py --runs runs/recognition/compare

# The test split, with the calibration plates that fit its factor
python - "$OMNIFOOD8K" > test_plates.txt <<'PY'
import sys
from pathlib import Path
from weighealthy.data.omnifood8k import OmniFood8K
test = OmniFood8K(Path(sys.argv[1])).split("test")
calibration = Path("configs/omnifood8k_calibration.txt").read_text().split()
print("\n".join(sorted({*test, *calibration})))
PY
python scripts/compare_recognizers.py --dataset omnifood8k --variants "" \
    --splits text,softnorm --names-from free,tuned \
    --names-dir runs/recognition/names --names-dir runs/recognition/compare \
    --dish-list test_plates.txt --out runs/recognition/test_split
python scripts/score_recognizers.py --runs runs/recognition/test_split
```
