# Name foods from a Menu, and fix the split before naming

Free naming goes through three steps, and each can go wrong: Qwen writes a short English name, a fuzzy match picks one of 550 Vocabulary entries, and SAM 3 segments each name. On the validation splits the main food's entry was named for 48% of Nutrition5k Dishes and 43% of OmniFood8K plates, although its food group was right for 77% and 84%. Most misses were near-identical entries, such as "white rice" for "rice" or "chicken" for "chicken breast", each with its own fitted density. Chinese dishes had no entry at all. Mass error grew with the miss: on single-food Nutrition5k Dishes the median error was 11% when the entry was named, 17% for another entry of the right group, and 28% for the wrong group.

So recognition now chooses from a Menu (`recognition/menu.py`):

- A Menu Item is a Vocabulary entry, a group of entries that are one food in one form (`resources/menu_items.yaml`, such as five kinds of rice or seven of chicken), or a prepared dish such as an OmniFood8K one. One density is fitted per item over the dominant Dishes of all its entries.
- `MenuRecognizer` lists the Menu in the prompt and maps each answer to the nearest item, dropping anything else. The Nutrition5k Menu holds the 99 items seen on fit and validation Dishes; the OmniFood8K Menu holds its 165 dishes.
- `scripts/train_menu_recognizer.py` fine-tunes Qwen3.5-4B with LoRA on 5,039 OmniFood8K training plates and 1,989 Nutrition5k fit Dishes, for one pass. Each example shows two Views and a Menu holding the true items among a random number of others, so the model learns to choose from whatever Menu it is given.

## Results

Every recognizer was measured on the same Reconstruction of each Dish with `scripts/compare_recognizers.py`, segmented and measured on the Top-down Views as the pipeline does. Nutrition5k Dishes carry a perfect card (ADR 0012), so mass uses one density table, fitted per Menu Item on the depth sensor's volumes of the fit Dishes, with nothing else fitted. OmniFood8K plates get one factor per recognizer, fitted on the 100 calibration samples, and are scored on the 400 validation samples. "Main named" is the share of Dishes whose heaviest visible food was named, at the level of Menu Items.

| Recognizer | Nutrition5k mass | Median error | Main named | OmniFood8K mass | Median error | Main named |
|---|---|---|---|---|---|---|
| Free naming, as shipped | 50.9 g | 15.3% | 71% | 40.1 g | 17.8% | 68% |
| Choosing from the Menu | 60.3 g | 15.8% | 76% | 38.9 g | 16.6% | 73% |
| TUNED_ROW
| INSTANCES_ROW
| True visible foods | 55.8 g | 15.8% | 100% | 40.4 g | 17.8% | 100% |
| One density for every food | 70.4 g | 28.1% | | 44.7 g | 20.5% | |

Against free naming, the Menu cost 9.4 g on Nutrition5k (95% CI 0.8 to 19.4) and saved 1.2 g on OmniFood8K (-1.3 to 3.9). True names cost 4.9 g (-1.7 to 11.4) and 0.2 g (-2.2 to 2.6). So naming the right food did not lower mass error, although knowing roughly what the food is did: one density for every food is 19.5 g worse on Nutrition5k.

The split explains it. Even with the true names, SAM 3 gave less than 5 ml to 25% of the named foods on Nutrition5k and 33% on OmniFood8K, which held 22% and 28% of the true mass. Their volume went to a neighbor with another density. On one Dish, fish on greens got no volume and its 870 ml were measured as leafy greens at 0.09 g/ml, for 77 g against 355 g. Free names fail as often (31% and 27%), but they name what Qwen saw, and their food groups are right 77% and 84% of the time, which is what the density mostly depends on.

Finer densities make the split's errors larger. One density per OmniFood8K dish, fitted on 1,500 training plates measured under their true names, raised the error to 49.4 g with true names and 59.6 g with Menu answers, 9.3 g (5.2 to 13.5) and 19.5 g (12.4 to 27.0) worse than free naming with one factor.

## Consequences

CONSEQUENCES_PLACEHOLDER

To reproduce, on the server, after the runs in the README:

```bash
python scripts/compare_recognizers.py --dataset nutrition5k --variants free,menu,instances,truth --out runs/recognition/compare
python scripts/compare_recognizers.py --dataset omnifood8k --variants free,menu,instances,truth --out runs/recognition/compare
python scripts/train_menu_recognizer.py --out models/menu-lora --epochs 1
python scripts/score_recognizers.py --runs runs/recognition/compare --dish-densities runs/recognition/density_fit
```
