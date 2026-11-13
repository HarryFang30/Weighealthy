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
| Choosing from the Menu, fine-tuned | 57.6 g | 16.4% | 87% | 39.0 g | 17.9% | 97% |
| SAM 3's food instances, each named from the Menu | 71.5 g | 18.0% | 59% | 41.8 g | 18.3% | 74% |
| The same, fine-tuned | 64.7 g | 17.4% | 79% | 38.3 g | 17.2% | 97% |
| True visible foods | 55.8 g | 15.8% | 100% | 40.4 g | 17.8% | 100% |
| One density for every food | 70.4 g | 28.1% | | 44.7 g | 20.5% | |

Fine-tuning settles naming. On OmniFood8K's test split, which no choice had used before, the fine-tuned model named the main dish on 91.8% of 2,351 plates, against 32.3% before fine-tuning (+59.5 points, 95% CI 57.4 to 61.5):

| Recognizer, OmniFood8K test | Main food | Main dish | Dish recall | Dish precision | Whole plate right |
|---|---|---|---|---|---|
| Free naming, as shipped | 44.2% | | | | |
| Choosing from the Menu | 54.2% | 32.3% | 0.35 | 0.42 | 1.8% |
| Choosing from the Menu, fine-tuned | 94.3% | 91.8% | 0.88 | 0.90 | 49.5% |

Recall and precision weigh each dish by its grams. The loss fell from 0.57 to 0.04 over the pass, which took 161 minutes on one RTX 4090.

Mass did not follow. Against free naming, the paired differences in mass error were:

| Recognizer | Nutrition5k | OmniFood8K |
|---|---|---|
| Choosing from the Menu | +9.4 g (0.8 to 19.4) | -1.2 g (-3.9 to 1.3) |
| Choosing from the Menu, fine-tuned | +6.8 g (0.9 to 12.8) | -1.1 g (-3.5 to 1.0) |
| Food instances, fine-tuned | +13.9 g (6.8 to 21.8) | -1.8 g (-4.1 to 0.4) |
| True visible foods | +4.9 g (-1.7 to 11.4) | +0.2 g (-2.2 to 2.6) |

So naming the right food did not lower mass error, even when every name was right. Knowing roughly what the food is did matter: one density for every food is 19.5 g worse on Nutrition5k. Single-food Dishes gain a little from better names, at a median error of 14.0% fine-tuned against 16.5% free on Nutrition5k and 21.2% against 29.1% on OmniFood8K, but too few to move the totals.

The split explains it. Even with the true names, SAM 3 gave less than 5 ml to 25% of the named foods on Nutrition5k and 33% on OmniFood8K, which held 22% and 28% of the true mass. Their volume went to a neighbor with another density. On one Dish, fish on greens got no volume and its 870 ml were measured as leafy greens at 0.09 g/ml, for 77 g against 355 g. Free names fail as often (31% and 27%), but they name what Qwen saw, and their food groups are right 77% and 84% of the time, which is what the density mostly depends on.

Naming SAM 3's food instances, from a crop around each one, gives almost every region a name: under 5 ml went to 8% of names on Nutrition5k and 3% on OmniFood8K. But a crop shows less than the plate, so the names are worse, and one instance can cover a whole mixed salad. Fine-tuning recovers most of the naming, and on OmniFood8K it lowers the instance variant's error by 3.4 g (1.4 to 5.5), to 38.3 g, which is still no clear gain over free naming.

Finer densities make the split's errors larger. One density per OmniFood8K dish, fitted on 1,500 training plates measured under their true names, raised the error to 49.4 g with true names and 59.6 g with Menu answers, 9.3 g (5.2 to 13.5) and 19.5 g (12.4 to 27.0) worse than free naming with one factor.

## Consequences

- The pipeline keeps free naming as its recognizer, since no recognizer measured here lowers mass error. `MenuRecognizer`, the Menu Items, `fit_item_densities` and the training script stay for experiments and for demos with a known menu, where `estimate --food` already gives the names by hand.
- The fine-tuned weights stay out of the repository. On the server they are `/workspace/models/menu-lora/adapter` (LoRA, rank 16) and `merged` (a full checkpoint `QwenChat` loads). They are trained on OmniFood8K's rig and plates, so photos from a phone may name worse.
- Work on mass goes to the split between foods before naming or per-dish densities: which pixels belong to which named food. Text prompts lose a quarter to a third of named foods, and crops lose the context that names them. A Dish with one food per Vessel avoids the split altogether.
- OmniFood8K's test split has now been used once, for naming only. Its mass has not been scored.

To reproduce, on the server, with `requirements-train.txt` installed and `WEIGHEALTHY_DATASETS`, `WEIGHEALTHY_RUNS` and `WEIGHEALTHY_MODELS` set as [scripts/README.md](../../scripts/README.md#paths) describes. `configs/omnifood8k_density_plates.txt` lists the 1,500 training plates, drawn at random with seed 20261104 from those weighed by dish and outside the 500 scored samples.

```bash
for dataset in nutrition5k omnifood8k; do
  python scripts/compare_recognizers.py --dataset $dataset --variants free,menu,instances,truth \
      --out runs/recognition/compare
done
python scripts/compare_recognizers.py --dataset omnifood8k --variants truth \
    --dish-list configs/omnifood8k_density_plates.txt --out runs/recognition/density_fit
python scripts/train_menu_recognizer.py --out models/menu-lora --epochs 1
for dataset in nutrition5k omnifood8k; do
  python scripts/compare_recognizers.py --dataset $dataset --variants menu,instances \
      --model models/menu-lora/merged --menu-variant tuned --instances-variant tuned-instances \
      --out runs/recognition/compare
done
python scripts/name_plates.py --split test --recognizer free --variant free --out runs/recognition/names
python scripts/name_plates.py --split test --recognizer menu --variant menu --out runs/recognition/names
python scripts/name_plates.py --split test --recognizer menu --variant tuned \
    --model models/menu-lora/merged --out runs/recognition/names
python scripts/score_recognizers.py --runs runs/recognition/compare --dish-densities runs/recognition/density_fit
python scripts/score_names.py --names runs/recognition/names --split test
```

Each command takes `--shard` and `--shards` to share the Dishes among GPUs.
