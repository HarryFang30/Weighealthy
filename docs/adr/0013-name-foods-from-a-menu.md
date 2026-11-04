# Name foods from a Menu, and fix the split before naming

Free naming goes through three steps, and each can go wrong: Qwen writes a short English name, a fuzzy match picks one of 550 Vocabulary entries, and SAM 3 segments each name. On the validation splits the main food's entry was named for 48% of Nutrition5k Dishes and 43% of OmniFood8K plates, although its food group was right for 77% and 84%. Most misses were near-identical entries, such as "white rice" for "rice" or "chicken" for "chicken breast", each with its own fitted density. Chinese dishes had no entry at all. Mass error grew with the miss: on single-food Nutrition5k Dishes the median error was 11% when the entry was named, 17% for another entry of the right group, and 28% for the wrong group.

So recognition now chooses from a Menu (`recognition/menu.py`):

- A Menu Item is a Vocabulary entry, a group of entries that are one food in one form (`resources/menu_items.yaml`, such as five kinds of rice or seven of chicken), or a prepared dish such as an OmniFood8K one. One density is fitted per item over the dominant Dishes of all its entries.
- `MenuRecognizer` lists the Menu in the prompt and maps each answer to the nearest item, dropping anything else. The Nutrition5k Menu holds the 99 items seen on fit and validation Dishes; the OmniFood8K Menu holds its 165 dishes.
- `scripts/train_menu_recognizer.py` fine-tunes Qwen3.5-4B with LoRA on 5,039 OmniFood8K training plates and 1,989 Nutrition5k fit Dishes, for one pass. Each example shows two Views and a Menu holding the true items among a random number of others, so the model learns to choose from whatever Menu it is given.

## Results

RESULTS_PLACEHOLDER

## Consequences

CONSEQUENCES_PLACEHOLDER

To reproduce, on the server, after the runs in the README:

```bash
python scripts/compare_recognizers.py --dataset nutrition5k --variants free,menu,instances,truth --out runs/recognition/compare
python scripts/compare_recognizers.py --dataset omnifood8k --variants free,menu,instances,truth --out runs/recognition/compare
python scripts/train_menu_recognizer.py --out models/menu-lora --epochs 1
python scripts/score_recognizers.py --runs runs/recognition/compare --dish-densities runs/recognition/density_fit
```
