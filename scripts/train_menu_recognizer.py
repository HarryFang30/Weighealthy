"""Fine-tune Qwen3.5-4B with LoRA to name a plate's foods from a Menu.

Training plates: OmniFood8K's training split by dish, without the 500 samples that score_recognizers
uses, and the Nutrition5k fit Dishes by visible Menu Item. No validation or test Dish is used.
Only the language model's projections get LoRA weights; the vision encoder stays frozen.

    python scripts/train_menu_recognizer.py --out models/menu-lora --epochs 2

Writes <out>/adapter after each epoch, <out>/merged (a full checkpoint QwenChat can load) at the
end, and <out>/log.jsonl with the loss.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from weighealthy.data.nutrition5k import Nutrition5k
from weighealthy.data.omnifood8k import OmniFood8K, dish_names
from weighealthy.domain import ViewKind
from weighealthy.estimation.food_table import FoodTable
from weighealthy.experiments.recognition import nutrition5k_menu, plate_dishes, visible_items
from weighealthy.experiments.runner import load_records
from weighealthy.pipeline import PipelineConfig
from weighealthy.recognition.menu import MenuItems
from weighealthy.recognition.menu_training import MenuExample, render

REPO = Path(__file__).resolve().parents[1]
# Earlier runs, the datasets and the weights; see scripts/README.md.
RUNS = Path(os.environ.get("WEIGHEALTHY_RUNS", "runs"))
DATA = Path(os.environ.get("WEIGHEALTHY_DATASETS", "data"))
MODELS = Path(os.environ.get("WEIGHEALTHY_MODELS", "models"))
HELD_OUT = (
    REPO / "configs/omnifood8k_validation.txt",
    REPO / "configs/omnifood8k_calibration.txt",
)
LOG_EVERY_UPDATES = 10
TARGETS = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)"
)


def omnifood8k_examples() -> list[MenuExample]:
    data = OmniFood8K(DATA / "omnifood8k/0-OminiFood8k")
    labels = data.labels()
    names = dish_names()
    menu = tuple(sorted(set(names.values())))
    held = {i for path in HELD_OUT for i in Path(path).read_text().split()}
    examples = []
    for dish_id in data.split("train"):
        plate = plate_dishes(labels[dish_id], names) if dish_id not in held else {}
        if not plate:
            continue
        dish = data.dish(dish_id)
        examples.append(_example(dish, tuple(plate), menu))
    return examples


def nutrition5k_examples() -> list[MenuExample]:
    dataset = Nutrition5k(DATA / "nutrition5k")
    labels = dataset.labels()
    table = FoodTable.load()
    items = MenuItems.load(table.names)
    runs = [RUNS / f"nutrition5k/topdown/multi_view_omega_fused_{s}" for s in ("fit", "val")]
    menu = tuple(
        nutrition5k_menu(
            [labels[r["dish_id"]] for run in runs for r in load_records(run)], items, table
        )
    )
    spec = PipelineConfig.from_yaml(REPO / "configs/multi_view_omega_fused.yaml").views.spec()
    examples = []
    for record in load_records(runs[0]):
        truth = visible_items(labels[record["dish_id"]], items, table)
        if not truth:
            continue
        try:
            dish = dataset.dish(record["dish_id"], spec, RUNS / "nutrition5k/views")
        except ValueError as error:  # a side video with no usable frames
            print(f"Skipping {record['dish_id']}: {error}", flush=True)
            continue
        examples.append(_example(dish, tuple(truth), menu))
    return examples


def _example(dish, truth, menu) -> MenuExample:
    top = tuple(str(v.path) for v in dish.views if v.kind is ViewKind.TOP_DOWN)
    others = tuple(str(v.path) for v in dish.views if v.kind is not ViewKind.TOP_DOWN)
    return MenuExample(dish.id, top, others, truth, menu)


def encode(processor, paths, prompt, answer, device):
    """Token ids of the prompt as QwenChat sends it, then the answer, with loss on the answer."""
    content = [{"type": "image", "image": p} for p in paths] + [{"type": "text", "text": prompt}]
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    prompt_length = inputs["input_ids"].shape[1]
    answer_ids = processor.tokenizer(
        answer + "<|im_end|>", add_special_tokens=False, return_tensors="pt"
    ).input_ids
    batch = {}
    for key, value in inputs.items():
        # Only per-token tensors grow with the answer; image patches can match the length too.
        per_token = torch.is_tensor(value) and value.dim() == 2 and value.shape[0] == 1
        if per_token and key != "pixel_values" and value.shape[1] == prompt_length:
            pad = (
                answer_ids
                if key == "input_ids"
                else torch.full_like(answer_ids, 1 if key == "attention_mask" else 0)
            )
            value = torch.cat([value, pad.to(value.dtype)], dim=1)
        batch[key] = value
    labels = batch["input_ids"].clone()
    labels[:, :prompt_length] = -100
    batch["labels"] = labels
    return {
        key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(MODELS / "Qwen3.5-4B"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--views", type=int, default=2)
    parser.add_argument("--hours", type=float, default=4.0, help="Stop and save after this long.")
    parser.add_argument(
        "--max-steps", type=int, help="Stop after this many examples, for a timing check."
    )
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument(
        "--merge-only", action="store_true", help="Merge <out>/adapter into <out>/merged and stop."
    )
    args = parser.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    if args.merge_only:
        base = AutoModelForMultimodalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map={"": 0}
        )
        merged = PeftModel.from_pretrained(base, args.out / "adapter").merge_and_unload()
        merged.config.use_cache = True
        merged.save_pretrained(args.out / "merged", safe_serialization=True)
        AutoProcessor.from_pretrained(args.model).save_pretrained(args.out / "merged")
        return

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    examples = omnifood8k_examples() + nutrition5k_examples()
    print(f"{len(examples)} training plates", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": 0}
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=TARGETS
        ),
    )
    model.print_trainable_parameters()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    total = int(args.epochs * len(examples))
    if args.max_steps:
        total = min(total, args.max_steps)
    updates = math.ceil(total / args.accumulate)
    warmup = min(30, updates // 10 + 1)

    def lr_at(update: int) -> float:
        if update < warmup:
            return args.lr * (update + 1) / warmup
        progress = (update - warmup) / max(1, updates - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    device = next(model.parameters()).device
    order: list[int] = []
    start = time.time()
    running, update, logged = 0.0, 0, 0
    model.train()
    for step in range(total):
        if not order:
            order = list(range(len(examples)))
            rng.shuffle(order)
        example = examples[order.pop()]
        paths, prompt, answer = render(example, rng, args.views)
        try:
            batch = encode(processor, paths, prompt, answer, device)
            loss = model(**batch).loss / args.accumulate
            loss.backward()
            running += loss.item()
        except (RuntimeError, OSError, ValueError) as error:
            if "out of memory" in str(error).lower():
                raise
            print(f"Skipping {example.dish_id}: {error!r}"[:300], flush=True)
        if (step + 1) % args.accumulate == 0 or step == total - 1:
            for group in optimizer.param_groups:
                group["lr"] = lr_at(update)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            update += 1
            if update % LOG_EVERY_UPDATES == 0 or step == total - 1:
                entry = {
                    "update": update,
                    "examples": step + 1,
                    # The mean over the updates since the last entry, which the last one of a
                    # run has fewer of.
                    "loss": running / (update - logged),
                    "lr": lr_at(update - 1),
                    "minutes": (time.time() - start) / 60,
                }
                print(json.dumps(entry), flush=True)
                with open(args.out / "log.jsonl", "a") as log:
                    log.write(json.dumps(entry) + "\n")
                running, logged = 0.0, update
        if (step + 1) % 1000 == 0 or (step + 1) % len(examples) == 0:
            model.save_pretrained(args.out / "adapter")
        if (time.time() - start) / 3600 > args.hours:
            print(f"Stopping after {args.hours} h at example {step + 1} of {total}", flush=True)
            break
    model.save_pretrained(args.out / "adapter")
    if args.max_steps:
        return
    merged = model.merge_and_unload()
    # Training turned the cache off for gradient checkpointing; generation needs it back.
    merged.config.use_cache = True
    merged.save_pretrained(args.out / "merged", safe_serialization=True)
    processor.save_pretrained(args.out / "merged")


if __name__ == "__main__":
    main()
