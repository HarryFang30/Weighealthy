"""Name the foods on OmniFood8K plates, without measuring them, to score recognition alone.

Recognizers:
  free    free naming as the shipped pipeline asks it, from up to four Views
  menu    choosing from the 165-dish Menu; --model picks the checkpoint, --variant names it

    python scripts/name_plates.py --split test --recognizer menu --variant tuned \
        --model models/menu-lora/merged --out runs/recognition/names

Writes one JSON line per plate to <out>/omnifood8k_<split>.<variant>.<shard>.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from weighealthy.data.omnifood8k import OmniFood8K, dish_names
from weighealthy.recognition.base import RecognitionError
from weighealthy.recognition.menu import MenuRecognizer

# The datasets and the weights; see scripts/README.md.
DATA = Path(os.environ.get("WEIGHEALTHY_DATASETS", "data"))
MODELS = Path(os.environ.get("WEIGHEALTHY_MODELS", "models"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--recognizer", choices=("free", "menu"), required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--model", default=str(MODELS / "Qwen3.5-4B"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()

    from weighealthy.recognition.qwen import QwenChat, QwenRecognizer

    data = OmniFood8K(DATA / "omnifood8k/0-OminiFood8k")
    dish_ids = sorted(data.split(args.split))[args.shard :: args.shards]
    menu = sorted(set(dish_names().values()))
    chat = QwenChat(args.model, "cuda")
    recognizer = (
        MenuRecognizer(chat, menu, max_views=2)
        if args.recognizer == "menu"
        else QwenRecognizer(chat, max_views=4)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / f"omnifood8k_{args.split}.{args.variant}.{args.shard}.jsonl"
    done = set()
    if output.exists():
        done = {json.loads(line)["dish_id"] for line in output.read_text().splitlines()}
    with open(output, "a") as handle:
        for n, dish_id in enumerate(d for d in dish_ids if d not in done):
            try:
                names, error = recognizer.recognize(data.dish(dish_id).views), ""
            except RecognitionError as failure:
                names, error = [], repr(failure)[:200]
            row = {"dish_id": dish_id, "variant": args.variant, "names": names, "error": error}
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            if n % 100 == 0:
                print(args.shard, n, dish_id, names, flush=True)


if __name__ == "__main__":
    main()
