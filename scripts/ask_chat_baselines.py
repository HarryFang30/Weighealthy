"""Fill a baseline kit's results.csv by asking ChatGPT through Codex and Claude through the API.

Each answer is saved raw under <kit>/raw/ before it is parsed, so a stopped run resumes where it
left off. The kit comes from `weighealthy baseline export`; see ADR 0017.

    pip install anthropic                       # Claude, with ANTHROPIC_API_KEY set
    codex login                                 # ChatGPT, signed in with a ChatGPT plan
    python scripts/ask_chat_baselines.py --kit runs/baseline_kit --service chatgpt
    python scripts/ask_chat_baselines.py --kit runs/baseline_kit --service claude \
        --model claude-sonnet-5-5
    python scripts/ask_chat_baselines.py --kit runs/baseline_kit --service claude \
        --model claude-opus-5-5 --label claude-opus

Run the services one after another, or in parallel and then once more each with nothing left to
ask, since each run rewrites results.csv.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEFAULT_MODEL = {"claude": "claude-opus-5-5", "chatgpt": "gpt-6-astra"}
ANSWER = re.compile(r"\{[^{}]*\"mass_g\"[^{}]*\}")


def images(dish_dir: Path, mode: str) -> list[Path]:
    """The photos of one chat: the Top-down View alone, or it first and then the Side Views."""
    if mode == "single":
        return sorted(dish_dir.glob("single.*"))
    views = sorted((dish_dir / "multi").iterdir())
    return [p for p in views if p.stem == "rgb"] + [p for p in views if p.stem != "rgb"]


def parse(text: str) -> dict[str, float] | None:
    """The last answer in the prompt's JSON form, or None."""
    matches = ANSWER.findall(text)
    if not matches:
        return None
    try:
        answer = json.loads(matches[-1])
        return {"mass_g": float(answer["mass_g"]), "energy_kcal": float(answer["energy_kcal"])}
    except (ValueError, KeyError):
        return None


def ask_claude(client, model: str, effort: str, paths: list[Path], prompt: str) -> str:
    content = []
    for path in paths:
        media_type = "image/png" if path.suffix == ".png" else "image/jpeg"
        data = base64.standard_b64encode(path.read_bytes()).decode()
        content.append(
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
        )
    content.append({"type": "text", "text": prompt})
    response = client.messages.create(
        model=model,
        max_tokens=16000,
        output_config={"effort": effort},
        messages=[{"role": "user", "content": content}],
    )
    if response.stop_reason == "refusal":
        return f"REFUSAL {response.stop_details}"
    return "".join(block.text for block in response.content if block.type == "text")


def ask_codex(model: str, effort: str, paths: list[Path], prompt: str) -> str:
    with tempfile.TemporaryDirectory() as work:
        answer = Path(work) / "answer.txt"
        command = [
            "codex", "exec", "-m", model, "-c", f'model_reasoning_effort="{effort}"',
            "-s", "read-only", "--skip-git-repo-check", "--ephemeral", "-o", str(answer),
        ]  # fmt: skip
        command += [f"--image={path}" for path in paths]
        command += ["--", prompt]
        result = subprocess.run(
            command, cwd=work, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900
        )
        if answer.exists():
            return answer.read_text()
        return f"CODEX_FAILED exit={result.returncode}\n{result.stderr[-2000:]}"


def write_results(kit: Path, label: str, model_note: str, raw_dir: Path) -> int:
    """Fill this label's rows from the raw answers, adding the rows if the sheet has none."""
    # Read just before writing, so rows another run filled meanwhile are kept.
    with open(kit / "results.csv") as handle:
        rows = list(csv.DictReader(handle))
    if not any(row["service"] == label for row in rows):
        first = rows[0]["service"]
        blank = {"mass_g": "", "energy_kcal": "", "model": "", "date": ""}
        rows += [{**row, **blank, "service": label} for row in rows if row["service"] == first]
    today = datetime.date.today().isoformat()
    for row in rows:
        if row["service"] != label:
            continue
        raw = raw_dir / f"{label}_{row['mode']}_{row['dish_id']}.txt"
        answer = parse(raw.read_text()) if raw.exists() else None
        if answer:
            row.update({key: f"{value:g}" for key, value in answer.items()})
            row.update(model=model_note, date=today)
    with open(kit / "results.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return sum(1 for row in rows if row["service"] == label and row["mass_g"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--service", choices=["claude", "chatgpt"], required=True)
    parser.add_argument("--model", help="Model ID; defaults to the service's model above.")
    parser.add_argument("--effort", default="high", help="Reasoning effort, for both services.")
    parser.add_argument("--label", help="Service name in results.csv and raw/; default --service.")
    parser.add_argument("--modes", nargs="+", default=["single", "multi"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Ask about the first N Dishes only.")
    args = parser.parse_args()

    label = args.label or args.service
    model = args.model or DEFAULT_MODEL[args.service]
    via = "API" if args.service == "claude" else "Codex CLI on a ChatGPT plan"
    model_note = f"{model} ({via}, effort {args.effort})"
    prompt = (args.kit / "prompt.txt").read_text().strip()
    raw_dir = args.kit / "raw"
    raw_dir.mkdir(exist_ok=True)
    with open(args.kit / "results.csv") as handle:
        dishes = list(dict.fromkeys(row["dish_id"] for row in csv.DictReader(handle)))
    dishes = dishes[: args.limit]

    client = None
    if args.service == "claude":
        import anthropic

        client = anthropic.Anthropic(max_retries=5)

    jobs = []
    for dish in dishes:
        for mode in args.modes:
            raw = raw_dir / f"{label}_{mode}_{dish}.txt"
            if not (raw.exists() and parse(raw.read_text())):
                jobs.append((dish, mode, raw))
    print(f"{len(jobs)} chats to ask", flush=True)

    def ask(dish: str, mode: str, raw: Path) -> str:
        paths = images(args.kit / "dishes" / dish, mode)
        if client is not None:
            text = ask_claude(client, model, args.effort, paths, prompt)
        else:
            text = ask_codex(model, args.effort, paths, prompt)
        raw.write_text(text)
        return f"{dish} {mode}, {len(paths)} photos: {parse(text) or text[:200]!r}"

    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(ask, *job): job for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                print(f"[{done}/{len(jobs)}] {future.result()}", flush=True)
            except Exception as error:  # the chat is asked again on the next run
                dish, mode, _ = futures[future]
                print(f"[{done}/{len(jobs)}] {dish} {mode} failed: {error!r}", flush=True)

    filled = write_results(args.kit, label, model_note, raw_dir)
    print(f"results.csv: {filled} {label} rows filled", flush=True)


if __name__ == "__main__":
    main()
