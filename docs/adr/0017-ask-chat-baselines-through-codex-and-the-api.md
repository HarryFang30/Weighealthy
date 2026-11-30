# Ask the chat baselines through Codex and the API

ADR 0003 had people paste each Dish into the Claude and ChatGPT websites. The sheet was still empty on 2026-11-30, and a trial in the ChatGPT website took about a minute per chat, which is 100 minutes for one service. This record replaces ADR 0003's way of asking. Its kit, prompt and scoring stay.

## Decision

`scripts/ask_chat_baselines.py` asks each chat of the kit in a fresh conversation and writes the answers into `results.csv`, keeping each raw answer under `raw/`.

- **ChatGPT through the Codex CLI**, signed in with a ChatGPT plan, so it costs no API budget. The website's GPT-6.2 is not offered to ChatGPT accounts in Codex, so the rows are `gpt-6-astra` at reasoning effort `high`, in a read-only sandbox. They are what OpenAI's newest model gives through a ChatGPT subscription, not a copy of the website.
- **Claude through the Messages API**, Claude Opus 5.5 and Claude Sonnet 5.5 at effort `high`, with adaptive thinking and no fallback model, so each row is the model it names. The sheet labels them `claude-opus` and `claude`.
- **Each chat gets the kit's prompt and photos and nothing else.** The Top-down View comes first among the nine photos.
- **`weighealthy baseline evaluate` compares each baseline with the first pipeline run** by a paired bootstrap, besides the error table it already printed.

## What it gave

The 50 kit Dishes from Nutrition5k's test split, with mean true values of 200 g and 248 kcal. No chat failed or was refused.

| Method | Photos | Mass | Energy |
|---|---|---|---|
| Pipeline fused with the Direct Estimate | Top-down and 8 side | **49.8 g (24.9%)** | 74.2 kcal (29.9%) |
| Claude Opus 5.5 | Top-down and 8 side | 51.1 g (25.6%) | **68.6 kcal (27.7%)** |
| Claude Opus 5.5 | Top-down | 54.5 g (27.2%) | 76.9 kcal (31.1%) |
| Claude Sonnet 5.5 | Top-down | 60.9 g (30.4%) | 71.2 kcal (28.7%) |
| ChatGPT, gpt-6-astra | Top-down and 8 side | 62.8 g (31.4%) | 91.7 kcal (37.0%) |
| Claude Sonnet 5.5 | Top-down and 8 side | 63.8 g (31.9%) | 84.0 kcal (33.9%) |
| ChatGPT, gpt-6-astra | Top-down | 66.8 g (33.4%) | 85.4 kcal (34.5%) |
| Pipeline | Top-down | 94.1 g (47.1%) | 147.8 kcal (59.6%) |

Each baseline minus the fused pipeline, with 95% intervals:

| Baseline | Photos | Mass | Energy |
|---|---|---|---|
| Claude Opus 5.5 | 9 | +1.4 g (-15.7 to +17.0) | -5.6 kcal (-31.2 to +18.2) |
| Claude Opus 5.5 | 1 | +4.7 g (-11.2 to +20.3) | +2.7 kcal (-25.0 to +29.0) |
| Claude Sonnet 5.5 | 1 | +11.1 g (-7.2 to +29.0) | -3.0 kcal (-26.6 to +20.0) |
| Claude Sonnet 5.5 | 9 | +14.0 g (-4.8 to +32.7) | +9.7 kcal (-17.7 to +36.4) |
| ChatGPT, gpt-6-astra | 9 | +13.1 g (-3.8 to +28.2) | +17.5 kcal (-17.8 to +49.9) |
| ChatGPT, gpt-6-astra | 1 | +17.0 g (-0.8 to +33.1) | +11.2 kcal (-20.8 to +38.9) |

- **No baseline differs clearly from the fused pipeline on 50 Dishes.** Every interval holds zero. The Fused Estimate has the lowest mass error, and Claude Opus 5.5 with nine photos is level with it.
- **More photos helped the chat models little.** Nine photos lowered Opus 5.5's mass error by 3.4 g and ChatGPT's by 4.0 g, and raised Sonnet 5.5's by 2.9 g. The pipeline's is 94.1 g from the Top-down View alone and 49.8 g fused with nine photos; without fusion, nine photos were 17.4 g better than one on the full test split (see results.md).
- **The pipeline gives more than totals.** It measures each food's mass and outlines it, which the chat models were not asked for.

The Nutrition5k test split was read here a third time, for the 50 kit Dishes. The pipeline runs are the v0.2.0 ones, and no choice was made on this scoring.

## To reproduce

```bash
weighealthy baseline export --output runs/baseline_kit --dishes 50
python scripts/ask_chat_baselines.py --kit runs/baseline_kit --service chatgpt
python scripts/ask_chat_baselines.py --kit runs/baseline_kit --service claude --model claude-sonnet-5-5
python scripts/ask_chat_baselines.py --kit runs/baseline_kit --service claude --model claude-opus-5-5 \
    --label claude-opus
weighealthy baseline evaluate --results runs/baseline_kit/results.csv \
    --compare-run runs/nutrition5k/multi_view_omega_fused_test \
    --calibration runs/nutrition5k/multi_view_omega_fused_fit/calibration.json \
    --compare-run runs/nutrition5k/single_view_test \
    --calibration runs/nutrition5k/single_view_fit/calibration.json
```

The Claude rows need `pip install anthropic` and `ANTHROPIC_API_KEY`, and the ChatGPT rows `codex login` with a ChatGPT plan. The models answer differently on another day, so a rerun gives other numbers.
