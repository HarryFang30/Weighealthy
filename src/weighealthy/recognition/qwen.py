"""Vision-language model access through Qwen3.5 (https://huggingface.co/Qwen/Qwen3.5-4B)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from weighealthy.domain import DirectEstimate, View
from weighealthy.recognition.base import (
    DIRECT_ESTIMATE_PROMPT,
    FOOD_LIST_PROMPT,
    parse_food_list,
    parse_totals,
    select_views,
)

# Models often reason before they give totals, and a cut-off answer has no totals to read.
TOTALS_ANSWER_TOKENS = 1024


class QwenChat:
    """Send images and a prompt to a Qwen3.5 model and return its text answer."""

    def __init__(self, model: str, device: str) -> None:
        self._processor = AutoProcessor.from_pretrained(model)
        self._model = AutoModelForMultimodalLM.from_pretrained(
            model, dtype=torch.bfloat16, device_map=device
        ).eval()

    @torch.inference_mode()
    def ask(self, image_paths: Sequence[Path], prompt: str, max_new_tokens: int = 256) -> str:
        content = [{"type": "image", "image": str(path)} for path in image_paths]
        content.append({"type": "text", "text": prompt})
        inputs = self._processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(self._model.device)
        output = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        answer_tokens = output[0, inputs["input_ids"].shape[1] :]
        return self._processor.decode(answer_tokens, skip_special_tokens=True)


class QwenRecognizer:
    def __init__(self, chat: QwenChat, max_views: int = 4) -> None:
        self._chat = chat
        self._max_views = max_views

    def recognize(self, views: Sequence[View]) -> list[str]:
        selected = select_views(views, self._max_views)
        answer = self._chat.ask([view.path for view in selected], FOOD_LIST_PROMPT)
        return parse_food_list(answer)


class QwenDirectEstimator:
    def __init__(self, chat: QwenChat, max_views: int = 1) -> None:
        self._chat = chat
        self._max_views = max_views

    def estimate_totals(self, views: Sequence[View]) -> DirectEstimate:
        selected = select_views(views, self._max_views)
        answer = self._chat.ask(
            [view.path for view in selected], DIRECT_ESTIMATE_PROMPT, TOTALS_ANSWER_TOKENS
        )
        return parse_totals(answer)
