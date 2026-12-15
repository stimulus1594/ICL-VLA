"""SFT inputs (GOAL.md 5.3, 5.4): answer-mode prompts of vc.prompts, the answer "yes" / "no" followed by <|im_end|>; the
loss covers only these answer tokens.

The prompt string is rendered exactly as at inference (vcb.chat.prompt_text = A's runner), so the model is trained on the
token sequence it is scored on; the answer follows the generation prompt "<|im_start|>assistant\\n".
"""

from __future__ import annotations

import json

import torch

from vc import prompts as PR
from vcb import chat

MODE = "answer"
IGNORE = -100


class Collator:
    def __init__(self, processor, mode: str = MODE):
        self.processor = processor
        self.mode = mode
        tok = processor.tokenizer
        self.answer_ids = {lab: tok.encode(chat.ANSWERS[lab] + "<|im_end|>", add_special_tokens=False) for lab in (0, 1)}
        for ids in self.answer_ids.values():
            if len(ids) != 2:
                raise ValueError(f"answer tokenization {ids}")

    def __call__(self, rows: list[dict]) -> dict:
        qs = [json.loads(r["q"]) if isinstance(r.get("q"), str) else r for r in rows]
        texts, images, n_ans = [], [], []
        for q in qs:
            parts = PR.prompt(q, self.mode)
            images.append(chat.load_images(parts))
            texts.append(chat.prompt_text(self.processor, parts) + chat.ANSWERS[int(q["label"])] + "<|im_end|>")
            n_ans.append(len(self.answer_ids[int(q["label"])]))
        out = self.processor(text=texts, images=images, padding=True, padding_side="right", return_tensors="pt")
        ids, att = out["input_ids"], out["attention_mask"]
        labels = torch.full_like(ids, IGNORE)
        lengths = att.sum(1)
        for i, (L, n) in enumerate(zip(lengths.tolist(), n_ans)):
            labels[i, L - n:L] = ids[i, L - n:L]
            want = self.answer_ids[int(qs[i]["label"])]
            if ids[i, L - n:L].tolist() != want:
                raise AssertionError(f"answer tokens {ids[i, L - n:L].tolist()} != {want}")
        out["labels"] = labels
        return out
