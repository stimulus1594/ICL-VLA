"""Frozen RD-Encoder (GOAL.md 3.2, 5.3): ported from ici_vla iv/retriever.py + iv/text.py at de9e60b (iv_m3^{commit};
verbatim copies in vendor/iv_de9e60b, sha256 in vendor/SHA256SUMS). RD environment only (env_rd.sh: torch,
transformers 5.5.4); no JAX.

Input and pooling are those of the original wrapper: system = INSTRUCTION, user = [top image, wrist image, text
"Task: <T>\nSubtask: <T_sub>\nState: <8 integers>"], chat template with add_generation_prompt=True, right padding,
min_pixels = max_pixels = 224 * 224 (49 visual tokens per image), the last hidden state of the last attended token,
L2-normalised (float32). The state text maps every state dimension linearly from ENC_STATS [min, max] to an integer
0..1000 (rint, clipped) - iv.text.to_bins / state_to_text. Only the Subtask line's content differs from ICI-VLA: it is
the known stage's subtask_text (psr.stage) instead of ICI's VLM-named gripper segment.
"""

from __future__ import annotations

import json

import numpy as np

IMG = 224
NUM_BINS = 1000
INSTRUCTION = ("Represent this robot observation (task, current subtask, top and wrist camera images, robot state) "
               "for retrieving demonstration segments at the same stage of the same subtask.")


def load_stats(path) -> dict:
    return json.load(open(path))


def to_bins(x, lo, hi) -> np.ndarray:
    x, lo, hi = (np.asarray(v, dtype=np.float64) for v in (x, lo, hi))
    b = np.rint((x - lo) / (hi - lo) * NUM_BINS)
    return np.clip(b, 0, NUM_BINS).astype(np.int64)


def state_to_text(state, stats: dict) -> str:
    return " ".join(str(int(v)) for v in to_bins(np.asarray(state).reshape(-1), stats["state_min"], stats["state_max"]))


def text_of(task: str, t_sub: str, state_text: str) -> str:
    return f"Task: {task}\nSubtask: {t_sub}\nState: {state_text}"


def conversation(task: str, t_sub: str, state_text: str) -> list[dict]:
    return [{"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                         {"type": "text", "text": text_of(task, t_sub, state_text)}]}]


def set_pixels(processor, pixels: int) -> None:
    ip = processor.image_processor
    ip.size = {"shortest_edge": pixels, "longest_edge": pixels}
    for k in ("min_pixels", "max_pixels"):
        if hasattr(ip, k):
            setattr(ip, k, pixels)


class Encoder:
    """Qwen3VLForConditionalGeneration checkpoint; .model is the Qwen3VLModel the reference embedder calls."""

    def __init__(self, path: str, device="cuda", dtype=None):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(path, padding_side="right")
        self.processor.tokenizer.padding_side = "right"
        set_pixels(self.processor, IMG * IMG)
        model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=dtype or torch.bfloat16)
        model.to(device)
        model.eval()
        self.model = model
        self.device = device

    def batch(self, items: list[dict]) -> dict:
        """items: dicts with task, t_sub, state_text, top, wrist (uint8 224x224x3)."""
        from PIL import Image

        convs = [conversation(it["task"], it["t_sub"], it["state_text"]) for it in items]
        texts = [self.processor.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in convs]
        imgs = []
        for it in items:
            imgs += [Image.fromarray(np.ascontiguousarray(it["top"])), Image.fromarray(np.ascontiguousarray(it["wrist"]))]
        return self.processor(text=texts, images=imgs, padding=True, return_tensors="pt")

    def forward(self, enc: dict):
        torch = self.torch
        enc = {k: v.to(self.device) for k, v in enc.items()}
        kw = {k: enc[k] for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw",
                                  "mm_token_type_ids") if k in enc}
        out = self.model.model(**kw)
        h = out.last_hidden_state
        am = enc["attention_mask"]
        col = am.shape[1] - am.flip(dims=[1]).argmax(dim=1) - 1
        e = h[torch.arange(h.shape[0], device=h.device), col].float()
        return torch.nn.functional.normalize(e, p=2, dim=-1)

    def embed(self, items: list[dict], batch_size: int = 64) -> np.ndarray:
        torch = self.torch
        outs = []
        with torch.no_grad():
            for i in range(0, len(items), batch_size):
                outs.append(self.forward(self.batch(items[i:i + batch_size])).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, 1), np.float32)
