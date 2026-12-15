"""RD-Encoder (GOAL.md 4.1): Qwen3-VL-Embedding-2B over <T, T_sub, top and wrist images, state text>, no actions.

Input and pooling follow the model card's reference embedder (scripts/qwen3_vl_embedding.py of the checkpoint):
system = the instruction (ending in punctuation), user = [top image, wrist image, text], chat template with
add_generation_prompt=True, right padding, the last hidden state of the last attended token, L2-normalised. The
instruction is ours (the model card recommends a task-specific one); images are the 224x224 frames with
min_pixels = max_pixels = 224 * 224 (49 visual tokens each, GOAL.md 3.2). Queries and library segments use the same
format (the retrieval is symmetric: a micro-demo is described by its start frame).

DTW (training only): 25-step end-effector positions (state[:, :3] of the segment's frames, the last frame repeated
past the end), each axis normalised to [0, 1] by the training data's range (data/stats.json state_min / state_max,
policy + library splits), Euclidean local cost, the classic O(n^2) recursion; the cost is the sum along the path.
"""

from __future__ import annotations

import numpy as np

from iv.consts import IMG, K

INSTRUCTION = ("Represent this robot observation (task, current subtask, top and wrist camera images, robot state) "
               "for retrieving demonstration segments at the same stage of the same subtask.")


def text_of(task: str, t_sub: str, state_text: str) -> str:
    return f"Task: {task}\nSubtask: {t_sub}\nState: {state_text}"


def conversation(task: str, t_sub: str, state_text: str) -> list[dict]:
    return [{"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "image"},
                                         {"type": "text", "text": text_of(task, t_sub, state_text)}]}]


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    """a, b [n, 3] normalised positions -> DTW cost (sum of Euclidean distances along the optimal path)."""
    n, m = len(a), len(b)
    c = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = c[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m])


def dtw_many(a: np.ndarray, bs: np.ndarray) -> np.ndarray:
    """a [n, 3], bs [M, n, 3] -> [M] DTW costs (vectorised over M)."""
    n = a.shape[0]
    M, m = bs.shape[0], bs.shape[1]
    c = np.linalg.norm(a[None, :, None, :] - bs[:, None, :, :], axis=-1)  # [M, n, m]
    D = np.full((M, n + 1, m + 1), np.inf)
    D[:, 0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[:, i, j] = c[:, i - 1, j - 1] + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]),
                                                          D[:, i - 1, j - 1])
    return D[:, n, m]


def ee_traj(corpus, ep: int, f: int) -> np.ndarray:
    """[K, 3] normalised end-effector positions of frames f .. f + K - 1 (last frame repeated)."""
    e = corpus.eps[ep]
    idx = np.minimum(np.arange(f, f + K), e["length"] - 1)
    lo = np.asarray(corpus.stats["state_min"][:3])
    hi = np.asarray(corpus.stats["state_max"][:3])
    return (corpus.state[e["offset"] + idx, :3] - lo) / (hi - lo)


class Encoder:
    """Embeds frames with a Qwen3-VL(-Embedding) checkpoint. model: Qwen3VLForConditionalGeneration (its .model is
    the Qwen3VLModel the reference embedder uses; the LM head is tied and unused)."""

    def __init__(self, path: str, device="cuda", dtype=None, model=None, processor=None):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        from iv.policy_data import set_pixels

        self.torch = torch
        self.processor = processor or AutoProcessor.from_pretrained(path, padding_side="right")
        self.processor.tokenizer.padding_side = "right"
        set_pixels(self.processor, IMG * IMG)
        if model is None:
            model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=dtype or torch.bfloat16)
            model.to(device)
        self.model = model
        self.device = device

    def batch(self, items: list[dict]) -> dict:
        """items: dicts with task, t_sub, state_text, top, wrist -> processor outputs (CPU tensors)."""
        from PIL import Image

        convs = [conversation(it["task"], it["t_sub"], it["state_text"]) for it in items]
        texts = [self.processor.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in convs]
        imgs = []
        for it in items:
            imgs += [Image.fromarray(np.ascontiguousarray(it["top"])), Image.fromarray(np.ascontiguousarray(it["wrist"]))]
        return self.processor(text=texts, images=imgs, padding=True, return_tensors="pt")

    def forward(self, enc: dict, base=None):
        """-> [B, D] L2-normalised embeddings (float32), with grad if enabled. base: the Qwen3VLModel to call
        (default self.model.model; training passes its DDP wrapper)."""
        torch = self.torch
        base = base if base is not None else self.model.model
        enc = {k: v.to(self.device) for k, v in enc.items()}
        kw = {k: enc[k] for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw",
                                  "mm_token_type_ids") if k in enc}
        out = base(**kw)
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
