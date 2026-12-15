"""Data pipeline for pi0.5-RICL on the regenerated LIBERO demos.

Raw samples use the same keys as the RICL port (retrieved_{i}_top_image, ..., query_prompt; see
libero_icl.retrieval / RiclLiberoDataset). `IclTransform` turns them into the stacked IclObservation layout:
  image[cam]      uint8 [nb, 224, 224, 3]   (nb = num_retrieved + 1, query last)
  image_mask[cam] bool  [nb]
  tokens          int32 [nb, prefix_len + postfix_len]
  token_mask      bool  [nb, prefix_len + postfix_len]
  token_ar        bool  [nb, prefix_len + postfix_len]  (True on the retrieved action tokens -> causal)
  actions         float32 [horizon, action_dim]          (query chunk, training only, normalized, zero-padded)
  context_actions float32 [num_retrieved, horizon, action_dim]  (retrieved chunks, normalized, zero-padded; only with
                  context_actions=True, for the action_context model)
States and actions are quantile-normalized with the initial checkpoint's norm stats (pi05_libero), no extra delta.

Prompt dropout (v3): with probability `prompt_dropout` the task instruction is removed from every block (query and
retrieved: "Task: , State: ..."), so the behaviour has to be read from the retrieved images and actions; in LIBERO's
multi-task scenes the image alone does not tell which task to do. `no_prompt=True` always removes it (evaluation of
demonstration-only conditioning).
"""

from __future__ import annotations

import json
import random

import numpy as np

CAMERAS = {"base_0_rgb": "top_image", "left_wrist_0_rgb": "wrist_image"}


def load_norm_stats(path: str) -> dict[str, dict[str, np.ndarray]]:
    stats = json.load(open(path))["norm_stats"]
    return {k: {kk: np.asarray(vv, dtype=np.float32) for kk, vv in v.items()} for k, v in stats.items()}


def quantile_normalize(x: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    q01, q99 = stats["q01"][..., : x.shape[-1]], stats["q99"][..., : x.shape[-1]]
    return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def quantile_unnormalize(x: np.ndarray, stats: dict[str, np.ndarray]) -> np.ndarray:
    q01, q99 = stats["q01"][..., : x.shape[-1]], stats["q99"][..., : x.shape[-1]]
    return (x + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01


class IclTransform:
    def __init__(self, norm_stats: dict, num_retrieved: int, action_dim: int = 32, prefix_len: int = 64,
                 postfix_len: int = 64, env_action_dim: int = 7, context_actions: bool = False,
                 prompt_dropout: float = 0.0, no_prompt: bool = False):
        from openpi.models import tokenizer as _tokenizer

        fast = _tokenizer.FASTTokenizer(max_len=prefix_len + postfix_len)
        self._pg = fast._paligemma_tokenizer
        self._fast = fast._fast_tokenizer
        self._fast_to_pg = fast._act_tokens_to_paligemma_tokens
        self._action_prefix = self._pg.encode("Action: ")
        self._bar = self._pg.encode("|")
        self.norm_stats = norm_stats
        self.num_retrieved = num_retrieved
        self.action_dim = action_dim
        self.env_action_dim = env_action_dim
        self.prefix_len = prefix_len
        self.postfix_len = postfix_len
        self.context_actions = context_actions
        self.prompt_dropout = prompt_dropout
        self.no_prompt = no_prompt
        self.num_truncated = 0

    def _text(self, prompt: str, state_n: np.ndarray, actions_n: np.ndarray | None):
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        disc = np.digitize(state_n, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        prefix = self._pg.encode(f"Task: {cleaned}, State: {' '.join(map(str, disc))};\n", add_bos=True)
        if actions_n is None:
            postfix, post_ar = list(self._action_prefix), [False] * len(self._action_prefix)
        else:
            fast_tokens = self._fast_to_pg(self._fast(actions_n[None])[0]).tolist()
            postfix = list(self._action_prefix) + fast_tokens + list(self._bar)
            post_ar = [True] * len(postfix)
        if len(prefix) > self.prefix_len or len(postfix) > self.postfix_len:
            self.num_truncated += 1
            prefix, postfix, post_ar = prefix[: self.prefix_len], postfix[: self.postfix_len], post_ar[: self.postfix_len]
        pad_pre, pad_post = self.prefix_len - len(prefix), self.postfix_len - len(postfix)
        tokens = prefix + [0] * pad_pre + postfix + [0] * pad_post
        mask = [True] * len(prefix) + [False] * pad_pre + [True] * len(postfix) + [False] * pad_post
        ar = [False] * self.prefix_len + post_ar + [False] * pad_post
        return tokens, mask, ar

    def __call__(self, data: dict) -> dict:
        prefixes = [f"retrieved_{i}_" for i in range(self.num_retrieved)] + ["query_"]
        # Python's `random` is seeded per data-loader worker by torch, so the dropout pattern is reproducible.
        drop_prompt = self.no_prompt or (self.prompt_dropout > 0 and random.random() < self.prompt_dropout)
        tokens, masks, ars, context = [], [], [], []
        for p in prefixes:
            state_n = quantile_normalize(np.asarray(data[f"{p}state"], dtype=np.float32), self.norm_stats["state"])
            actions_n = None
            if p != "query_":
                actions = np.asarray(data[f"{p}actions"], dtype=np.float32)[:, : self.env_action_dim]
                actions_n = quantile_normalize(actions, self.norm_stats["actions"])
                context.append(np.pad(actions_n, ((0, 0), (0, self.action_dim - actions_n.shape[-1]))))
            t, m, a = self._text("" if drop_prompt else data[f"{p}prompt"], state_n, actions_n)
            tokens.append(t)
            masks.append(m)
            ars.append(a)
        out = {
            "image": {cam: np.stack([np.asarray(data[f"{p}{key}"]) for p in prefixes]) for cam, key in CAMERAS.items()},
            "image_mask": {cam: np.ones(len(prefixes), dtype=bool) for cam in CAMERAS},
            "tokens": np.asarray(tokens, dtype=np.int32),
            "token_mask": np.asarray(masks, dtype=bool),
            "token_ar": np.asarray(ars, dtype=bool),
        }
        if self.context_actions:
            out["context_actions"] = np.stack(context).astype(np.float32)
        if "query_actions" in data:
            a = quantile_normalize(np.asarray(data["query_actions"], dtype=np.float32), self.norm_stats["actions"])
            out["actions"] = np.pad(a, ((0, 0), (0, self.action_dim - a.shape[-1]))).astype(np.float32)
        return out


class IclLiberoDataset:
    """Every frame of the priming episodes is a query; its context is the first K entries of the within-task kNN list
    (other episodes of the same task, nearest first), same as RICL / RiclLiberoDataset."""

    def __init__(self, data_dir: str, task_ids: list[int], num_retrieved: int, horizon: int, transform: IclTransform | None):
        from libero_icl.episodes import list_episodes

        self.k = num_retrieved
        self.horizon = horizon
        self.transform = transform
        self.episodes = {(ep.task_id, ep.ep): ep for ep in list_episodes(data_dir, task_ids)}
        self.states = {key: ep.load("state", mmap=False) for key, ep in self.episodes.items()}
        self.actions = {key: ep.load("actions", mmap=False) for key, ep in self.episodes.items()}
        self.knn = {key: np.load(ep.path / "knn.npz")["retrieved"][:, : self.k] for key, ep in self.episodes.items()}
        self.index = np.array([(t, e, s) for (t, e), ep in self.episodes.items() for s in range(ep.length)], dtype=np.int32)

    def _frame(self, key, step: int, prefix: str, data: dict) -> None:
        from libero_icl.episodes import action_chunk

        ep = self.episodes[key]
        data[f"{prefix}top_image"] = np.asarray(ep.load("top_image")[step])
        data[f"{prefix}wrist_image"] = np.asarray(ep.load("wrist_image")[step])
        data[f"{prefix}state"] = self.states[key][step]
        data[f"{prefix}actions"] = action_chunk(self.actions[key], step, self.horizon)
        data[f"{prefix}prompt"] = ep.prompt

    def __getitem__(self, index) -> dict:
        task_id, ep, step = (int(x) for x in self.index[int(index)])
        data = {}
        for ct, (r_ep, r_step) in enumerate(self.knn[(task_id, ep)][step]):
            self._frame((task_id, int(r_ep)), int(r_step), f"retrieved_{ct}_", data)
        self._frame((task_id, ep), step, "query_", data)
        return self.transform(data) if self.transform is not None else data

    def __len__(self) -> int:
        return len(self.index)
