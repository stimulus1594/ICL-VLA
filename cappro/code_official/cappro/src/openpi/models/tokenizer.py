import logging
from pathlib import Path

import numpy as np
import sentencepiece


class PaligemmaTokenizer:
    def __init__(self, max_len: int = 48):
        self._max_len = max_len

        path = Path(__file__).resolve().parents[3] / "assets" / "paligemma_tokenizer.model"
        if not path.is_file():
            raise FileNotFoundError(f"Bundled tokenizer not found: {path}")
        with path.open("rb") as f:
            self._tokenizer = sentencepiece.SentencePieceProcessor(model_proto=f.read())
        self._hand_side_token_ids = np.asarray(
            [
                token_id
                for text in ("left", " left", "Left", " Left", "right", " right", "Right", " Right")
                for token_id in self._tokenizer.encode(text)
            ],
            dtype=np.int32,
        )
        self._hand_token_ids = np.asarray(
            [token_id for text in ("hand", " hand", "Hand", " Hand") for token_id in self._tokenizer.encode(text)],
            dtype=np.int32,
        )

    def tokenize(self, prompt: str, state: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            # This is the Pi05 format, where the state is part of the discrete language input.
            discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
            state_str = " ".join(map(str, discretized_state))
            full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            tokens = self._tokenizer.encode(full_prompt, add_bos=True)
        else:
            # This is the Pi0 format, where the state is part of the continuous action expert input.
            # tokenize "\n" separately as the "start of answer" token
            tokens = self._tokenizer.encode(cleaned_text, add_bos=True) + self._tokenizer.encode("\n")
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            mask = [True] * tokens_len + padding
            tokens = tokens + padding
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len

        return np.asarray(tokens), np.asarray(mask)

    def tokenize_caption_teacher_forcing(
        self, caption: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Tokenize a caption into shifted inputs and next-token targets.

        The returned arrays are padded to ``max_len``. Unlike prompt tokenization,
        captions are never silently truncated because that would remove supervised
        targets without making the data error visible.
        """
        cleaned_text = caption.strip().replace("_", " ").replace("\n", " ")
        if not cleaned_text:
            raise ValueError("Caption must not be empty.")

        sequence = self._tokenizer.encode(cleaned_text, add_bos=True, add_eos=True)
        input_tokens = sequence[:-1]
        target_tokens = sequence[1:]
        token_count = len(input_tokens)
        if token_count > self._max_len:
            raise ValueError(
                f"Caption teacher-forcing length ({token_count}) exceeds max length ({self._max_len}). "
                "Increase caption_max_len instead of truncating supervision."
            )

        pad_id = max(self._tokenizer.pad_id(), 0)
        padding = self._max_len - token_count
        input_tokens = np.asarray(input_tokens + [pad_id] * padding, dtype=np.int32)
        target_tokens = np.asarray(target_tokens + [pad_id] * padding, dtype=np.int32)
        input_mask = np.arange(self._max_len) < token_count
        loss_mask = input_mask.copy()

        side_mask = np.isin(target_tokens, self._hand_side_token_ids)
        followed_by_hand = np.concatenate([np.isin(target_tokens[1:], self._hand_token_ids), np.asarray([False])])
        hand_side_mask = np.logical_and(loss_mask, np.logical_and(side_mask, followed_by_hand))

        return input_tokens, input_mask, target_tokens, loss_mask, hand_side_mask
