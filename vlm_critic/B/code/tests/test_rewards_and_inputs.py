"""GRPO rewards, SFT inputs (loss only on the answer, prompt tokens = inference prompt tokens) and the chat layout."""

from __future__ import annotations

import os
import sys

import pytest

from vcb import guard
from vcb import paths as P

guard.install("train")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import grpo  # noqa: E402


def test_accuracy_reward():
    c = ["<think>the bowl is on the plate</think><answer>yes</answer>", "<think>x</think><answer> No </answer>",
         "<answer>yes", "no answer here", "<think>a</think><answer>maybe</answer>",
         [{"role": "assistant", "content": "<think>t</think><answer>no</answer>"}]]
    assert grpo.accuracy_reward(None, c, [1, 0, 0, 1, 1, 0]) == [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    assert grpo.accuracy_reward(None, c, [0, 1, 1, 0, 0, 1]) == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def test_format_reward():
    c = ["<think>a b</think><answer>yes</answer>", " <think>\nx\n</think>\n<answer> no </answer>\n",
         "<think>a</think><answer>yes</answer> extra", "<answer>yes</answer>", "<think>a<think>b</think><answer>no</answer>",
         "<think>a</think><answer>maybe</answer>"]
    assert grpo.format_reward(None, c) == [0.1, 0.1, 0.0, 0.0, 0.0, 0.0]


@pytest.fixture(scope="module")
def processor():
    if not os.path.exists(f"{P.BASE_MODEL}/tokenizer.json"):
        pytest.skip("base model not downloaded")
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(P.BASE_MODEL)


def test_sft_collator_masks_all_but_answer(processor):
    from vc import episodes as E
    from vc import prompts as PR
    from vcb import chat
    from vcb import sft_data
    from vcb import trainq as TQ

    rows = TQ.generate(list(E.load()), "demo", 64, seed=5)[:6]
    col = sft_data.Collator(processor)
    out = col(rows)
    for i, q in enumerate(rows):
        lab = out["labels"][i]
        kept = lab[lab != -100].tolist()
        assert kept == col.answer_ids[int(q["label"])]
        # the prompt tokens are those of the inference prompt (vcb.chat.prompt_text = A's runner)
        parts = PR.prompt(q, "answer")
        ref = processor(text=[chat.prompt_text(processor, parts)], images=[chat.load_images(parts)],
                        return_tensors="pt")["input_ids"][0].tolist()
        n = int(out["attention_mask"][i].sum())
        assert out["input_ids"][i, :n - 2].tolist() == ref


def test_chat_layout_matches_A_runner(processor):
    """A's Worker._chat: content = [{"type": "image"} | {"type": "text", "text": t}], one user message."""
    from vc import episodes as E
    from vc import prompts as PR
    from vcb import chat
    from vcb import trainq as TQ

    q = TQ.generate(list(E.load()), "demo", 64, seed=9)[0]
    for mode in PR.MODES:
        parts = PR.prompt(q, mode)
        content = [{"type": "image"} if p[0] == "image" else {"type": "text", "text": p[1]} for p in parts]
        a = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                          add_generation_prompt=True)
        assert chat.prompt_text(processor, parts) == a
