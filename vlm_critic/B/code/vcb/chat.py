"""vc prompt parts -> chat messages and images (GOAL.md 3.4: the zero-shot models and B's models use the same prompts).

A prompt from vc.prompts.prompt(q, mode) is a list of ("text", str) and ("image", (episode_id, cam, frame)) parts. The
images are always the vc.frames-unified frames read by vc.sources.read_frames. The chat layout is the one of A's runner
(vc_code/scripts/run_vlm.py Worker._chat): one user message whose content lists the parts in order, no system message,
the processor's chat template with the generation prompt.
"""

from __future__ import annotations

import collections

from PIL import Image

from vc import prompts as PR
from vc import sources as S

ANSWERS = {1: "yes", 0: "no"}


def image_refs(parts) -> list[tuple]:
    return [p[1] for p in parts if p[0] == "image"]


def load_images(parts) -> list[Image.Image]:
    """PIL images of the image parts, in order (frames of one episode and camera are read together)."""
    refs = image_refs(parts)
    by_ep = collections.defaultdict(list)
    for eid, cam, f in refs:
        by_ep[(eid, cam)].append(f)
    got = {}
    for (eid, cam), fs in by_ep.items():
        for f, img in zip(fs, S.read_frames(eid, cam, fs)):
            got[(eid, cam, f)] = Image.fromarray(img)
    return [got[r] for r in refs]


def messages(parts, images: list | None = None) -> list[dict]:
    """One user message; image parts become {"type": "image"} (with the PIL image when `images` is given)."""
    content, i = [], 0
    for kind, val in parts:
        if kind == "image":
            item = {"type": "image"}
            if images is not None:
                item["image"] = images[i]
            i += 1
            content.append(item)
        else:
            content.append({"type": "text", "text": val})
    return [{"role": "user", "content": content}]


def prompt_text(processor, parts) -> str:
    """The prompt string exactly as A's runner renders it (tokenize=False, add_generation_prompt=True)."""
    return processor.apply_chat_template(messages(parts), tokenize=False, add_generation_prompt=True)


def query_parts(q: dict, mode: str):
    return PR.prompt(q, mode)
