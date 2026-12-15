"""Prompts of the policies R1 / R2 / R3 (GOAL.md 4.2): one chat (system, user, assistant) in Qwen3-VL's template.

System: VLA-0's system message (rv_train/models/qwen/model.py) for 25 steps, 7 dimensions, 0-1000, with "images"
for its "image" (two cameras here, VLA-0 tiles them into one image); R2 / R3 add one sentence on the demonstrations.
User (R2 / R3): three retrieved micro-demos, then the query; each block is
    "<Demonstration i | Current observation>.\\nTask: T\\nSubtask: T_sub\\nObservation (top camera, wrist camera):"
    <top image><wrist image>
    "\\nState: s1 ... s8\\nActions:" [" a1 ... a175\\n\\n" for a demonstration]
User (R1): the query block without the subtask line. Assistant: the 175 integers of the target.
Images are the 224x224 frames (49 visual tokens each). Training (HF processor) and inference (vLLM) build the
prompt with the same function; tests/test_prompts.py checks that both give the same token ids.
"""

from __future__ import annotations

from iv.consts import ACT_DIM, K, NUM_BINS, NUM_DEMOS

SYSTEM_VLA0 = (f"Analyze the input images and predict robot actions for the next {K} timesteps. Each action has "
               f"{ACT_DIM} dimensions. Output a single sequence of {K * ACT_DIM} integers (0-{NUM_BINS} each), "
               f"representing the {K} timesteps sequentially. Provide only space separated numbers. Nothing else.")
SYSTEM_ICL = SYSTEM_VLA0 + (f" Before the current observation you are given {NUM_DEMOS} demonstrations retrieved "
                            f"from a library; each shows a task, a subtask, an observation, the robot state and the "
                            f"next {K} actions that were executed from there.")


def block(header: str, task: str, t_sub: str | None, state_text: str, action_text: str | None,
          top, wrist) -> list[dict]:
    head = f"{header}.\nTask: {task}\n"
    if t_sub is not None:
        head += f"Subtask: {t_sub}\n"
    head += "Observation (top camera, wrist camera):"
    tail = f"\nState: {state_text}\nActions:"
    if action_text is not None:
        tail += f" {action_text}\n\n"
    return [{"type": "text", "text": head}, {"type": "image", "image": top}, {"type": "image", "image": wrist},
            {"type": "text", "text": tail}]


def messages(kind: str, query: dict, demos: list[dict] | None = None, target_text: str | None = None) -> list[dict]:
    """kind: 'r1' (no demos, no subtask) or 'icl' (R2 / R3). query / demos: dicts with task, t_sub, state_text,
    action_text (demos), top, wrist (uint8 HxWx3 arrays or PIL images)."""
    content: list[dict] = []
    if kind == "icl":
        assert demos is not None and len(demos) == NUM_DEMOS, len(demos or [])
        for i, d in enumerate(demos):
            content += block(f"Demonstration {i + 1}", d["task"], d["t_sub"], d["state_text"], d["action_text"],
                             d["top"], d["wrist"])
        content += block("Current observation", query["task"], query["t_sub"], query["state_text"], None,
                         query["top"], query["wrist"])
        system = SYSTEM_ICL
    elif kind == "r1":
        assert not demos
        content += block("Current observation", query["task"], None, query["state_text"], None, query["top"],
                         query["wrist"])
        system = SYSTEM_VLA0
    else:
        raise ValueError(kind)
    msgs = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
    if target_text is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target_text}]})
    return msgs


def images_of(msgs: list[dict]) -> list:
    return [c["image"] for m in msgs for c in m["content"] if c["type"] == "image"]


def strip_images(msgs: list[dict]) -> list[dict]:
    """The chat with image placeholders only (for apply_chat_template)."""
    return [{"role": m["role"], "content": [{"type": "image"} if c["type"] == "image" else c for c in m["content"]]}
            for m in msgs]
