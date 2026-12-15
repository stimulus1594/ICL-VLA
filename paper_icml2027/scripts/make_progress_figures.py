"""Build the evidence-grounded method atlas added on 2026-12-14.

Run with the experiment environment; raw data and experiment directories are read only.
The SVG and PDF exports preserve vector text, diagrams, and embedded real camera frames.
Figure specifications are validated before export when --validator is supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image, ImageDraw, ImageOps

from make_method_figures import Lerobot, vc_example, vc_frame


ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
FIGURES = ROOT / "figures"
AUDIT = ROOT / "figure_audit"
INK = "#1C2D41"
MUTED = "#56697D"
COLORS = {
    "blue": ("#EAF3FC", "#2475B5"),
    "teal": ("#E7F5F0", "#16836A"),
    "orange": ("#FFF3E3", "#C68126"),
    "purple": ("#F0ECFA", "#8161B5"),
    "red": ("#FCEDEA", "#B85A49"),
    "grey": ("#F3F5F8", "#75869A"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": False,
})


@dataclass
class Diagram:
    name: str
    height: float
    goal: str
    status: str
    evidence: list[tuple[str, str]]
    primitives: list[dict] = field(default_factory=list)
    components: list[dict] = field(default_factory=list)
    connections: list[dict] = field(default_factory=list)
    visible_text: list[str] = field(default_factory=list)
    bounds: dict[str, tuple] = field(default_factory=dict)
    forbidden: list[str] = field(default_factory=list)
    boundaries: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def text(self, horizontal, vertical, value, size=7.0, color=INK, weight="normal", align="left", valign="center"):
        self.primitives.append({"type": "text", "horizontal": horizontal, "vertical": vertical,
                                "value": value, "size": size, "color": color, "weight": weight,
                                "align": align, "valign": valign})
        if value not in self.visible_text:
            self.visible_text.append(value)

    def panel(self, horizontal, vertical, width, height, title, color="grey"):
        self.primitives.append({"type": "panel", "bounds": (horizontal, vertical, width, height), "color": color})
        self.text(horizontal + 1.6, vertical + 2.5, title, size=8.0, weight="bold")

    def node(self, identifier, horizontal, vertical, width, height, title, detail="", color="blue", dashed=False):
        self.bounds[identifier] = (horizontal, vertical, width, height)
        self.components.append({"id": identifier, "label": title, "role": "model", "importance": "primary",
                                "evidence": [item[0] for item in self.evidence],
                                "visible_text": [value for value in (title, detail) if value]})
        self.primitives.append({"type": "node", "bounds": self.bounds[identifier], "color": color,
                                "dashed": dashed})
        if detail:
            self.text(horizontal + width / 2, vertical + 2.7, title, size=7.4, weight="bold", align="center")
            self.text(horizontal + width / 2, vertical + height / 2 + 1.5, detail, size=6.7,
                      color=MUTED, align="center")
        else:
            self.text(horizontal + width / 2, vertical + height / 2, title, size=7.2, weight="bold", align="center")

    def region(self, identifier, horizontal, vertical, width, height, label):
        self.bounds[identifier] = (horizontal, vertical, width, height)
        self.components.append({"id": identifier, "label": label, "role": "input_data", "importance": "primary",
                                "evidence": [item[0] for item in self.evidence]})

    def point(self, identifier, side):
        horizontal, vertical, width, height = self.bounds[identifier]
        return {
            "left": (horizontal, vertical + height / 2),
            "right": (horizontal + width, vertical + height / 2),
            "top": (horizontal + width / 2, vertical),
            "bottom": (horizontal + width / 2, vertical + height),
        }[side]

    def connect(self, source, target, source_side="right", target_side="left", color="grey", kind="executed",
                label="", via=None, dashed=False, label_position=None):
        route = [self.point(source, source_side), *(via or []), self.point(target, target_side)]
        self.primitives.append({"type": "arrow", "points": route, "color": color, "dashed": dashed})
        self.connections.append({"id": f"{source}_to_{target}", "from": source, "to": target,
                                 "kind": kind, "direction": "forward", "line": "dashed" if dashed else "solid",
                                 "label": label, "evidence": [item[0] for item in self.evidence]})
        if label:
            position = label_position or ((route[0][0] + route[-1][0]) / 2,
                                          (route[0][1] + route[-1][1]) / 2 - 1.5)
            self.text(*position, label, size=6.5, color=COLORS[color][1], align="center")

    def line(self, points, color="grey", dashed=False, width=0.8):
        self.primitives.append({"type": "line", "points": points, "color": color,
                                "dashed": dashed, "width": width})

    def shape(self, horizontal, vertical, width, height, color="blue", kind="rect"):
        self.primitives.append({"type": kind, "bounds": (horizontal, vertical, width, height), "color": color})

    def picture(self, pixels, horizontal, vertical, width, color="grey"):
        self.primitives.append({"type": "image", "pixels": pixels,
                                "bounds": (horizontal, vertical, width, width), "color": color})

    def footer(self, value, color="grey"):
        self.shape(1.2, self.height - 5.0, 97.6, 4.0, color)
        self.text(2.4, self.height - 3.0, value, size=6.5, color=COLORS[color][1])

    def specification(self):
        return {
            "schema": "academic-figure/FigureSpec@1",
            "figure_id": self.name,
            "plan_revision": "2026-12-14-r0",
            "sources": [{"kind": "local_source", "uri_or_path": str(WORKSPACE / path), "evidence": evidence}
                        for path, evidence in self.evidence],
            "prompt": (f"Render a precise technical vector diagram communicating: {self.goal}. "
                       "Use a pure white canvas, aligned semantic regions, restrained colored borders, real source "
                       "camera thumbnails, upright sans-serif labels, and directed routes as defined in topology. "
                       "Use exactly the declared visible text. " + self.status),
            "aspect_ratio": "custom",
            "final_width_mm": 175.26,
            "render_config": {"model": "matplotlib-vector", "image_size": f"2070x{round(self.height * 20.7)}",
                              "background": "opaque", "named_font": "DejaVu Sans"},
            "visible_text": self.visible_text,
            "layout": {"composition": "custom", "hero": self.components[0]["id"],
                       "reading_order": [component["id"] for component in self.components],
                       "whitespace": "balanced", "nesting_depth": 1},
            "topology": {"components": self.components, "connections": self.connections,
                         "authority_boundaries": self.boundaries},
            "style_profile": "classic-technical",
            "style_preset": "现代前沿技术框线风",
            "style_source": "user",
            "style_selection": "confirmed",
            "style_grammar": {"canvas": "pure white", "fills": "light semantic tints",
                              "strokes": "thin orthogonal directed routes", "typography": "upright sans-serif",
                              "shadow": "none", "density": "balanced"},
            "semantic_color_roles": {name: {"fill": values[0], "outline": values[1]}
                                     for name, values in COLORS.items()},
            "reference_images": [],
            "must_not_claim": [self.status],
            "forbidden_connections": self.forbidden,
            "negative_constraints": ["no invented numerical results", "no unlabeled oracle input", "no extra edges"],
            "caption_notes": self.notes,
            "prompt_review": "waived",
            "workspace_root": str(WORKSPACE),
            "output_path": str(FIGURES / f"{self.name}.png"),
        }


def overview():
    diagram = Diagram("method_overview", 31, "One demonstration and past attempts condition a cached VLA policy.",
                      "The joint watch-once try-again integration is proposed; its modules are evaluated separately.",
                      [("paper_icml2027/sections/method.tex", "Proposed integration and block-causal policy"),
                       ("paper_icml2027/sections/experiments.tex", "Actual E0, E1, E5.1, and E7.1 coverage")])
    diagram.panel(1, 1, 30, 24, "(a) Watch once", "teal")
    diagram.panel(34, 1, 34, 24, "(b) Condition the policy", "blue")
    diagram.panel(71, 1, 28, 24, "(c) Try again", "orange")
    diagram.node("demonstration", 3, 7, 26, 6, "One demonstration", "robot or human video + trajectory", "teal")
    diagram.node("subgoals", 3, 17, 26, 6, "Subgoal representation", "keyframes, progress targets", "teal")
    diagram.node("cache", 36, 7, 30, 6, "Context blocks + KV cache", "demonstration + past failures", "purple")
    diagram.node("policy", 36, 17, 30, 6, "π₀.₅ action policy", "current images, instruction, state", "blue")
    diagram.node("attempt", 73, 7, 24, 6, "Execute an attempt", "action chunks in the same scene", "orange")
    diagram.node("summary", 73, 17, 24, 6, "Failure summary", "reset to the same initial state", "orange")
    diagram.connect("demonstration", "subgoals", "bottom", "top", color="teal")
    diagram.connect("subgoals", "cache", via=[(32.5, 20), (32.5, 10)])
    diagram.connect("cache", "policy", "bottom", "top", color="purple")
    diagram.connect("policy", "attempt", via=[(69.5, 20), (69.5, 10)], color="blue")
    diagram.connect("attempt", "summary", "bottom", "top", color="orange", kind="feedback")
    diagram.connect("summary", "cache", "bottom", "left", color="orange", kind="persistence", dashed=True,
                    via=[(85, 24.6), (32.0, 24.6), (32.0, 10)])
    diagram.forbidden = ["simulator goal labels -> deployed policy", "future test frames -> context cache"]
    diagram.boundaries = ["End-to-end human-video adaptation and critic-controlled stopping are not yet validated."]
    diagram.footer("Proposed integration  ·  critic, indexing, and history experiments are evaluated separately", "grey")
    return diagram


def contrastive():
    diagram = Diagram("contrastive_critic_method", 39, "A goal-conditioned contrastive score is trained on robot data.",
                      "Robot-only evaluation; human alignment and online improvement remain untested.",
                      [("critic/outputs/report/REPORT.md", "Robot implementation, inputs, losses, and handover readout"),
                       ("paper_icml2027/sections/method.tex", "Contrastive objective and proposed human alignment"),
                       ("critic/outputs/eval/metrics.json", "Measured robot critic and baselines")])
    diagram.panel(1, 1, 27, 31, "(a) Goal and current chunk", "teal")
    diagram.panel(31, 1, 31, 31, "(b) Goal-conditioned score", "blue")
    diagram.panel(65, 1, 34, 31, "(c) Robot-data supervision", "orange")
    diagram.node("current", 3, 7, 23, 8, "Current images + actions", "frozen SigLIP features\n16-step action chunk", "blue")
    diagram.node("goal", 3, 22, 23, 8, "Goal image", "next subgoal frame\ntwo camera features", "teal")
    diagram.node("state_encoder", 33, 8, 11.5, 6, "φ(o, a)", color="blue")
    diagram.node("goal_encoder", 33, 23, 11.5, 6, "ψ(g)", color="teal")
    diagram.node("score", 49, 14, 11, 10, "Scaled score", "f = s φᵀψ\ngoal score", "purple")
    diagram.node("future", 67, 7, 30, 6, "Temporal InfoNCE", "future frames + subgoal positives", "teal")
    diagram.node("branches", 67, 16, 30, 6, "Action contrast", "same-state branched continuations", "orange")
    diagram.node("success", 67, 25, 30, 6, "Success head", "successful and failed trajectories", "purple")
    diagram.connect("current", "state_encoder", color="blue")
    diagram.connect("goal", "goal_encoder", color="teal")
    diagram.connect("state_encoder", "score", "right", "top", via=[(54.5, 11)], color="blue")
    diagram.connect("goal_encoder", "score", "right", "bottom", via=[(54.5, 26)], color="teal")
    diagram.connect("score", "future", "right", "left", color="teal", kind="advisory", dashed=True,
                    via=[(63.5, 19), (63.5, 10)])
    diagram.connect("score", "branches", color="orange", kind="advisory", dashed=True)
    diagram.connect("state_encoder", "success", "top", "bottom", color="purple", kind="advisory", dashed=True,
                    via=[(38.75, 5.5), (64.2, 5.5), (64.2, 33), (82, 33)])
    diagram.connect("goal_encoder", "success", "bottom", "left", color="purple", kind="advisory", dashed=True,
                    via=[(38.75, 31), (63.5, 31), (63.5, 28)])
    diagram.forbidden = ["human alignment -> robot-only measured result", "goal labels -> test-time score"]
    diagram.footer("Robot critic: action-free handover readout  ·  human alignment and online action selection remain open")
    return diagram


def vlm():
    episodes, done_query, subgoal_query = vc_example()
    metrics = json.loads((ROOT / "generated/results_e1_index.json").read_text())
    auc = lambda key: f"AUC {metrics[key]['value']:.3f}"
    diagram = Diagram("vlm_critic_method", 52, "VLMs answer task and subgoal completion queries with real episode frames.",
                      "Offline completion evaluation does not establish a reliable online stopping rule.",
                      [("vlm_critic/A/code/vc/prompts.py", "Task and subgoal query formats"),
                       ("vlm_critic/B/code/vcb/trainq.py", "Three distinct training-data mixtures"),
                       ("reports/vlm_critic_20261209/numbers.json", "Held-out same-source rollout AUCs"),
                       ("paper_icml2027/generated/results_e1_index.json", "Provenance-tracked paper values")])
    diagram.panel(1, 1, 60, 29, "(a) Two visual completion queries", "teal")
    diagram.panel(64, 1, 35, 29, "(b) Read out completion", "blue")
    diagram.region("done_query", 3, 7, 56, 8, "Task-completion query")
    thumb = 5.0
    for index, frame in enumerate(done_query["top"]):
        diagram.picture(vc_frame(done_query["episode"], "top", frame, episodes), 3 + 5.7 * index, 7, thumb)
    diagram.picture(vc_frame(done_query["episode"], "wrist", done_query["wrist"][0], episodes), 51, 7, thumb, "blue")
    diagram.text(3, 14.1, "8 top-camera frames up to t + current wrist frame", size=6.7)
    diagram.text(3, 16.6, "Task instruction: completed now?", size=6.7, color=COLORS["blue"][1])
    diagram.region("subgoal_query", 3, 20, 56, 7, "Subgoal-completion query")
    for index, camera in enumerate(("top", "wrist")):
        diagram.picture(vc_frame(subgoal_query["ref_episode"], camera, subgoal_query["ref_" + camera][0], episodes),
                        3 + 5.7 * index, 20, thumb, "teal")
    for index, frame in enumerate(subgoal_query["top"]):
        diagram.picture(vc_frame(subgoal_query["episode"], "top", frame, episodes), 23 + 5.7 * index, 20, thumb)
    diagram.picture(vc_frame(subgoal_query["episode"], "wrist", subgoal_query["wrist"][0], episodes), 42, 20, thumb, "blue")
    diagram.text(3, 27.5, "reference: subgoal end", size=6.5, color=COLORS["teal"][1])
    diagram.text(23, 27.5, "current: t−10, t−5, t + wrist", size=6.5)
    diagram.node("vlm", 66, 8, 14, 15, "Qwen3-VL", "8B + LoRA\nSFT / GRPO", "blue")
    diagram.node("probability", 84, 8, 13, 15, "p(yes)", "task score\nsubgoal score", "purple")
    diagram.connect("done_query", "vlm", color="blue")
    diagram.connect("subgoal_query", "vlm", color="teal")
    diagram.connect("vlm", "probability", color="purple")
    diagram.text(66, 27, "Zero-shot models share the query inputs", size=6.4, color=MUTED)
    diagram.panel(1, 32, 98, 13.5, "(c) Data source changes transfer to held-out rollouts", "grey")
    diagram.node("demo_only", 3, 37.5, 22, 6, "Demo-only SFT", auc("vc.sft_demo.roll"), "grey")
    diagram.node("mixed_source", 28, 37.5, 22, 6, "+ external failures", auc("vc.sft_x.roll"), "red")
    diagram.node("same_source", 53, 37.5, 22, 6, "+ same-source SFT", auc("vc.sft_s.roll"), "teal")
    diagram.node("grpo", 80, 37.5, 17, 6, "then GRPO", auc("vc.rl_sft.roll"), "purple")
    diagram.connect("same_source", "grpo", color="purple")
    diagram.footer("Offline scores  ·  thresholds need validation for online stopping  ·  images: real successful O1 rollout", "orange")
    diagram.forbidden = ["high last-frame AUC -> calibrated online stopping", "held-out rollout labels -> fine-tuning"]
    diagram.boundaries = ["All adaptation uses training tasks only; threshold selection uses validation rollouts."]
    diagram.notes = ["AUC labels are loaded from provenance-tracked values before rendering.",
                     "Same-source training also contains demonstrations and branched continuations."]
    return diagram


def indexing():
    data = json.loads((WORKSPACE / "ctx_index/outputs/report/numbers.json").read_text())["index_figure"]
    rows = {row["index"] + ("" if row["t"] is None else f"@{row['t']}"): row for row in data["rows"]}
    diagram = Diagram("demo_index_method", 38, "U, K, L, and GL select different frames and action steps from one demonstration.",
                      "These are measured input-index variants; the local phase is gripper-aligned, not predicted by a VLM.",
                      [("ctx_index/outputs/report/numbers.json", "Exact O1 example frame/step indices and gripper bounds"),
                       ("paper_icml2027/sections/appendix.tex", "Index definitions and fixed context budget")])
    diagram.panel(1, 1, 70, 30, "(a) Four views of the same support demonstration", "blue")
    diagram.panel(74, 1, 25, 30, "(b) Fixed budget", "purple")
    left, span = 23, 45
    length = data["length"]
    for index, (key, title, description, color) in enumerate([
            ("U", "U  Uniform", "global coverage", "blue"),
            ("K", "K  Gripper events", "event keyframes", "teal"),
            ("L@80", "L  Local phase", "aligned local window", "orange"),
            ("GL@80", "GL  Global + local", "mixed coverage", "purple")]):
        vertical = 8 + 6 * index
        diagram.region(key.replace("@", "_"), 3, vertical - 1.5, 65, 4.6, title)
        diagram.text(3, vertical, title, size=7, weight="bold", color=COLORS[color][1])
        diagram.text(3, vertical + 2.2, description, size=6.2, color=MUTED)
        diagram.line([(left, vertical), (left + span, vertical)], width=0.6)
        for step in rows[key]["steps"]:
            if 0 <= step < length:
                position = left + span * step / max(length - 1, 1)
                diagram.line([(position, vertical + 0.7), (position, vertical + 1.7)], width=0.4)
        for frame in rows[key]["frames"]:
            if 0 <= frame < length:
                position = left + span * frame / max(length - 1, 1)
                diagram.shape(position - 0.32, vertical - 0.65, 0.64, 1.3, color)
        if rows[key]["t"] is not None:
            position = left + span * rows[key]["t"] / max(length - 1, 1)
            diagram.shape(position - 0.7, vertical - 2.6, 1.4, 1.0, "red", "triangle")
    for bound in data["bounds"][1:-1]:
        position = left + span * bound / max(length - 1, 1)
        diagram.line([(position, 5), (position, 29)], "grey", True, 0.6)
    diagram.node("visual_tokens", 76, 7, 21, 7, "Top + wrist frames", "32 tokens per camera", "blue")
    diagram.node("motion_tokens", 76, 18, 21, 8, "States + actions", "32 + 32 tokens\n128 tokens total", "purple")
    diagram.text(23, 30.2, f"O1 demonstration: {length} steps", size=6.4, color=MUTED)
    diagram.forbidden = ["VLM critic -> measured local phase alignment"]
    diagram.footer("Squares: selected images  ·  ticks: selected state/action steps  ·  triangle: current aligned phase")
    return diagram


def stage_retrieval(store):
    data = json.loads((WORKSPACE / "pi05_stage_retrieval/outputs/report/figs_method.json").read_text())
    example = data["query_example"]
    episode = data["split_example_episode"]
    diagram = Diagram("stage_method", 50, "Retrieve three same-stage micro-demonstrations at each replanning step.",
                      "Stage is simulator-assisted; this does not measure autonomous stage recognition.",
                      [("pi05_stage_retrieval/outputs/report/figs_method.json", "Real library, query, and top-three entries"),
                       ("pi05_stage_retrieval/GOAL.md", "Fixed stage filter, 25 actions, and replanning protocol"),
                       ("paper_icml2027/sections/appendix.tex", "Matched B/G/R/K training and input conditions")])
    diagram.panel(1, 1, 29, 41, "(a) Build the segment index", "teal")
    diagram.panel(33, 1, 29, 41, "(b) Query the same stage", "purple")
    diagram.panel(65, 1, 34, 41, "(c) Condition the policy", "blue")
    diagram.region("library", 3, 7, 25, 17, "Subtask segment library")
    for start, end, stage_type in data["split_example_intervals"]:
        position = 3 + 25 * start / store.eps[episode]["length"]
        width = 25 * (end - start) / store.eps[episode]["length"]
        color = "teal" if stage_type == "GRASP" else "orange" if stage_type == "PLACE" else "grey"
        diagram.shape(position, 8, width, 2.8, color)
        if width > 4:
            diagram.text(position + width / 2, 9.4, stage_type.lower(), size=6.1, align="center")
    diagram.text(3, 13.5, "one entry every 5 steps", size=6.8)
    diagram.picture(store.frame(episode, 25), 3, 17, 8, "teal")
    diagram.picture(store.frame(episode, 25, "wrist"), 12, 17, 8, "teal")
    diagram.text(3, 27.4, "entry: first top + wrist frames", size=6.5)
    diagram.text(3, 30.0, "first state + next 25 actions", size=6.5)
    diagram.text(3, 35, "At test: training library +\none support demo of this task", size=6.6, color=MUTED)
    diagram.region("observation", 35, 7, 25, 12, "Current observation and simulator stage")
    diagram.picture(store.frame(example["episode"], example["frame"]), 35, 7, 8, "blue")
    diagram.picture(store.frame(example["episode"], example["frame"], "wrist"), 44, 7, 8, "blue")
    diagram.text(35, 17.5, "+ instruction + state", size=6.7)
    diagram.text(35, 20.1, "+ simulator-provided subtask", size=6.5, color=COLORS["orange"][1])
    diagram.node("retriever", 35, 24, 25, 7, "Frozen RD-Encoder", "cosine similarity", "purple")
    diagram.node("selection", 35, 35, 25, 6, "Same-stage candidates", "K: top 3   /   R: random 3", "purple")
    diagram.region("segments", 67, 7, 30, 15, "Three retrieved micro-demonstrations")
    for index, (_, source_episode, source_start) in enumerate(example["K_src"]):
        position = 67 + 10.3 * index
        diagram.picture(store.frame(source_episode, source_start), position, 7, 8.3, "purple")
        gripper = store.grip(source_episode, source_start)
        for action_index, grip in enumerate(gripper):
            diagram.shape(position + 8.3 * action_index / 25, 17, 8.3 / 25, 1.2,
                          "purple" if grip > 0 else "grey")
    diagram.text(67, 21, "3 starts + states + action segments", size=6.5)
    diagram.node("compression", 67, 25, 30, 6, "128 context tokens", "top 32 · wrist 32 · state 32 · action 32", "purple")
    diagram.node("action_policy", 67, 35, 30, 6, "π₀.₅ + context expert", "flow-matching action chunk", "blue")
    diagram.connect("observation", "retriever", "right", "right", color="purple",
                    via=[(61, 13), (61, 27.5)])
    diagram.connect("retriever", "selection", "bottom", "top", color="purple")
    diagram.connect("library", "selection", "right", "left", color="teal", via=[(31.5, 15.5), (31.5, 38)])
    diagram.connect("selection", "segments", "right", "left", color="purple", via=[(63.5, 38), (63.5, 14.5)])
    diagram.connect("segments", "compression", "bottom", "top", color="purple")
    diagram.connect("compression", "action_policy", "bottom", "top", color="blue")
    diagram.connect("action_policy", "observation", "bottom", "top", color="blue", kind="feedback", dashed=True,
                    via=[(82, 44), (32, 44), (32, 6), (47.5, 6)],
                    label="execute 5 steps; observe again", label_position=(62, 43))
    diagram.footer("Execute 5 steps, then query again  ·  G: whole demonstration  ·  B: no demonstration  ·  all receive subtask")
    diagram.boundaries = ["The simulator supplies the current stage to B, G, R, and K alike.",
                          "The held-out library contains only the permitted support demonstration."]
    diagram.forbidden = ["future execution frames -> RD-Encoder", "unfiltered task ID -> main retrieval candidates"]
    return diagram


def policy():
    diagram = Diagram("policy_cache_method", 41, "Context tokens are cached and the current action expert attends to them.",
                      "History summary tokens and the joint deployment are proposed; demonstration caching is measured.",
                      [("paper_icml2027/sections/method.tex", "Proposed block-causal demonstration/history arrangement"),
                       ("paper_icml2027/sections/appendix.tex", "Implemented 128-token ContextFlow reproduction"),
                       ("contextflow_pi05/outputs/report/m3_latency_cf_a.json", "Measured caching latency")])
    diagram.panel(1, 1, 59, 33, "(a) Encode context at its own timescale", "purple")
    diagram.panel(63, 1, 36, 33, "(b) Predict actions repeatedly", "blue")
    diagram.node("demonstration", 3, 7, 24, 8, "Demonstration block", "frames + trajectory\nonce per task", "teal")
    diagram.node("history", 3, 23, 24, 8, "History summaries", "one block per attempt\nproposed representation", "orange", dashed=True)
    diagram.node("context_expert", 32, 7, 26, 8, "Context expert", "compress + block-causal encode", "purple")
    diagram.node("cache", 32, 23, 26, 8, "Keys / values", "reuse within the attempt", "purple")
    diagram.node("current", 65, 7, 32, 8, "Current input", "images + language + state", "blue")
    diagram.node("action_expert", 65, 23, 32, 8, "π₀.₅ action expert", "flow matching → action chunk", "blue")
    diagram.connect("demonstration", "context_expert", color="teal")
    diagram.connect("history", "context_expert", "right", "left", color="orange", dashed=True, kind="advisory",
                    via=[(29.5, 27), (29.5, 11)])
    diagram.connect("context_expert", "cache", "bottom", "top", color="purple")
    diagram.connect("cache", "action_expert", color="purple")
    diagram.connect("current", "action_expert", "bottom", "top", color="blue")
    diagram.forbidden = ["current observations -> cached context", "future attempt summary -> current attempt"]
    diagram.boundaries = ["The context blocks do not read the current block."]
    diagram.footer("Demonstration cache measured  ·  compact history blocks are a proposed extension  ·  no test-time parameter update")
    return diagram


def necessity():
    diagram = Diagram("necessity_data_method", 43, "Match observations while changing the context-dependent target.",
                      "Counterfactual human demonstration training and joint correction stages remain planned.",
                      [("paper_icml2027/sections/method.tex", "Counterfactual pairs and latent-variable training design"),
                       ("paper_icml2027/sections/experiments.tex", "Measured latent-task limitations")])
    diagram.panel(1, 1, 47, 35, "(a) Demonstrations specify the task", "teal")
    diagram.panel(51, 1, 48, 35, "(b) History reveals a hidden variable", "orange")
    diagram.node("matched_scene", 3, 7, 43, 6, "Nearly identical scene + neutral instruction", color="grey")
    diagram.node("demo_a", 3, 17, 18, 6, "Demonstration A", "pick object A", "teal")
    diagram.node("demo_b", 28, 17, 18, 6, "Demonstration B", "pick object B", "purple")
    diagram.node("action_a", 3, 28, 18, 5.5, "Target action A", color="teal")
    diagram.node("action_b", 28, 28, 18, 5.5, "Target action B", color="purple")
    diagram.connect("matched_scene", "demo_a", "bottom", "top", color="teal", via=[(24.5, 15), (12, 15)])
    diagram.connect("matched_scene", "demo_b", "bottom", "top", color="purple", via=[(24.5, 15), (37, 15)])
    diagram.connect("demo_a", "action_a", "bottom", "top", color="teal")
    diagram.connect("demo_b", "action_b", "bottom", "top", color="purple")
    diagram.node("latent_scene", 53, 7, 44, 6, "Same visible scene, hidden z", "expert knows z; learner does not", "grey")
    diagram.node("hidden_goal", 53, 17, 19, 7, "L1: hidden goal", "which destination?", "orange")
    diagram.node("rotation", 78, 17, 19, 7, "L2: action frame", "fixed unknown rotation", "purple")
    diagram.node("history_evidence", 53, 28, 44, 6, "Earlier attempts are evidence", "exclude tried goals / observe commanded vs. achieved motion", "orange")
    diagram.connect("latent_scene", "hidden_goal", "bottom", "top", color="orange", via=[(75, 15), (62.5, 15)])
    diagram.connect("latent_scene", "rotation", "bottom", "top", color="purple", via=[(75, 15), (87.5, 15)])
    diagram.connect("hidden_goal", "history_evidence", "bottom", "top", color="orange", via=[(62.5, 26), (75, 26)])
    diagram.connect("rotation", "history_evidence", "bottom", "top", color="purple", via=[(87.5, 26), (75, 26)])
    diagram.footer("A: planned counterfactual training  ·  L1/L2: evaluated prototypes  ·  hidden-goal validity checks remain essential")
    diagram.forbidden = ["hidden goal z -> learner input", "hidden rotation z -> learner input"]
    return diagram


def history_protocol():
    diagram = Diagram("history_protocol_method", 39, "Compare history and independent retries after the same first failure.",
                      "Measured E5.1/E7.1 histories use full most-recent failed trajectories, not compact summaries.",
                      [("paper_icml2027/sections/experiments.tex", "Shared-first-attempt and history controls"),
                       ("paper_icml2027/sections/appendix.tex", "Scene-paired cumulative success evaluation")])
    diagram.panel(1, 1, 28, 31, "(a) Shared first attempt", "grey")
    diagram.panel(32, 1, 39, 31, "(b) Reset, then branch", "orange")
    diagram.panel(74, 1, 25, 31, "(c) Paired evaluation", "blue")
    diagram.node("scene", 3, 8, 24, 7, "One initial state", "same policy checkpoint", "grey")
    diagram.node("first_failure", 3, 22, 24, 7, "First failure", "identical before branching", "red")
    diagram.node("history", 34, 7, 35, 6, "H: read the latest failure", "reset to the original initial state", "orange")
    diagram.node("independent", 34, 18, 35, 6, "R: empty history", "same trained model + independent retry", "blue")
    diagram.node("controls", 34, 28, 35, 3.2, "Controls: other scene / own success", color="grey")
    diagram.node("success", 76, 11, 21, 12, "Success within k", "same scenes\nk = 1, 2, 3, 4", "teal")
    diagram.connect("scene", "first_failure", "bottom", "top", color="grey")
    diagram.connect("first_failure", "history", "right", "left", color="orange", via=[(30.5, 25.5), (30.5, 10)])
    diagram.connect("first_failure", "independent", "right", "left", color="blue", via=[(30.5, 25.5), (30.5, 21)])
    diagram.connect("history", "success", "right", "left", color="orange", via=[(72.5, 10), (72.5, 17)])
    diagram.connect("independent", "success", "right", "left", color="blue", via=[(72.5, 21), (72.5, 17)])
    diagram.footer("Evaluated context: 8 frames per camera + 128 resampled state/action steps from the most recent failed attempt")
    diagram.boundaries = ["Only failures before the next attempt enter H; R uses the identical trained policy."]
    diagram.forbidden = ["successful future attempt -> H context", "different first attempts -> paired H/R comparison"]
    return diagram


def micro_video(store):
    diagram = Diagram("micro_video_method", 40, "Test whether support-segment temporal images add information beyond repeated starts.",
                      "F1/REP3/VID3/VID8 are planned conditions with no verified evaluation results.",
                      [("pi05_micro_video/GOAL.md", "Frozen four-condition temporal-image ablation"),
                       ("pi05_stage_retrieval/outputs/report/figs_method.json", "Real support-segment example")])
    diagram.panel(1, 1, 70, 33, "(a) Change only support-image time coverage", "blue")
    diagram.panel(74, 1, 25, 33, "(b) Hold fixed", "grey")
    example = json.loads((WORKSPACE / "pi05_stage_retrieval/outputs/report/figs_method.json").read_text())["query_example"]
    _, episode, start = example["K_src"][0]
    settings = [("f1", "F1", [0], [0]), ("rep3", "REP3", [0, 0, 0], [0, 12, 24]),
                ("vid3", "VID3", [0, 12, 24], [0, 12, 24]),
                ("vid8", "VID8", [0, 3, 7, 10, 14, 17, 21, 24], [0, 3, 7, 10, 14, 17, 21, 24])]
    for row_index, (identifier, label, source_offsets, time_offsets) in enumerate(settings):
        vertical = 7 + 6.4 * row_index
        diagram.region(identifier, 3, vertical, 65, 5.6, label)
        diagram.text(3, vertical + 2.1, label, weight="bold", color=COLORS["teal" if label == "VID3" else "blue"][1])
        for image_index, offset in enumerate(source_offsets):
            position = 17 + image_index * 6.2
            diagram.picture(store.frame(episode, start + offset), position, vertical, 4.6,
                            "teal" if label == "VID3" else "blue")
            diagram.text(position + 2.3, vertical + 5.4, str(time_offsets[image_index]), size=6.0, align="center")
    diagram.text(76, 9, "3 retrieved segments\n2 cameras\n25 actions / segment\nfirst state only\n128 context tokens",
                 size=7.0, color=MUTED, valign="top")
    diagram.text(76, 27, "Same retriever\nand stage source", size=7.0, color=MUTED)
    diagram.footer("Planned ablation  ·  REP3 and VID3 share nominal time slots  ·  VID8 is exploratory  ·  no new success rates", "orange")
    diagram.notes = ["The last support image is at offset 24; it is not necessarily the post-action image after step 25.",
                     "Extra images come only from the support demonstration, never the current rollout's future."]
    diagram.forbidden = ["future execution observations -> support images", "historical K score -> new F1 result"]
    return diagram


def normalize_svg(output):
    output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")


def render(diagram, revision_directory):
    figure = plt.figure(figsize=(6.9, 6.9 * diagram.height / 100), facecolor="white")
    axes = figure.add_axes([0, 0, 1, 1])
    axes.set_xlim(0, 100)
    axes.set_ylim(diagram.height, 0)
    axes.set_aspect("equal")
    axes.axis("off")
    for primitive in diagram.primitives:
        category = primitive["type"]
        if category == "text":
            axes.text(primitive["horizontal"], primitive["vertical"], primitive["value"],
                      fontsize=primitive["size"], color=primitive["color"], weight=primitive["weight"],
                      ha=primitive["align"], va=primitive["valign"], linespacing=1.25, zorder=6)
        elif category in {"panel", "node", "rect", "triangle", "image"}:
            horizontal, vertical, width, height = primitive["bounds"]
            fill, edge = COLORS[primitive["color"]]
            if category == "image":
                axes.imshow(primitive["pixels"], extent=(horizontal, horizontal + width, vertical + height, vertical),
                            zorder=3, interpolation="lanczos")
                axes.add_patch(Rectangle((horizontal, vertical), width, height, fill=False, ec=edge, lw=0.7, zorder=4))
            elif category == "triangle":
                axes.add_patch(Polygon([(horizontal, vertical), (horizontal + width, vertical),
                                        (horizontal + width / 2, vertical + height)], fc=edge, ec=edge, lw=0.5, zorder=3))
            elif category == "rect":
                axes.add_patch(Rectangle((horizontal, vertical), width, height, fc=fill, ec=edge, lw=0.5, zorder=2))
            else:
                axes.add_patch(FancyBboxPatch((horizontal, vertical), width, height,
                                             boxstyle="round,pad=0,rounding_size=0.8",
                                             fc=fill if category == "node" else "white", ec=edge,
                                             lw=0.85 if category == "node" else 0.6,
                                             ls="--" if primitive.get("dashed") else "-", zorder=1))
        elif category in {"arrow", "line"}:
            points = primitive["points"]
            color = COLORS[primitive["color"]][1]
            linestyle = "--" if primitive["dashed"] else "-"
            if category == "line":
                axes.plot(*zip(*points), color=color, lw=primitive["width"], ls=linestyle, zorder=2)
            else:
                if len(points) > 2:
                    axes.plot(*zip(*points[:-1]), color=color, lw=0.85, ls=linestyle, zorder=4)
                axes.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=8,
                                               lw=0.85, color=color, ls=linestyle, shrinkA=0, shrinkB=0, zorder=4))
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas_bounds = figure.bbox
    clipped = []
    for text_artist in axes.texts:
        bounds = text_artist.get_window_extent(renderer)
        if (bounds.x0 < canvas_bounds.x0 - 1 or bounds.x1 > canvas_bounds.x1 + 1
                or bounds.y0 < canvas_bounds.y0 - 1 or bounds.y1 > canvas_bounds.y1 + 1):
            clipped.append(text_artist.get_text())
    if clipped:
        raise ValueError(f"Text outside {diagram.name} canvas: {clipped}")
    for extension in ("pdf", "svg", "png"):
        output = FIGURES / f"{diagram.name}.{extension}"
        figure.savefig(output, dpi=300, facecolor="white")
        if extension == "svg":
            normalize_svg(output)
        (revision_directory / output.name).write_bytes(output.read_bytes())
    plt.close(figure)
    return {"figure": diagram.name, "text_count": len(diagram.visible_text), "clipped_text": clipped,
            "node_count": len(diagram.components), "edge_count": len(diagram.connections)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--validator", type=pathlib.Path)
    parser.add_argument("--revision", default="r0")
    parser.add_argument("--only", nargs="+")
    arguments = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    AUDIT.mkdir(exist_ok=True)
    revision_directory = AUDIT / arguments.revision
    revision_directory.mkdir(exist_ok=True)
    store = Lerobot()
    diagrams = [overview(), contrastive(), vlm(), indexing(), stage_retrieval(store), policy(), necessity(),
                history_protocol(), micro_video(store)]
    all_diagrams = diagrams
    if arguments.only:
        diagrams = [diagram for diagram in diagrams if diagram.name in arguments.only]
    source_paths = sorted({path for diagram in diagrams for path, _ in diagram.evidence})
    provenance = {path: hashlib.sha256((WORKSPACE / path).read_bytes()).hexdigest() for path in source_paths}
    plan = {"schema": "academic-figure/FigurePlan@1", "source_revision": "e1c08a3 + 2026-12-14 update",
            "venue": "ICML 2027 draft", "sources": source_paths, "figures": []}
    checks = []
    for diagram in diagrams:
        specification_path = revision_directory / f"{diagram.name}.spec.json"
        specification_path.write_text(json.dumps(diagram.specification(), indent=2, ensure_ascii=False) + "\n")
        plan["figures"].append({"figure_id": diagram.name, "figure_type": "Module Detail", "priority": "must",
                                "communication_goal": diagram.goal, "claim_scope": [diagram.status],
                                "hero_element": "evidence-grounded mechanism",
                                "required_nodes": [component["id"] for component in diagram.components],
                                "required_connections": [f"{edge['from']} -> {edge['to']}: {edge['kind']}"
                                                         for edge in diagram.connections],
                                "authority_boundaries": diagram.boundaries, "secondary_context": [],
                                "forbidden_claims": [diagram.status], "forbidden_connections": diagram.forbidden,
                                "aspect_ratio": "custom", "final_width_mm": 175.26,
                                "style_profile_hint": "classic-technical", "reference_assets": [],
                                "open_questions": [], "confidence": "high", "review_status": "confirmed"})
        if arguments.validator:
            subprocess.run(["python3", str(arguments.validator), "--render-ready", "--workspace-root",
                            str(WORKSPACE), str(specification_path)], check=True)
        if not arguments.prepare_only:
            checks.append(render(diagram, revision_directory))
    if not arguments.only:
        (AUDIT / "figure_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
        (AUDIT / "source_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    (revision_directory / "export_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    if checks:
        cells = []
        for diagram in all_diagrams:
            picture = Image.open(FIGURES / f"{diagram.name}.png").convert("RGB")
            thumb = ImageOps.contain(picture, (1000, 530))
            cell = Image.new("RGB", (1040, 580), "white")
            cell.paste(thumb, ((1040 - thumb.width) // 2, 35 + (530 - thumb.height) // 2))
            ImageDraw.Draw(cell).text((15, 10), diagram.name, fill=INK)
            cells.append(cell)
        contact = Image.new("RGB", (2080, 580 * ((len(cells) + 1) // 2)), "#E8EDF2")
        for index, cell in enumerate(cells):
            contact.paste(cell, ((index % 2) * 1040, (index // 2) * 580))
        contact.save(FIGURES / "method_atlas.png")
    print(f"Prepared {len(diagrams)} figure specifications; exported {len(checks)} figures.")


if __name__ == "__main__":
    main()
