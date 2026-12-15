"""The models of necessity/GOAL.md section 1: config, code tag, checkpoints, demo kind and closed-loop result files.

A run is one trained model (config + seed). Its key is "<config>_<seed>" (the CF models and B0 were trained with
TrainConfig's default seed 42 under exp_name "run"; the video models under exp_name s42 / s43). Loss files are
outputs/loss/<config>_<seed>_<step>.npz.

demo kinds:
  robot        CF: 8 frames x 2 cameras + 128 states + 128 actions of a robot episode (contextflow.data.demo_arrays)
  human        LIBERO-Ego video, 16 pre-extracted frames (contextflow.data.human_demo_arrays)
  robot_video  top camera of a robot episode, 16 frames (contextflow.data.robot_video_demo_arrays)
  None         B0, no demo input
"""

from __future__ import annotations

import dataclasses
import os

ZW = "/high_perf_store3/users/fuhu/zero-wam"
NE = f"{ZW}/necessity"
CF_ROOT = f"{ZW}/contextflow_pi05"
VID_ROOT = f"{ZW}/video_icl"
DS_ROOT = f"{ZW}/demo_swap"
CF_CKPT = f"{CF_ROOT}/outputs/checkpoints"
VID_CKPT = f"{VID_ROOT}/outputs/checkpoints"

# held-out task -> (suite, suite_task_id); the closed-loop result files are <dir>/<suite>/task_<NN>.json
HELD = {"S1": ("libero_spatial", 3), "S2": ("libero_spatial", 8), "O1": ("libero_object", 7), "O2": ("libero_object", 5)}


@dataclasses.dataclass(frozen=True)
class Run:
    key: str  # <config>_<seed>
    paper: str  # name in the paper (GOAL.md section 1)
    config: str
    seed: str
    tag: str  # contextflow_pi05/code tag the model was trained with
    ckpt_dir: str  # contains <step>/params
    steps: tuple[int, ...]
    kind: str | None  # demo kind (module docstring)
    family: str  # "CF", "V" or "B0"
    c1: tuple[str, ...] = ()  # closed-loop result directories (held-out tasks), correct demo
    c3: tuple[str, ...] = ()  # mismatched demo (paired held-out task); empty: not measured
    c_note: str = ""
    train_log: str = ""  # training log with the "Step N: ... loss=..." lines


    @property
    def env(self) -> str:
        return f"{NE}/env_{self.tag}.sh"

    @property
    def code(self) -> str:
        return f"{NE}/code_{self.tag}"

    def loss_file(self, step: int) -> str:
        return f"{os.environ.get('NEC_LOSS_DIR', NE + '/outputs/loss')}/{self.key}_{step}.npz"


def _cf(config, paper, c1, c3, note=""):
    return Run(f"{config}_s42", paper, config, "s42", "demo_swap_m1", f"{CF_CKPT}/{config}/run", (10000, 19999),
               "robot", "CF", c1, c3, note, f"{CF_ROOT}/logs/train_{config}.log")


def _vid(config, seed, paper, tag, kind):
    held = f"{VID_ROOT}/outputs/eval/{config}/{seed}/held"
    c1, c3 = ("h4", "h5") if kind == "human" else ("r4", "r5")
    logs = {"vid_b": f"{VID_ROOT}/logs/vid_b/train_{seed}.log", "vid_a_ds": f"{VID_ROOT}/logs/D/train_vid_a_ds_{seed}.log",
            "vid_b_ds": f"{VID_ROOT}/logs/D/train_vid_b_ds_{seed}.log"}
    return Run(f"{config}_{seed}", paper, config, seed, tag, f"{VID_CKPT}/{config}/{seed}", (10000, 19999), kind, "V",
               (f"{held}/{c1}",), (f"{held}/{c3}",),
               f"no instruction; {c1} = the task's video, {c3} = the paired held-out task's video",
               logs.get(config, f"{VID_ROOT}/logs/{config}/{seed}/train.log"))


_E = f"{CF_ROOT}/outputs/eval"
RUNS: dict[str, Run] = {r.key: r for r in [
    _cf("cf_a", "CF-R", (f"{_E}/cf_a/c1",), (f"{_E}/cf_a/c3",), "with instruction"),
    _cf("cf_b", "CF-P", (f"{_E}/cf_b/c1",), (f"{_E}/cf_b/c3",), "with instruction"),
    _cf("cf_a2", "CF*", (f"{DS_ROOT}/outputs/eval/cf_a2/all_task",), (f"{DS_ROOT}/outputs/eval/cf_a2/all_mm",),
        "with instruction; demo_swap run, S1 and S2 rendered without the colour-space fix (original rendering)"),
    _cf("cf_a2_demo_siglip", "CF*+DS", (f"{_E}/cf_a2_demo_siglip_19999/task",), (f"{_E}/cf_a2_demo_siglip_19999/mismatch",),
        "with instruction"),
    _cf("cf_a2_full", "CF* (full action expert)", (f"{_E}/cf_a2_full_19999/task",), (), "with instruction; c3 not measured"),
    _vid("vid_a", "s42", "V-R, human video", "video_icl_m2", "human"),
    _vid("vid_a", "s43", "V-R, human video", "video_icl_m2", "human"),
    _vid("vid_a_ds", "s42", "V-R+DS", "video_icl_D_m2", "human"),
    _vid("vid_a_robot", "s42", "V-R, robot video", "video_icl_m2", "robot_video"),
    _vid("vid_b", "s42", "V-P, human video", "video_icl_m2", "human"),
    _vid("vid_b", "s43", "V-P, human video", "video_icl_m2", "human"),
    _vid("vid_b_ds", "s42", "V-P+DS", "video_icl_D_m2", "human"),
    _vid("vid_b_robot", "s42", "V-P, robot video", "video_icl_m2", "robot_video"),
    Run("b0_s42", "B0 (no demo)", "b0", "s42", "demo_swap_m1", f"{CF_CKPT}/b0/run", (10000, 20000, 29999), None, "B0",
        train_log=f"{CF_ROOT}/logs/train_b0.log"),
]}

DEMO_RUNS = [k for k, r in RUNS.items() if r.kind is not None]
