"""Server for the VLA-0 official LIBERO checkpoint ankgoyal/vla0-libero (GOAL.md 4.4: checks our evaluation pipeline).
Runs in $IV/envs/vla0 with cwd $IV/third_party/vla0 (NVlabs/vla0 b78db19) and PYTHONPATH =
third_party/vla0 : third_party/vla0/libs/RoboVerse : $IV.

  python -m iv.vla0_server --model_dir $IV/models/vla0-libero --port 8200

VLA-0's own inference code, imported from the clone, unchanged:
  - the model: rv_train.train.get_cfg(<model_dir>/config.yaml) and rv_train.train.get_model(cfg,
    calculate_dataset_stats=False) build QwenActor (Qwen2.5-VL-3B, horizon 8, two cameras tiled, 0-1000 bins); then
    what rv_train.train.load_model does for a model with from_pretrained: QwenActor.from_pretrained(<model_dir>/
    model_last) and set_dataset_stats(pickle of <model_dir>/dataset_stats.pkl). Differences: QwenActor's constructor
    first loads cfg.MODEL.QWEN.qwen_model_id (Qwen/Qwen2.5-VL-3B-Instruct from the hub, not available offline); it is
    pointed at model_last as well, which from_pretrained then loads again (the same weights). load_model also
    torch.load()s model_last.pth, which only supplies the epoch number, so model_last.pth is not downloaded. No
    torch.compile (VLA-0's eval compiles by default; speed only);
  - the observation: roboverse.evals.libero.eval.libero_to_rv_obs, i.e. libero_to_lerobot_format (the 256x256 renders
    rotated 180 degrees, /255 as float32), le_sample_to_rv_sample (x255, cameras in the LeRobot order image,
    wrist_image -> 3p1, 3p2), remove_keys, image_unifier_transform(eval=True: centre crop 0.875 -> 224, resize to 224)
    and the batching. eval.py and dataloader.py import LIBERO and lerobot at module level, so the few lines of those two
    functions are repeated here (marked below); image_unifier_transform and remove_keys are imported;
  - the action: model(**obs, get_loss=False, get_action=True, generate_temperature=0.0) (greedy, VLA-0's
    NumberSpaceOnlyProcessor), out_ori_act[0] (8 x 7); eval_run's gripper rule (a last dimension not in {-1, 1}
    becomes 1 if > 0 else -1) is applied here before the actions are sent.
The client (iv.eval_main --model vla0 --send_raw_256 1) sends the rotated 256x256 renders (observation/image_256,
observation/wrist_image_256) and the task language; replan_steps = 8 (the checkpoint's horizon), no ensemble.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import pickle
import subprocess
import time

import numpy as np

IV = pathlib.Path(__file__).resolve().parents[1]


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class Vla0Backend:
    def __init__(self, model_dir: str, device: int = 0):
        import torch
        from rv_train import train as rv
        from yacs.config import CfgNode

        self.torch = torch
        self.model_dir = pathlib.Path(model_dir)
        cfg = rv.get_cfg(str(self.model_dir / "config.yaml"), cfg_opts="")
        cfg2 = cfg.clone()
        cfg2.defrost()
        cfg2.MODEL.QWEN.qwen_model_id = str(self.model_dir / "model_last")  # instead of the hub id (see docstring)
        cfg2.freeze()
        model = rv.get_model(cfg2, calculate_dataset_stats=False)
        model.to(device)
        model.from_pretrained(str(self.model_dir / "model_last"))
        with open(self.model_dir / "dataset_stats.pkl", "rb") as f:
            model.set_dataset_stats(pickle.load(f))
        model.eval()
        self.model, self.cfg = model, cfg
        from roboverse.main import get_cfg as rv_get_cfg

        self.rv_cfg = rv_get_cfg(cfg.DATALOADER.ROBOVERSE.cfg_path, cfg.DATALOADER.ROBOVERSE.cfg_opts)
        self.horizon = int(cfg.MODEL.QWEN.horizon)
        self.device = device
        self.info = {
            "models": ["vla0"], "backend": "vla0_server (NVlabs/vla0 inference code)",
            "checkpoint": str(self.model_dir / "model_last"), "horizon": self.horizon,
            "vla0_commit": subprocess.run(["git", "-C", str(IV / "third_party" / "vla0"), "rev-parse", "HEAD"],
                                          capture_output=True, text=True).stdout.strip(),
            "iv_version": subprocess.run(["git", "-C", str(IV), "describe", "--tags", "--always", "--dirty"],
                                         capture_output=True, text=True).stdout.strip(),
            "dataset_stats_sha256": _sha256(self.model_dir / "dataset_stats.pkl"),
            "cfg_path": cfg.DATALOADER.ROBOVERSE.cfg_path, "cfg_opts": cfg.DATALOADER.ROBOVERSE.cfg_opts,
            "generate_temperature": 0.0, "torch_compile": False, "ensemble_prediction": 1,
        }
        self.n = 0

    def metadata(self) -> dict:
        return {"ici_vla": self.info}

    def new_session(self) -> dict:
        return {"episode": None}

    # --- repeated from roboverse/evals/libero/eval.py::libero_to_lerobot_format (input: already rotated renders)
    def _lerobot_format(self, image_256: np.ndarray, wrist_256: np.ndarray, language: str) -> dict:
        torch = self.torch
        image = torch.tensor(image_256 / 255.0, dtype=torch.float32).permute(2, 0, 1)
        wrist = torch.tensor(wrist_256 / 255.0, dtype=torch.float32).permute(2, 0, 1)
        return {"image": image, "wrist_image": wrist, "task": language}

    # --- repeated from roboverse/datasets/lerobot/dataloader.py::le_sample_to_rv_sample (history 1, no actions)
    def _rv_sample(self, sample: dict) -> dict:
        from einops import rearrange

        torch = self.torch
        le_cam_list = ["image", "wrist_image"]  # metadata.camera_keys of physical-intelligence/libero, in order
        rgb = [sample[x] * 255 for x in le_cam_list]
        rgb = [rearrange(x, "c h w -> 1 1 h w c") for x in rgb]
        return {"rgb": torch.cat(rgb, dim=1).numpy(), "instr": sample["task"]}

    def obs(self, image_256, wrist_256, language) -> dict:
        import roboverse.constants as c
        from roboverse.unifiers.image_unifier import image_unifier_transform, remove_keys

        torch, cfg = self.torch, self.rv_cfg
        obs = self._rv_sample(self._lerobot_format(image_256, wrist_256, language))
        keys_to_remove = list(c.REQUIRED_KEYS_3D_COMPATIBLE)
        if not cfg.IMAGE.return_ee:
            keys_to_remove.extend(c.REQUIRED_KEYS_EE_COMPATIBLE)
        if not cfg.IMAGE.return_ori_act:
            keys_to_remove.extend(c.REQUIRED_KEYS_ORIGINAL_ACTION)
        if not cfg.IMAGE.return_proprio:
            keys_to_remove.extend(c.REQUIRED_KEYS_PROPRIO)
        obs = remove_keys(obs, keys_to_remove)
        obs = image_unifier_transform(cfg, obs, sample_cam_list=cfg.IMAGE.cam_list, eval=True)
        for key in obs.keys():
            if key == "instr":
                obs["instr"] = [obs["instr"]]
            else:
                obs[key] = torch.tensor(obs[key][None], dtype=torch.float32).to(self.device)
        return obs

    def infer(self, session: dict, req: dict) -> dict:
        torch = self.torch
        t0 = time.time()
        if req.get("episode") != session["episode"]:
            session["episode"] = req.get("episode")
        model_obs = self.obs(np.asarray(req["observation/image_256"]), np.asarray(req["observation/wrist_image_256"]),
                             str(req["prompt"]))
        with torch.no_grad():
            out = self.model(**model_obs, generate_temperature=0.0, get_loss=False, get_action=True)
        chunk = out["out_ori_act"][0].cpu().numpy().astype(np.float64)
        fixed = 0
        for act in chunk:  # eval_run's gripper rule
            if not (act[-1] in [1, -1]):
                act[-1] = 1 if act[-1] > 0 else -1
                fixed += 1
        self.n += 1
        info = {"pred_action_txt": out["pred_action_txt"][0], "gripper_binarized": fixed,
                "gen_seconds": round(time.time() - t0, 3), "rgb_shape": list(model_obs["rgb"].shape)}
        return {"actions": chunk, "info": info, "episode": req.get("episode")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", default=str(IV / "models" / "vla0-libero"))
    p.add_argument("--port", type=int, required=True)
    a = p.parse_args()
    from iv.wsserver import Server

    os.chdir(IV / "third_party" / "vla0")
    backend = Vla0Backend(a.model_dir)
    print(f"[vla0_server] ready {backend.info}", flush=True)
    Server(backend, port=a.port, max_workers=1).serve_forever()


if __name__ == "__main__":
    main()
