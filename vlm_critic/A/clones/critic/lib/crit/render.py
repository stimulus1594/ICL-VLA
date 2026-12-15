"""Render recorded LIBERO simulator states (no action replay) in two texture modes, for the image unification of M1.

  'default' : MuJoCo 3.8.1 as installed reads the colorspace of PNG textures (files with an sRGB chunk come out darker).
              This is how the gxllll rollouts (openpi env) were rendered.
  'linear'  : every file texture gets colorspace="linear" (patch from embodied_icl/eicl/cf_colorspace_eval.py), which
              reproduces the original LIBERO hdf5 frames.

The hdf5 frame obs[t] is the observation after action t, i.e. the render of states[t + 1] (checked in M1).
Images are returned in raw robosuite orientation (same as the hdf5 files).

MuJoCo caches decoded texture files by name within a process, so whichever texture mode compiles a scene first wins
for every later compile. A process may therefore only use one mode (enforced below).
"""

from __future__ import annotations

import os
import pathlib
import re

import numpy as np

_STATE = {"linear": False, "patched": False, "mode": None}


def _patch() -> None:
    if _STATE["patched"]:
        return
    import robosuite.utils.binding_utils as bu

    orig = bu.MjSim.from_xml_string.__func__

    def from_xml_string(cls, xml):
        if _STATE["linear"]:
            xml = re.sub(r"<texture(?![^>]*colorspace)([^>]*\sfile=)", r'<texture colorspace="linear"\1', xml)
        return orig(cls, xml)

    bu.MjSim.from_xml_string = classmethod(from_xml_string)
    _STATE["patched"] = True


def libero_root() -> str:
    return os.environ.get("LIBERO_ROOT", "/high_perf_store3/users/fuhu/shared/libero/LIBERO")


def remap_model_xml(xml: str) -> str:
    """Asset paths of a recorded demo XML -> local robosuite / LIBERO checkouts (same as eicl.libero_subtasks)."""
    from libero.libero.utils.utils import postprocess_model_xml

    xml = postprocess_model_xml(xml, {})
    root = str(pathlib.Path(libero_root()) / "libero/libero")

    def fix(m):
        path = m.group(1)
        if "/chiliocosm/" in path:
            path = root + "/" + path.split("/chiliocosm/", 1)[1]
        elif "/libero/libero/" in path:
            path = root + "/" + path.rsplit("/libero/libero/", 1)[1]
        return f'file="{path}"'

    return re.sub(r'file="([^"]+)"', fix, xml)


class StateRenderer:
    """One OffScreenRenderEnv per (task, texture mode, resolution); `load(xml)` switches to a demo's model."""

    def __init__(self, suite: str, task: str, mode: str, res: int):
        _patch()
        from libero.libero.envs import OffScreenRenderEnv

        if _STATE["mode"] not in (None, mode):
            raise RuntimeError(f"texture mode {mode} requested after {_STATE['mode']} in the same process")
        _STATE["mode"] = mode
        self.mode = mode
        bddl = f"{libero_root()}/libero/libero/bddl_files/{suite}/{task}.bddl"
        _STATE["linear"] = mode == "linear"
        self.env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=res, camera_widths=res)
        self.env.reset()
        self._xml = None

    def load(self, xml: str) -> None:
        if xml is self._xml:
            return
        _STATE["linear"] = self.mode == "linear"
        self.env.env.reset_from_xml_string(remap_model_xml(xml))
        self.env.env.sim.reset()
        self._xml = xml

    def render(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obs = self.env.regenerate_obs_from_state(state)
        return obs["agentview_image"].copy(), obs["robot0_eye_in_hand_image"].copy()

    def close(self) -> None:
        self.env.close()
