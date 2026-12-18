"""Load LIBERO exclusively from the pinned project checkout, with a private config."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from protocol import DEV, OUT, ROOT, array_hash, atomic, require


@lru_cache(maxsize=1)
def prepare():
    lib = ROOT / "cf_official/code_official/third_party/libero"
    data = lib / "libero/libero"
    require((data / "benchmark/__init__.py").is_file(), "missing in-tree LIBERO package")
    # Use a local regular outer package so that a site-packages namespace
    # cannot capture 'libero.libero' on a different host.
    cfg = OUT / "sim_config"
    (cfg / "libero").mkdir(exist_ok=True, parents=True)
    (cfg / "libero/__init__.py").write_text("__path__ = [" + repr(str(lib / "libero")) + "]\n")
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg)
    sys.path.insert(0, str(cfg))
    dirs = {
        "benchmark_root": "benchmark",
        "bddl_files": "bddl_files",
        "init_states": "init_files",
        "assets": "assets",
        "datasets": "datasets",
    }
    (cfg / "datasets").mkdir(exist_ok=True)
    settings = {k: str((cfg if k == "datasets" else data) / v) for k, v in dirs.items()}
    require(all(Path(p).is_dir() for p in settings.values()), "LIBERO asset layout")
    atomic(cfg / "config.yaml", settings)
    from libero.libero import benchmark

    require(Path(benchmark.__file__).resolve().parent == data / "benchmark", "unexpected LIBERO module")
    from eicl.cf_colorspace_eval import patch_texture_colorspace

    patch_texture_colorspace()
    return benchmark


@lru_cache(maxsize=2)
def bench(suite):
    return prepare().get_benchmark_dict()[suite]()


@lru_cache(maxsize=4)
def states(suite, index):
    import torch

    require(suite.removeprefix("libero_") + f"{index:02d}" in DEV, "outside dev scenes")
    group = bench(suite)
    task = group.get_task(index)
    path = (
        ROOT
        / "cf_official/code_official/third_party/libero/libero/libero/init_files"
        / task.problem_folder
        / task.init_states_file
    )
    # Restrict the loader to arrays from the pinned benchmark, even with PyTorch 2.6+.
    with torch.serialization.safe_globals(
        [
            np.core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("float64")),
            type(np.dtype("float32")),
        ]
    ):
        x = torch.load(path, weights_only=True, map_location="cpu")
    require(len(x) >= 35 and np.isfinite(np.asarray(x)).all(), "invalid initial states")
    return x


def render_smoke():
    from libero_icl import common

    result = {}
    for key in DEV:
        suite = "libero_" + key[:-2]
        index = int(key[-2:])
        task = bench(suite).get_task(index)
        initial = states(suite, index)[30]
        env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=7)
        try:
            np.random.seed(1222)
            env.reset()
            obs = env.set_init_state(initial)
            for _ in range(common.NUM_STEPS_WAIT):
                obs, _, done, _ = env.step(common.DUMMY_ACTION)
                require(not done, "success during settling")
            top, wrist = common.obs_to_images(obs)
            state = common.obs_to_state(obs)
            require(
                all(v.shape == (224, 224, 3) and v.std() > 1 for v in (top, wrist))
                and state.shape == (8,)
                and np.isfinite(state).all(),
                "invalid simulated frames",
            )
            result[key] = {
                "initial_count": len(states(suite, index)),
                "scene_sha": array_hash(top, wrist, state),
            }
        finally:
            env.close()
    return result


if __name__ == "__main__":
    from protocol import report_dir

    report = render_smoke()
    atomic(report_dir(sys.argv[1]) / "sim_check.json", report)
    print("LIBERO rendering passed", sorted(report))
