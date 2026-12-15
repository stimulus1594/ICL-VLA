"""Helper of tests/test_client.py: capture the first request a client sends for trial 0 of a task (no server).

  official (env_official_client.sh):  python capture_request.py official <suite> <unseen_index> <render> <out.npz>
      runs code_official/examples/libero/main_incontext.py unchanged (runpy, 1 trial of the suite's held-out task
      <unseen_index>) with openpi_client.websocket_client_policy.WebsocketClientPolicy replaced by a recorder; the
      recorder stores the first request and raises, which main_incontext.py catches (it ends the episode).
  ours (env_client.sh):               python capture_request.py ours <suite> <task_id> <render> <out.npz>
      runs libero_icl.eval_libero.run_task (1 trial) with official_eval's float64 state and OfficialPolicy on a
      recorder client; the recorder stores the first request and raises (run_task stops there).
render: colorspace_linear (eicl.cf_colorspace_eval patch first) or default.
"""

from __future__ import annotations

import json
import pathlib
import runpy
import sys
import tempfile
import types

import numpy as np

CO = pathlib.Path(__file__).resolve().parents[1]


class Captured(Exception):
    pass


def save(req: dict, out: str) -> None:
    arrays = {k.replace("/", "__"): np.asarray(v) for k, v in req.items() if not isinstance(v, dict)}
    meta = {k: {"type": type(v).__name__, "dtype": str(np.asarray(v).dtype)} for k, v in req.items()}
    meta["_dicts"] = {k: v for k, v in req.items() if isinstance(v, dict)}
    np.savez(out, **arrays, _meta=np.asarray(json.dumps(meta)))
    print("CAPTURED", json.dumps(meta), flush=True)


def recorder_class(out: str):
    class Recorder:
        def __init__(self, *a, **k):
            pass

        def get_server_metadata(self):
            return {}

        def infer(self, obs):
            save(obs, out)
            raise Captured("first request captured")

    return Recorder


def main() -> None:
    who, suite, idx, render, out = sys.argv[1:6]
    if render == "colorspace_linear":
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    tmp = pathlib.Path(tempfile.mkdtemp(dir=CO / ".cache" / "tmp"))
    if who == "official":
        import openpi_client.websocket_client_policy as wcp

        wcp.WebsocketClientPolicy = recorder_class(out)
        main_py = CO / "code_official" / "examples" / "libero" / "main_incontext.py"
        sys.argv = [str(main_py), "--task-suite-name", suite, "--unseen-task-index", idx, "--num-trials-per-task", "1",
                    "--results-out-path", str(tmp / "r.json"), "--video-out-path", str(tmp / "v")]
        runpy.run_path(str(main_py), run_name="__main__")
        return
    import official_eval
    from libero_icl import common, eval_libero
    from official_client import OfficialPolicy

    common.obs_to_state = official_eval.obs_to_state_f64
    pol = OfficialPolicy(0, client=recorder_class(out)(), demo_parts="task")
    args = types.SimpleNamespace(suite=suite, num_trials=1, init_offset=0, seed=7, replan_steps=5, video=0,
                                 save_retrieval=1)
    np.random.seed(7)
    try:
        eval_libero.run_task(pol, args, int(idx), tmp / "task.json")
    except Captured:
        pass


if __name__ == "__main__":
    main()
