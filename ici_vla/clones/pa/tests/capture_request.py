"""Helper of tests/test_client.py: capture the first request a client sends for trial 0 of a task (no server).
Adapted from $PA/cfo/tests/capture_request.py (cf_official official_m1, there for main_incontext.py).

  official (env_official_client.sh):  python capture_request.py official <suite> <task_id> <render> true <out.npz>
      runs code_official/examples/libero/main.py unchanged (runpy, 1 trial per task) with
      openpi_client.websocket_client_policy.WebsocketClientPolicy replaced by a recorder. main.py goes through the
      suite's tasks in order; for tasks before <task_id> the recorder raises an Exception, which main.py catches (it
      ends that episode); for <task_id> it stores the first request and raises a BaseException, which ends main.py.
  ours (env_client.sh):               python capture_request.py ours <suite> <task_id> <render> <instruction> <out.npz>
      runs libero_icl.eval_libero.run_task (1 trial) with pc_eval's float64 state and PcPolicy(instruction) on a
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

PA = pathlib.Path(__file__).resolve().parents[1]
CO = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/cf_official")


class Captured(BaseException):
    pass


class Skip(Exception):
    pass


def save(req: dict, out: str) -> None:
    arrays = {k.replace("/", "__"): np.asarray(v) for k, v in req.items() if not isinstance(v, dict)}
    meta = {k: {"type": type(v).__name__, "dtype": str(np.asarray(v).dtype)} for k, v in req.items()}
    np.savez(out, **arrays, _meta=np.asarray(json.dumps(meta)))
    print("CAPTURED", json.dumps(meta), flush=True)


def recorder_class(out: str, target_prompt: str | None):
    class Recorder:
        def __init__(self, *a, **k):
            pass

        def get_server_metadata(self):
            return {}

        def infer(self, obs):
            if target_prompt is not None and obs.get("prompt") != target_prompt:
                raise Skip("not the captured task")
            save(obs, out)
            raise Captured("first request captured")

    return Recorder


def main() -> None:
    who, suite, task_id, render, instruction, out = sys.argv[1:7]
    if render == "colorspace_linear":
        from eicl.cf_colorspace_eval import patch_texture_colorspace

        patch_texture_colorspace()
    (PA / ".cache" / "tmp").mkdir(parents=True, exist_ok=True)
    tmp = pathlib.Path(tempfile.mkdtemp(dir=PA / ".cache" / "tmp"))
    if who == "official":
        assert instruction == "true", "main.py always sends the task's own language"
        from libero.libero import benchmark

        language = benchmark.get_benchmark_dict()[suite]().get_task(int(task_id)).language
        import openpi_client.websocket_client_policy as wcp

        wcp.WebsocketClientPolicy = recorder_class(out, language)
        main_py = CO / "code_official" / "examples" / "libero" / "main.py"
        sys.argv = [str(main_py), "--args.task-suite-name", suite, "--args.num-trials-per-task", "1",
                    "--args.results-out-path", str(tmp / "r.json"), "--args.video-out-path", str(tmp / "v")]
        try:
            runpy.run_path(str(main_py), run_name="__main__")
        except Captured:
            pass
        return
    import pc_eval
    from libero_icl import common, eval_libero
    from pc_client import PcPolicy

    common.obs_to_state = pc_eval.obs_to_state_f64
    pol = PcPolicy(0, client=recorder_class(out, None)(), instruction=instruction)
    args = types.SimpleNamespace(suite=suite, num_trials=1, init_offset=0, seed=7, replan_steps=5, video=0,
                                 save_retrieval=1)
    np.random.seed(7)
    try:
        eval_libero.run_task(pol, args, int(task_id), tmp / "task.json")
    except Captured:
        pass


if __name__ == "__main__":
    main()
