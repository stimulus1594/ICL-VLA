"""Unattended driver for the remaining experiments (M4-M6) on one 8-GPU machine.

Every stage is idempotent, so the driver can be stopped and restarted at any time: training runs with --resume
(continues from its latest checkpoint) and counts as done when the final step's checkpoint exists; an evaluation job
counts as done when its result file exists. A training process that is already running (pid file logs/train_<tag>.pid)
is adopted instead of started twice; a crashed one is relaunched with --resume (3 attempts).

Schedule (task book sections 6 and 8):
  1. B0 training, 8 GPUs, 30k steps
  2. B1 x4 (100 steps from B0's final params on the A8 demo of S1/S2/O1/O2, 2 GPUs each) and, at the same time, B0 on
     the 4 training tasks
  3. CF-A (GPUs 0-3) and CF-B (GPUs 4-7) training, 20k steps each, global batch 32 as in 5.3. Once B0's training-task
     evaluations are in: M4 gate (mean success >= 70%), otherwise both are stopped and the driver exits (the task book
     asks to investigate first); after the gate: B0 on the held-out tasks, each B1 model on its task, offline check B0
  4. Each CF model as soon as its training is done: training tasks (c1), held-out c1-c6, offline action-error check
  5. contextflow.summarize when everything is in
Evaluation processes share the GPUs with training (all processes allocate on demand); at most --evals_per_gpu of them
per GPU while a training runs. Milestones are appended to PROGRESS.md. Only one driver per mode may run across all
machines (lock file logs/pipeline_<main|ema>.lock with a heartbeat); a second one exits right away.

  source env.sh; cd code; setsid nohup python -m contextflow.pipeline >> ../logs/pipeline.log 2>&1 < /dev/null &
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import time

CF_ROOT = pathlib.Path(os.environ.get("CF_ROOT", "/high_perf_store3/users/fuhu/zero-wam/contextflow_pi05"))
OUT_ROOT = pathlib.Path(os.environ.get("PB_ROOT", "/high_perf_store3/users/fuhu/zero-wam/pi0_check/B"))  # pi0_check: outputs here, CF_ROOT only read
CODE = OUT_ROOT / "code"
LOGS = OUT_ROOT / "logs"
CKPT = OUT_ROOT / "outputs" / "checkpoints"
EVAL = OUT_ROOT / "outputs" / "eval"
REPORT = OUT_ROOT / "outputs" / "report"
NUM_GPUS = 8
GATE = 0.70
POLL_S = 60

# name -> (config, exp_name, final step)
RUNS = {"b0": ("b0", "run", 29_999), "cf_a": ("cf_a", "run", 19_999), "cf_b": ("cf_b", "run", 19_999),
        # EMA experiment: cf_*_ema are trained with EMA 0.999, their final checkpoint holds the EMA weights as `params`;
        # *_ema_raw are the raw weights of the same run (export_raw)
        "cf_a_ema": ("cf_a_ema", "run", 19_999), "cf_a_ema_raw": ("cf_a_ema", "run_raw", 19_999),
        "cf_b_ema": ("cf_b_ema", "run", 19_999), "cf_b_ema_raw": ("cf_b_ema", "run_raw", 19_999),
        "b0_strict": ("b0_strict", "run", 29_999), "cf_b_strict": ("cf_b_strict", "run", 19_999)}
# 6.3 conditions -> (--demo, --no_prompt)
CONDITIONS = {"c1": ("task", 0), "c2": ("none", 0), "c3": ("mismatch", 0), "c4": ("task", 1), "c5": ("full", 0),
              "c6": ("other", 0)}
HELD = ("S1", "S2", "O1", "O2")
TRAIN_TASKS = ("TS1", "TS2", "TO1", "TO2")


def log(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def progress(title: str, lines: list[str]) -> None:
    """Append a milestone entry to PROGRESS.md (read from other machines)."""
    with open(LOGS / "pipeline_PROGRESS.md", "a") as f:
        f.write(f"\n## {time.strftime('%F %T')} {title} (auto: contextflow.pipeline)\n")
        f.writelines(f"- {x}\n" for x in lines)
    log(f"PROGRESS: {title}: {' | '.join(lines)}")


def once(key: str) -> bool:
    """True the first time it is called for `key` (marker files survive driver restarts)."""
    marker = LOGS / "pipeline_markers" / key
    if marker.exists():
        return False
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return True


def splits() -> dict:
    return json.loads((CF_ROOT / "data" / "splits.json").read_text())


def final_dir(run: str) -> pathlib.Path:
    config, exp, step = RUNS[run]
    return CKPT / config / exp / str(step)


def b1_dir(task: str) -> pathlib.Path:
    return CKPT / "b1" / task / "99"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


LOCK_STALE_S = 900


def acquire_lock(lock: pathlib.Path) -> None:
    """One driver per mode across machines (they share logs/, checkpoints and results on vePFS). The lock holds host
    and pid and is touched at every poll; a lock older than LOCK_STALE_S, or of a dead process on this host, is taken
    over."""
    if lock.exists():
        try:
            host, pid = lock.read_text().split()[:2]
            pid = int(pid)
        except (ValueError, OSError):
            host, pid = "?", 0
        age = time.time() - lock.stat().st_mtime
        dead_here = host == socket.gethostname() and not _pid_alive(pid)
        if age < LOCK_STALE_S and not dead_here:
            log(f"another driver holds {lock} ({host} pid {pid}, heartbeat {age:.0f} s ago); exiting")
            sys.exit(3)
    lock.write_text(f"{socket.gethostname()} {os.getpid()} {time.strftime('%F %T')}\n")


# ---------------------------------------------------------------------------------------------------------------------
# GPU jobs that are not training: closed-loop evaluations and offline checks


@dataclasses.dataclass
class EvalJob:
    tag: str  # model/condition/task, e.g. cf_a/c1/S1
    config: str
    checkpoint: pathlib.Path
    suite: str
    task_id: int
    out_dir: pathlib.Path
    demo: str = "task"
    no_prompt: int = 0

    @property
    def result(self) -> pathlib.Path:
        return self.out_dir / f"task_{self.task_id:02d}.json"

    @property
    def claim(self) -> pathlib.Path | None:
        return self.out_dir / f"task_{self.task_id:02d}.claim"

    def cmd(self) -> list[str]:
        return [sys.executable, "-m", "libero_icl.eval_libero", "--policy", "contextflow", "--config", self.config,
                "--checkpoint", str(self.checkpoint), "--suite", self.suite, "--task_ids", str(self.task_id),
                "--exclude", "", "--num_trials", "50", "--init_offset", "0", "--seed", "7", "--replan_steps", "5",
                "--demo", self.demo, "--no_prompt", str(self.no_prompt), "--out_dir", str(self.out_dir)]


@dataclasses.dataclass
class OfflineJob:
    """M5 offline action error (contextflow.offline_eval) on the held-out tasks."""

    model: str

    @property
    def tag(self) -> str:
        return f"offline/{self.model}"

    @property
    def checkpoint(self) -> pathlib.Path:
        return final_dir(self.model)

    @property
    def result(self) -> pathlib.Path:
        return REPORT / f"offline_{self.model}.json"

    @property
    def out_dir(self) -> pathlib.Path:
        return REPORT

    claim = None

    def cmd(self) -> list[str]:
        conds = "c1,c2,c3,c4,c5" if self.model != "b0" else "none"
        return [sys.executable, "-m", "contextflow.offline_eval", "--config", self.model, "--checkpoint",
                str(self.checkpoint), "--conditions", conds, "--out", str(self.result)]


def _task(name: str) -> tuple[str, int]:
    s = splits()
    d = s["held_out"].get(name) or s["train_eval_tasks"][name]
    return d["suite"], int(d["suite_task_id"])


def model_jobs(model: str, names, conditions=("c1",)) -> list[EvalJob]:
    """A pi0.5 baseline (b0, b0_strict; conditions ignored) or a ContextFlow model under the given 6.3 conditions."""
    jobs = []
    for cond in conditions:
        for name in names:
            suite, tid = _task(name)
            if model.startswith("b0"):
                jobs.append(EvalJob(f"{model}/{name}", RUNS[model][0], final_dir(model), suite, tid, EVAL / model / suite))
            else:
                demo, no_prompt = CONDITIONS[cond]
                jobs.append(EvalJob(f"{model}/{cond}/{name}", RUNS[model][0], final_dir(model), suite, tid,
                                    EVAL / model / cond / suite, demo, no_prompt))
        if model.startswith("b0"):
            break
    return jobs


def b1_jobs() -> list[EvalJob]:
    out = []
    for name in HELD:
        suite, tid = _task(name)
        out.append(EvalJob(f"b1/{name}", "b0", b1_dir(name), suite, tid, EVAL / "b1" / suite))
    return out


def claim_owner_alive(job) -> bool:
    """eval_libero claims a task before running it; a claim left by a dead process of this host is removed."""
    if job.claim is None or not job.claim.exists():
        return False
    try:
        host, pid = job.claim.read_text().split()[:2]
    except (ValueError, OSError):
        return False
    if host != socket.gethostname():
        return True  # another machine: leave it alone
    if _pid_alive(int(pid)):
        return True
    job.claim.unlink(missing_ok=True)
    return False


class EvalPool:
    def __init__(self, gpus: list[int], lock: pathlib.Path | None = None):
        self.gpus = gpus
        self.lock = lock  # driver lock, touched at every step (heartbeat)
        self.queue: list = []
        self.running: dict[str, tuple[subprocess.Popen, int, object]] = {}
        self.failures: dict[str, int] = {}

    def submit(self, jobs: list) -> None:
        known = set(self.running) | {j.tag for j in self.queue}
        for j in jobs:
            if not j.result.exists() and j.tag not in known:
                self.queue.append(j)
                known.add(j.tag)

    def step(self, per_gpu: int) -> None:
        if self.lock is not None:
            os.utime(self.lock)
        for tag, (p, gpu, job) in list(self.running.items()):
            if p.poll() is None:
                continue
            del self.running[tag]
            if job.result.exists():
                msg = ""
                if isinstance(job, EvalJob):
                    r = json.loads(job.result.read_text())
                    msg = f": {r['num_success']}/{r['num_trials']} ({r['seconds']:.0f}s)"
                log(f"{tag} done on GPU {gpu}{msg}")
            else:
                self.failures[tag] = self.failures.get(tag, 0) + 1
                log(f"{tag} exited with {p.returncode} and no result (failure {self.failures[tag]}), see its log")
                if self.failures[tag] < 3:
                    self.queue.append(job)
        load = {g: 0 for g in self.gpus}
        for _, g, _ in self.running.values():
            load[g] += 1
        waiting = []
        while self.queue:
            job = self.queue.pop(0)
            if job.result.exists():
                continue
            if not job.checkpoint.exists() or claim_owner_alive(job):
                waiting.append(job)  # checkpoint not there yet, or run by a live process outside this driver
                continue
            gpu = min(self.gpus, key=lambda g: load[g])
            if load[gpu] >= per_gpu:
                waiting.append(job)
                break
            job.out_dir.mkdir(parents=True, exist_ok=True)
            lf = LOGS / "eval" / f"{job.tag.replace('/', '_')}.log"
            lf.parent.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_PREALLOCATE="false",
                       XLA_PYTHON_CLIENT_MEM_FRACTION="0.3")
            p = subprocess.Popen(job.cmd(), cwd=CODE, env=env, stdout=open(lf, "a"), stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
            self.running[job.tag] = (p, gpu, job)
            load[gpu] += 1
            log(f"{job.tag} started on GPU {gpu} (pid {p.pid})")
        self.queue = waiting + self.queue

    def pending(self, jobs: list | None = None) -> bool:
        """Some of `jobs` (default: all submitted) still run or can still produce a result (checkpoint exists, fewer
        than 3 failures)."""
        if jobs is None:
            jobs = self.queue + [j for _, _, j in self.running.values()]
        return any(j.tag in self.running or (not j.result.exists() and j.checkpoint.exists()
                                             and self.failures.get(j.tag, 0) < 3) for j in jobs)


def rate(jobs: list[EvalJob]) -> tuple[int, int]:
    s = n = 0
    for j in jobs:
        if j.result.exists():
            r = json.loads(j.result.read_text())
            s, n = s + r["num_success"], n + r["num_trials"]
    return s, n


def per_task(jobs: list[EvalJob]) -> str:
    out = []
    for j in jobs:
        if j.result.exists():
            r = json.loads(j.result.read_text())
            out.append(f"{j.tag.split('/')[-1]} {r['num_success']}/{r['num_trials']}")
        else:
            out.append(f"{j.tag.split('/')[-1]} missing")
    return ", ".join(out)


# ---------------------------------------------------------------------------------------------------------------------
# training


def _last_loss(logfile: pathlib.Path) -> tuple[int, str] | None:
    try:
        with open(logfile, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - 200_000))
            tail = f.read().decode(errors="replace")
    except OSError:
        return None
    m = re.findall(r"Step (\d+): .*?loss=([-\w.]+)", tail)
    return (int(m[-1][0]), m[-1][1]) if m else None


class Trainer:
    """One training run, polled by the main loop: adopt or start the process, relaunch with --resume after a crash."""

    def __init__(self, tag: str, args: list[str], done: pathlib.Path, gpus: list[int], max_attempts: int = 3):
        self.tag, self.args, self.done, self.gpus, self.max_attempts = tag, args, done, gpus, max_attempts
        self.pidfile, self.logfile = LOGS / f"train_{tag}.pid", LOGS / f"train_{tag}.log"
        self.needle = f"--config {args[args.index('--config') + 1]} --exp_name {args[args.index('--exp_name') + 1]}"
        self.proc: subprocess.Popen | None = None
        self.pid: int | None = None
        self.attempts = 0
        self.state = "done" if done.exists() else "pending"
        self.t0 = time.time()

    def _adopt(self) -> int | None:
        try:
            pid = int(self.pidfile.read_text().split()[0])
            cmdline = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (ValueError, OSError):
            return None
        return pid if "contextflow.train" in cmdline and self.needle in cmdline else None

    def _alive(self) -> bool:
        if self.proc is not None:
            return self.proc.poll() is None
        return self.pid is not None and _pid_alive(self.pid)

    def poll(self) -> str:
        if self.state in ("done", "failed"):
            return self.state
        if self.done.exists() and not self._alive():
            self.state = "done"
            log(f"train {self.tag}: done")
            return self.state
        if self.pid is not None and self._alive():
            last = _last_loss(self.logfile)
            if last is not None and not re.fullmatch(r"[0-9.]+(e-?\d+)?", last[1]):
                self.kill()
                self.state = "failed"
                progress(f"{self.tag} training stopped: loss {last[1]} at step {last[0]}", [f"log {self.logfile}"])
            return self.state
        if self.pid is not None:  # the process exited before the final checkpoint
            rc = self.proc.returncode if self.proc is not None else "?"
            log(f"train {self.tag}: pid {self.pid} exited ({rc}) before {self.done}; see {self.logfile}")
            self.pid = self.proc = None
            if self.attempts >= self.max_attempts:
                self.state = "failed"
                progress(f"{self.tag} training failed {self.attempts} times", [f"last log: {self.logfile}"])
                return self.state
        pid = self._adopt()
        if pid is not None:
            self.pid = pid
            log(f"train {self.tag}: adopted running pid {pid}")
        else:
            self.attempts += 1
            cmd = [sys.executable, "-m", "contextflow.train", *self.args, "--fsdp_devices", str(len(self.gpus)), "--resume"]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, self.gpus)),
                       XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION="0.95")
            self.proc = subprocess.Popen(cmd, cwd=CODE, env=env, stdout=open(self.logfile, "a"), stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            self.pid = self.proc.pid
            self.pidfile.write_text(f"{self.pid}\n")
            log(f"train {self.tag}: started pid {self.pid} on GPUs {self.gpus} (attempt {self.attempts}): {' '.join(cmd[2:])}")
        self.state = "running"
        return self.state

    def kill(self) -> None:
        if self.pid is not None and self._alive():
            os.killpg(os.getpgid(self.pid), 15) if self.proc is not None else os.kill(self.pid, 15)
            log(f"train {self.tag}: killed pid {self.pid}")


def train_summary(tag: str) -> str:
    """Loss at the first and last logged step and the median step time."""
    text = (LOGS / f"train_{tag}.log").read_text(errors="replace")
    steps = re.findall(r"Step (\d+): .*?loss=([0-9.]+)", text)
    rates = sorted(float(x) for x in re.findall(r"rate:([0-9.]+)s/it", text))
    med = rates[len(rates) // 2] if rates else float("nan")
    first, last = (steps[0], steps[-1]) if steps else (("?", "?"), ("?", "?"))
    return f"loss {first[1]} (step {first[0]}) -> {last[1]} (step {last[0]}); median {med:.2f} s/step; log logs/train_{tag}.log"


# ---------------------------------------------------------------------------------------------------------------------


def ema_main(args, pool, run_until) -> int:
    """EMA experiment: CF-A/CF-B retrained with an EMA of the weights (same seed/schedule as cf_a/cf_b). Each finished run is
    evaluated twice on the held-out and training tasks under c1: EMA weights and the raw weights of the same run."""
    ts = [Trainer("cf_a_ema", ["--config", "cf_a_ema", "--exp_name", "run"], final_dir("cf_a_ema"), [0, 1, 2, 3]),
          Trainer("cf_b_ema", ["--config", "cf_b_ema", "--exp_name", "run"], final_dir("cf_b_ema"), [4, 5, 6, 7])]
    all_jobs: list = []

    def side_work():
        for t in ts:
            if t.state != "done":
                continue
            if once(f"{t.tag}_train"):
                progress(f"EMA experiment: {t.tag} training done", [train_summary(t.tag), f"checkpoint {final_dir(t.tag)}"])
            raw = f"{t.tag}_raw"
            if not (final_dir(raw) / "params").exists() and once(f"export_{raw}"):
                r = subprocess.run([sys.executable, "-m", "contextflow.export_raw", "--checkpoint", str(final_dir(t.tag)),
                                    "--out", str(final_dir(raw))], cwd=CODE, stdout=open(LOGS / f"export_{raw}.log", "w"),
                                   stderr=subprocess.STDOUT, env=dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES=""))
                log(f"export {raw}: exit {r.returncode}")
            for m in (t.tag, raw):
                if (final_dir(m) / "params").exists():
                    jobs = model_jobs(m, HELD + TRAIN_TASKS, ("c1",))
                    pool.submit(jobs)
                    all_jobs.extend(j for j in jobs if j not in all_jobs)
        return True

    ok = run_until(ts, side_work)
    side_work()
    while pool.pending():
        pool.step(args.evals_per_gpu_idle)
        time.sleep(POLL_S)
    subprocess.run([sys.executable, "-m", "contextflow.ema_report"], cwd=CODE, check=False,
                   stdout=open(LOGS / "ema_report.log", "w"), stderr=subprocess.STDOUT)
    for m in ("cf_a_ema", "cf_a_ema_raw", "cf_b_ema", "cf_b_ema_raw"):
        held = model_jobs(m, HELD, ("c1",))
        hs, hn = rate(held)
        if once(f"{m}_eval"):
            progress(f"EMA experiment: {m} held-out (c1) {hs}/{hn}", [per_task(held), per_task(model_jobs(m, TRAIN_TASKS, ("c1",)))])
    log(f"EMA experiment done (trainings ok: {ok}); report outputs/report/ema.md")
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evals_per_gpu", type=int, default=2, help="evaluation processes per GPU while a training runs")
    p.add_argument("--evals_per_gpu_idle", type=int, default=4, help="... when no training runs")
    p.add_argument("--strict", type=int, default=1, help="afterwards train/evaluate the optional strict-split models")
    p.add_argument("--ema_only", type=int, default=0, help="only the EMA experiment (cf_a_ema, cf_b_ema; no B0/B1/CF baselines)")
    p.add_argument("--eval_gpus", default="0,1,2,3,5,6,7",
                   help="GPUs for evaluation processes; GPU 4 of this machine renders blank/corrupted EGL frames")
    args = p.parse_args()
    lock = LOGS / f"pipeline_{'ema' if args.ema_only else 'main'}.lock"
    acquire_lock(lock)
    pool = EvalPool([int(g) for g in args.eval_gpus.split(",")], lock)
    log(f"pipeline start on {socket.gethostname()} (pid {os.getpid()}, lock {lock.name})")

    def run_until(trainers: list[Trainer], extra=None) -> bool:
        """Poll trainers and the eval pool until every trainer is done or failed; extra() may return False to abort."""
        while True:
            states = [t.poll() for t in trainers]
            pool.step(args.evals_per_gpu if "running" in states else args.evals_per_gpu_idle)
            if extra is not None and extra() is False:
                for t in trainers:
                    t.kill()
                return False
            if all(s in ("done", "failed") for s in states):
                return all(s == "done" for s in states)
            time.sleep(POLL_S)

    if args.ema_only:
        return ema_main(args, pool, run_until)

    # 1. B0
    b0 = Trainer("b0", ["--config", "b0", "--exp_name", "run"], final_dir("b0"), list(range(8)))
    if not run_until([b0]):
        return 1
    if once("b0_train"):
        progress("M4: B0 training done", [train_summary("b0"), f"checkpoint {final_dir('b0')}"])

    # 2. B1 x4, B0 on the training tasks
    b0_train_jobs = model_jobs("b0", TRAIN_TASKS)
    pool.submit(b0_train_jobs)
    b1 = [Trainer(f"b1_{n}", ["--config", "b1", "--exp_name", n, "--b1_task", n, "--init_params",
                              str(final_dir("b0") / "params")], b1_dir(n), [2 * i, 2 * i + 1]) for i, n in enumerate(HELD)]
    if not run_until(b1):
        progress("B1 training failed for some tasks (their B1 evaluations are skipped)",
                 [f"{t.tag}: {t.state}, log logs/train_{t.tag}.log" for t in b1])
    elif once("b1_train"):
        progress("B1 x4 trained (100 steps each on the A8 demo)", [f"{t.tag}: {train_summary(t.tag)}" for t in b1])

    # 3. CF-A and CF-B; M4 gate as soon as B0's training-task results are in
    cfa = Trainer("cf_a", ["--config", "cf_a", "--exp_name", "run"], final_dir("cf_a"), [0, 1, 2, 3])
    cfb = Trainer("cf_b", ["--config", "cf_b", "--exp_name", "run"], final_dir("cf_b"), [4, 5, 6, 7])
    cf_conds = tuple(CONDITIONS)
    gate = {"done": False, "failed": False}

    def side_work():
        if not gate["done"] and not pool.pending(b0_train_jobs):
            s, n = rate(b0_train_jobs)
            ok = bool(n) and s / n >= GATE
            if once("b0_gate"):
                progress(f"M4: B0 on the 4 training tasks {s}/{n} = {100 * s / max(n, 1):.1f}% ({'pass' if ok else 'FAIL'}, gate 70%)",
                         [per_task(b0_train_jobs)])
            if not ok:
                log("M4 gate failed: stopping CF training; investigate before continuing")
                gate["failed"] = True
                return False
            gate["done"] = True
            pool.submit(model_jobs("b0", HELD) + b1_jobs() + [OfflineJob("b0")])
        for t in (cfa, cfb):
            if t.state == "done":
                if once(f"{t.tag}_train"):
                    progress(f"M5: {t.tag} training done", [train_summary(t.tag), f"checkpoint {final_dir(t.tag)}"])
                pool.submit(model_jobs(t.tag, TRAIN_TASKS) + model_jobs(t.tag, HELD, cf_conds) + [OfflineJob(t.tag)])
        return True

    ok = run_until([cfa, cfb], side_work)
    while not gate["done"] and not gate["failed"]:  # trainings finished before the gate evaluations (restart case)
        pool.step(args.evals_per_gpu_idle)
        side_work()
        time.sleep(POLL_S)
    if gate["failed"]:
        return 2
    side_work()

    # 4. all evaluations
    while pool.pending():
        pool.step(args.evals_per_gpu_idle)
        time.sleep(POLL_S)
    for m in ("b0", "cf_a", "cf_b"):
        if not final_dir(m).exists():
            continue
        tr = model_jobs(m, TRAIN_TASKS)
        held = model_jobs(m, HELD)
        s, n = rate(tr)
        hs, hn = rate(held)
        if once(f"{m}_eval"):
            progress(f"M6: {m} closed-loop results", [
                f"training tasks {s}/{n} = {100 * s / max(n, 1):.1f}% ({per_task(tr)})",
                f"held-out{' (c1)' if m != 'b0' else ''} {hs}/{hn} = {100 * hs / max(hn, 1):.1f}% ({per_task(held)})"])
    subprocess.run([sys.executable, "-m", "contextflow.summarize"], cwd=CODE, check=False,
                   stdout=open(LOGS / "summarize.log", "w"), stderr=subprocess.STDOUT)
    subprocess.run([sys.executable, "-m", "contextflow.report"], cwd=CODE, check=False,
                   stdout=open(LOGS / "report.log", "w"), stderr=subprocess.STDOUT)
    if once("main_done"):
        progress("M6 evaluations finished; report regenerated", [f"{REPORT / 'results.md'}", f"{REPORT / 'REPORT.md'}"])
    log(f"main pipeline done (trainings ok: {ok}); tables in {REPORT / 'results.md'}")

    # 5. optional (6.1): strict split, to check the O2 leak; uses the GPUs once the main results are in
    if args.strict:
        st = [Trainer("b0_strict", ["--config", "b0_strict", "--exp_name", "run"], final_dir("b0_strict"), [0, 1, 2, 3]),
              Trainer("cf_b_strict", ["--config", "cf_b_strict", "--exp_name", "run"], final_dir("cf_b_strict"), [4, 5, 6, 7])]

        def strict_side():
            for t in st:
                if t.state == "done":
                    if once(f"{t.tag}_train"):
                        progress(f"optional: {t.tag} training done", [train_summary(t.tag)])
                    pool.submit(model_jobs(t.tag, HELD + TRAIN_TASKS))
            return True

        run_until(st, strict_side)
        strict_side()
        while pool.pending():
            pool.step(args.evals_per_gpu_idle)
            time.sleep(POLL_S)
        for m in ("b0_strict", "cf_b_strict"):
            held = model_jobs(m, HELD)
            if final_dir(m).exists() and once(f"{m}_eval"):
                hs, hn = rate(held)
                progress(f"optional: {m} closed-loop results", [f"held-out {hs}/{hn}: {per_task(held)}",
                                                                f"training tasks: {per_task(model_jobs(m, TRAIN_TASKS))}"])
        for mod in ("summarize", "report"):
            subprocess.run([sys.executable, "-m", f"contextflow.{mod}"], cwd=CODE, check=False,
                           stdout=open(LOGS / f"{mod}.log", "w"), stderr=subprocess.STDOUT)
        log("strict runs done")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
