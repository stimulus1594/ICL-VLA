import sys, json, pathlib
sys.path.insert(0, "/high_perf_store3/users/fuhu/zero-wam/video_icl/scripts_A")
import trainlog, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
V = pathlib.Path("/high_perf_store3/users/fuhu/zero-wam/video_icl")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
out = {}
for c in ("vid_a_robot", "vid_b_robot"):
    rows = trainlog.parse(V / "logs" / c / "s42" / "train.log")
    ax[0].plot([r["step"] for r in rows], [r["loss"] for r in rows], label=c)
    t = [r for r in rows if r["step"] >= 50]
    ax[1].plot([r["step"] for r in t], [r["step_time"] for r in t], label=c)
    out[c] = {"curve": [(r["step"], r["loss"]) for r in rows[::20]]}
ax[0].set_yscale("log"); ax[0].set_xlabel("step"); ax[0].set_ylabel("loss"); ax[0].legend()
ax[1].set_xlabel("step"); ax[1].set_ylabel("s/step"); ax[1].legend()
plt.tight_layout(); plt.savefig(V / "outputs/report/train_curves_C.png", dpi=110)
json.dump(out, open(V / "outputs/report/train_curves_C.json", "w"))
