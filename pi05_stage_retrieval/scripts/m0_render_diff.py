"""M0: localize the GPU 6 render drift. Renders libero_spatial task 0 init 0 (after 10 settle steps) and saves the two
224 images to outputs/m0/render_diff/<tag>.npz; with --compare, pixel-level differences between the saved tags."""
import argparse, json, os, sys
import numpy as np
PSR = os.environ["PSR"]
OUT = f"{PSR}/outputs/m0/render_diff"


def render(tag):
    from libero_icl import common
    suite = common.get_suite("libero_spatial")
    task = suite.get_task(0)
    env = common.make_env(task, common.LIBERO_ENV_RESOLUTION, seed=7)
    env.reset()
    obs = env.set_init_state(suite.get_task_init_states(0)[0])
    for _ in range(common.NUM_STEPS_WAIT):
        obs, _, _, _ = env.step(common.DUMMY_ACTION)
    image, wrist = common.obs_to_images(obs)
    st = np.asarray(env.env.sim.get_state().flatten())
    env.close()
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/{tag}.npz", top=image, wrist=wrist, sim=st)
    print(tag, int(image.astype(np.int64).sum()), int(wrist.astype(np.int64).sum()))


def compare(tags):
    ref = np.load(f"{OUT}/{tags[0]}.npz")
    res = {}
    for t in tags[1:]:
        x = np.load(f"{OUT}/{t}.npz")
        r = {"sim_state_max_abs_diff": float(np.abs(x["sim"] - ref["sim"]).max())}
        for k in ("top", "wrist"):
            d = np.abs(x[k].astype(int) - ref[k].astype(int))
            px = (d.max(axis=-1) > 0)
            ys, xs = np.nonzero(px)
            r[k] = {"diff_pixels": int(px.sum()), "max_abs": int(d.max()), "mean_abs_over_diff": float(d[px].mean()) if px.any() else 0.0,
                    "bbox": [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())] if px.any() else None}
        res[t] = r
        print(tags[0], "vs", t, json.dumps(r))
    json.dump(res, open(f"{OUT}/compare_{tags[0]}.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--tag"); p.add_argument("--compare", nargs="*")
    a = p.parse_args()
    if a.compare:
        compare(a.compare)
    else:
        render(a.tag)
