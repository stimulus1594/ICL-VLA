"""M2 check (GOAL.md M2): the ported RD wrapper (psr.rd) against the original ici_vla wrapper (vendor/iv_de9e60b,
verbatim files of de9e60b) on fixed samples, same loaded model. RD environment (env_rd.sh), one GPU.
Also: the state text against the original iv.text.state_to_text, and the prompt string. -> outputs/m2/rd_check.json"""
import json
import os
import sys
import time

import numpy as np

PSR = os.environ["PSR"]
sys.path.insert(0, f"{PSR}/vendor/iv_de9e60b")  # the original package 'iv' (read only copies)

from iv import retriever as ivr  # noqa: E402
from iv import text as ivt  # noqa: E402

from psr import consts as C  # noqa: E402
from psr import encode as PE  # noqa: E402
from psr import frames as F  # noqa: E402
from psr import rd  # noqa: E402


def main():
    stats = rd.load_stats(C.ENC_STATS)
    items = PE.items_of("library")
    pick = list(range(0, len(items), max(1, len(items) // 48)))[:48]
    samples = []
    for i in pick:
        le, f, task, sub = items[i]
        fr = F.frame(le, f)
        st_new, st_old = rd.state_to_text(fr["state"], stats), ivt.state_to_text(fr["state"], stats)
        assert st_new == st_old, (st_new, st_old)
        samples.append({"task": task, "t_sub": sub, "state_text": st_new, "top": fr["top"], "wrist": fr["wrist"]})
    assert rd.conversation("a", "b", "c") == ivr.conversation("a", "b", "c")
    assert rd.INSTRUCTION == ivr.INSTRUCTION
    t0 = time.time()
    new = rd.Encoder(str(C.ENC), device="cuda")
    old = ivr.Encoder(str(C.ENC), device="cuda", model=new.model, processor=None)
    v_new = new.embed(samples, batch_size=16)
    v_old = old.embed(samples, batch_size=16)
    v_new_b64 = new.embed(samples, batch_size=48)
    res = {"num_samples": len(samples), "state_text_equal": True, "conversation_equal": True,
           "max_abs_diff_new_vs_old": float(np.abs(v_new - v_old).max()),
           "bitwise_equal_new_vs_old": bool(np.array_equal(v_new, v_old)),
           "max_abs_diff_batch16_vs_48": float(np.abs(v_new - v_new_b64).max()),
           "min_cos_batch16_vs_48": float((v_new * v_new_b64).sum(1).min()),
           "dim": int(v_new.shape[1]), "norms": [float(np.linalg.norm(v_new, axis=1).min()), float(np.linalg.norm(v_new, axis=1).max())],
           "example_text": rd.text_of(samples[0]["task"], samples[0]["t_sub"], samples[0]["state_text"]),
           "seconds": round(time.time() - t0, 1), "time_utc": time.strftime("%F %T", time.gmtime())}
    os.makedirs(f"{PSR}/outputs/m2", exist_ok=True)
    json.dump(res, open(f"{PSR}/outputs/m2/rd_check.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
