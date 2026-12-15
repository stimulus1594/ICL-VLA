"""M1: residual domain gap in SigLIP feature space after the pixel translators, and a linear correction for it.

On the render pairs (scripts/m1_render_pairs.py) the pixel difference after translation is ~1-2 levels, but SigLIP is
sensitive to the slight smoothing of the translator output, and even this machine's 'linear' render differs from the
recorded hdf5 frame of the same state in a way a linear probe detects (MuJoCo 3.8.1 vs the original renderer). For each
(source, camera) this script computes pooled SigLIP features of
  u        the unified (translated) input frame
  y        the 'linear' render at 128
  h        the recorded hdf5 frame of the same state (gx pairs only: obs[t-1] = render of states[t])
and fits ridge maps on the training pairs (val == False):
  gx:  h ~ u W + b                       (directly to the recorded hdf5 look)
  mh:  h ~ (u W1 + b1) W2 + b2           (W1: minhao -> render, fitted on minhao pairs; W2: render -> recorded, fitted
                                          on the gx pairs, which cover all four suites)
The ridge strength is chosen on half of the validation pairs of training tasks; the other half and the held-out tasks'
pairs are only for reporting (cosine similarity, and a linear probe trained on half of those pairs that tries to tell
the corrected features from the target features). Writes outputs/models/translators/feat_align.npz and feat_align.json.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from crit import data as D
from crit.siglip import SiglipEncoder
from crit.translate import MODEL_DIR, Unifier


def cosv(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(1)


CACHE = f"{D.CR}/.cache/feat_align_features.npz"


def pair_features():
    """SigLIP features of the unified inputs (U), the renders (Y) and, for gx, the recorded hdf5 frames (H5)."""
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    enc = SiglipEncoder(batch=256)
    uni = Unifier()
    out = {}
    for source, xdir in (("gx", "gx_default"), ("mh", "mh")):
        for cam in ("agent", "wrist"):
            U, Y, H5, V, HT = [], [], [], [], []
            for p in sorted(glob.glob(f"{D.CR}/.cache/pairs/{xdir}/*.npz")):
                task = os.path.basename(p)[:-4]
                z = np.load(p)
                q = np.load(p.replace("/gx_default/", "/gx_linear/")) if source == "gx" else z
                x = z[f"x_{cam}"]
                # pairs store raw renders; the gxllll data are rotated by 180 degrees, which Unifier undoes
                u = uni(x[:, ::-1, ::-1] if source == "gx" else x, "gxllll" if source == "gx" else "minhao", cam)
                U.append(enc(u)[0].astype(np.float32))
                Y.append(enc(q[f"y_{cam}"])[0].astype(np.float32))
                if source == "gx":
                    H5.append(enc(q[f"h5_{cam}"])[0].astype(np.float32))
                V.append(z["val"].astype(bool))
                held = any(D.is_heldout_task(s, task) for s in D.SUITES)
                HT.append(np.full(len(z["val"]), held))
            out[f"{source}_{cam}_U"] = np.concatenate(U)
            out[f"{source}_{cam}_Y"] = np.concatenate(Y)
            out[f"{source}_{cam}_V"] = np.concatenate(V)
            out[f"{source}_{cam}_held"] = np.concatenate(HT)
            if source == "gx":
                out[f"{source}_{cam}_H5"] = np.concatenate(H5)
    np.savez(CACHE, **out)
    return out


def ridge(A, B, lam):
    mu_a, mu_b = A.mean(0), B.mean(0)
    G = (A - mu_a).T @ (A - mu_a)
    W = np.linalg.solve(G + lam * np.eye(G.shape[0]), (A - mu_a).T @ (B - mu_b))
    return W, mu_b - mu_a @ W


def fit(A, B, tr, sel, lams=(0.3, 1.0, 3.0, 1e1, 3e1, 1e2, 1e3)):
    best = None
    for lam in lams:
        W, b = ridge(A[tr], B[tr], lam)
        c = float(cosv(A[sel] @ W + b, B[sel]).mean())
        if best is None or c > best[0]:
            best = (c, lam, W, b)
    return best[1], best[2], best[3]


def probe(A, B, seed=0):
    """AUC of a logistic-regression probe (trained on half of the rows, tested on the other half) separating A from B."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    n = len(A)
    idx = np.random.default_rng(seed).permutation(n)
    h, t = idx[: n // 2], idx[n // 2:]
    X = np.concatenate([A, B])
    y = np.r_[np.ones(n), np.zeros(n)]
    tr, te = np.r_[h, h + n], np.r_[t, t + n]
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
    return float(roc_auc_score(y[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))


def main() -> None:
    F = pair_features()
    res, maps = {}, {}
    W2 = {}
    for cam in ("agent", "wrist"):
        U, Y, H, V, held = (F[f"gx_{cam}_{k}"] for k in ("U", "Y", "H5", "V", "held"))
        tr = np.where(~V)[0]
        va = np.random.default_rng(0).permutation(np.where(V & ~held)[0])
        sel, te = va[: len(va) // 2], va[len(va) // 2:]
        vh = np.where(V & held)[0]
        lam, W, b = fit(U, H, tr, sel)
        lam2, W2w, W2b = fit(Y, H, tr, sel)
        W2[cam] = (W2w, W2b)
        c = U @ W + b
        res[f"gx_{cam}"] = {"n_train": int(len(tr)), "n_val_test": int(len(te)), "n_heldout_tasks": int(len(vh)),
                            "ridge": lam, "ridge_render_to_recorded": lam2,
                            "cos_render_vs_recorded": float(cosv(Y[te], H[te]).mean()),
                            "cos_unified_vs_recorded": float(cosv(U[te], H[te]).mean()),
                            "cos_corrected_vs_recorded": float(cosv(c[te], H[te]).mean()),
                            "heldout_cos_unified_vs_recorded": float(cosv(U[vh], H[vh]).mean()),
                            "heldout_cos_corrected_vs_recorded": float(cosv(c[vh], H[vh]).mean()),
                            "probe_auc_render_vs_recorded": probe(Y[V], H[V]),
                            "probe_auc_unified_vs_recorded": probe(U[V], H[V]),
                            "probe_auc_corrected_vs_recorded": probe(c[V], H[V])}
        maps[f"gx_{cam}_W"], maps[f"gx_{cam}_b"] = W.astype(np.float32), b.astype(np.float32)
        print("gx", cam, json.dumps(res[f"gx_{cam}"]), flush=True)
    for cam in ("agent", "wrist"):
        U, Y, V, held = (F[f"mh_{cam}_{k}"] for k in ("U", "Y", "V", "held"))
        tr = np.where(~V)[0]
        va = np.random.default_rng(0).permutation(np.where(V & ~held)[0])
        sel, te = va[: len(va) // 2], va[len(va) // 2:]
        vh = np.where(V & held)[0]
        lam, W1, b1 = fit(U, Y, tr, sel)
        W2w, W2b = W2[cam]
        W = W1 @ W2w
        b = b1 @ W2w + W2b
        c1 = U @ W1 + b1
        res[f"mh_{cam}"] = {"n_train": int(len(tr)), "n_val_test": int(len(te)), "n_heldout_tasks": int(len(vh)),
                            "ridge": lam,
                            "cos_unified_vs_render": float(cosv(U[te], Y[te]).mean()),
                            "cos_corrected_vs_render": float(cosv(c1[te], Y[te]).mean()),
                            "heldout_cos_unified_vs_render": float(cosv(U[vh], Y[vh]).mean()),
                            "heldout_cos_corrected_vs_render": float(cosv(c1[vh], Y[vh]).mean()),
                            "probe_auc_unified_vs_render": probe(U[V], Y[V]),
                            "probe_auc_corrected_vs_render": probe(c1[V], Y[V])}
        maps[f"mh_{cam}_W"], maps[f"mh_{cam}_b"] = W.astype(np.float32), b.astype(np.float32)
        print("mh", cam, json.dumps(res[f"mh_{cam}"]), flush=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    np.savez(f"{MODEL_DIR}/feat_align.npz", **maps)
    with open(f"{MODEL_DIR}/feat_align.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
