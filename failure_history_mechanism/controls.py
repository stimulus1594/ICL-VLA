"""Array helpers for the three goals. No checkpoint import or GPU allocation."""
import hashlib
import math
import numpy as np

from plan import require


def direction_gain(empty, minus, plus, angle=37, epsilon=1e-6):
    """Inputs are the first five pre-rotation XY commands, each shaped [5,2]."""
    vectors = []
    for x in (empty, minus, plus):
        a = np.asarray(x, dtype=np.float64)
        require(a.shape == (5, 2) and np.isfinite(a).all(), "invalid XY commands")
        vectors.append(a.sum(axis=0))
    norms = [float(np.linalg.norm(v)) for v in vectors]
    if min(norms) < epsilon:
        return 0.0, True
    e, u, v = [x/d for x, d in zip(vectors, norms)]
    delta = u-v
    value = (e[0]*delta[1]-e[1]*delta[0]) / (2*math.sin(math.radians(angle)))
    return float(value), False


def counter_command(commands, degrees):
    """Keep the neutral motion fixed. R(degrees) times U_new equals U_neutral."""
    a = np.array(commands, dtype=np.float64, copy=True)
    require(a.shape == (25, 7) and np.isfinite(a).all(), "expected 25 pre-rotation commands")
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    rot = np.array([[c, -s], [s, c]])
    base = a[:, :2].copy()
    a[:, :2] = base @ rot
    require(np.allclose(a[:, :2] @ rot.T, base, atol=1e-12, rtol=0), "rotation did not cancel")
    return a


def tensor_hash(x):
    a = np.ascontiguousarray(x)
    return hashlib.sha256(str((a.shape, str(a.dtype))).encode() + a.tobytes()).hexdigest()


def context_hash(history):
    h = hashlib.sha256()
    for key, shape in (("top", (25,224,224,3)), ("wrist", (25,224,224,3)),
                       ("state", (25,8)), ("actions", (25,7))):
        a = np.asarray(history[key])
        require(a.shape == shape and np.isfinite(a).all(), "check "+key)
        h.update(tensor_hash(a).encode())
    return h.hexdigest()


def bands(depth):
    require(depth >= 3, "not enough layers")
    return ((0, depth//3), (depth//3, 2*depth//3), (2*depth//3, depth))


def transplant(recipient, donor, start, end):
    """Return a fresh ((keys,values),mask). K and V both use [layer,batch,token,head,dim]."""
    (k, v), mask = recipient
    (kd, vd), md = donor
    require(mask.shape == (1,128) and np.asarray(mask).all()
            and np.array_equal(np.asarray(mask), np.asarray(md)), "full histories only")
    require(0 <= start <= end <= k.shape[0] == v.shape[0], "layer range")
    def swap(x, y):
        require(x.shape == y.shape and x.dtype == y.dtype and x.ndim == 5
                and x.shape[1:3] == (1,128), "check cache axes/dtype")
        if isinstance(x, np.ndarray):
            out = x.copy()
            out[start:end] = y[start:end]
            return out
        return x.at[start:end].set(y[start:end])
    return ((swap(k, kd), swap(v, vd)), mask)
