"""Where did the demonstrated objects go? Visual correspondence with DINOv2 patch features (for relayout.retarget's
TrackPolicy with locate='dino'; no simulator state is read for control).

The demonstration's grasp point (end-effector position at its first gripper closure) and release point (at its release)
are projected into the demonstration's first top-camera frame with the camera's calibration (robosuite's agentview
transform; the policy images are the renders rotated by 180 degrees and resized to 224). Their DINOv2 ViT-B/14
features (image upsampled to 448, 32x32 patches, bilinearly sampled) are matched against the current first frame
(cosine similarity, restricted to pixels whose back-projection lies in the workspace), the best match is back-projected
to the horizontal plane at the point's height, and the displacement is the difference to the demonstrated point.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

RES_COARSE, RES_FINE = 448, 896  # coarse match for identity, fine match (within REFINE_PX of it) for precision
REFINE_PX = 12
_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
WORKSPACE = {"libero_object": (-0.30, -0.35, 0.25, 0.35), "libero_spatial": (-0.30, -0.20, 0.30, 0.40)}  # x0 y0 x1 y1


class Camera:
    """agentview calibration: world <-> processed (224, rotated) pixel coordinates."""

    def __init__(self, env, size: int = 256):
        from robosuite.utils import camera_utils as cu

        self.M = cu.get_camera_transform_matrix(env.env.sim, "agentview", size, size)
        self.size = size

    def to_pixel(self, p):
        """world (3,) -> processed (row, col) floats."""
        h = self.M @ np.r_[np.asarray(p, float), 1.0]
        x_pix, y_pix = h[0] / h[2], h[1] / h[2]  # raw render: x = column, y = row (robosuite convention)
        s = 224 / self.size
        return y_pix * s, (self.size - 1 - x_pix) * s

    def to_world(self, r, c, z):
        """processed (row, col) + plane height -> world xy."""
        s = 224 / self.size
        y_pix, x_pix = r / s, (self.size - 1) - c / s
        M = self.M
        A = np.array([[M[0, 0] - x_pix * M[2, 0], M[0, 1] - x_pix * M[2, 1]],
                      [M[1, 0] - y_pix * M[2, 0], M[1, 1] - y_pix * M[2, 1]]])
        b = -np.array([(M[0, 2] - x_pix * M[2, 2]) * z + M[0, 3] - x_pix * M[2, 3],
                       (M[1, 2] - y_pix * M[2, 2]) * z + M[1, 3] - y_pix * M[2, 3]])
        return np.linalg.solve(A, b)


class DinoLocator:
    def __init__(self, device: str = "cuda"):
        from libero_icl.dinov2 import load_dinov2

        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = load_dinov2(self.device)

    @torch.no_grad()
    def features(self, image: np.ndarray, res: int) -> torch.Tensor:
        x = torch.as_tensor(np.asarray(image), dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
        x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
        x = ((x - _MEAN) / _STD).to(self.device)
        tok = self.model.forward_features(x)["x_norm_patchtokens"][0]  # (n*n, 768)
        n = res // 14
        f = tok.reshape(n, n, -1).permute(2, 0, 1)[None]  # (1, 768, n, n)
        return F.normalize(f, dim=1)

    def sample(self, fmap: torch.Tensor, r: float, c: float) -> torch.Tensor:
        """Bilinear feature at processed pixel (r, c); fmap covers the 224 image."""
        gy, gx = (r + 0.5) / 224 * 2 - 1, (c + 0.5) / 224 * 2 - 1
        grid = torch.tensor([[[[gx, gy]]]], dtype=fmap.dtype, device=fmap.device)
        v = F.grid_sample(fmap, grid, mode="bilinear", align_corners=False)[0, :, 0, 0]
        return F.normalize(v, dim=0)

    def set_demo(self, key: str, ep, state: np.ndarray, actions: np.ndarray, env) -> None:
        from relayout import gen
        from relayout.retarget import HELD

        self.cam = Camera(env)
        self.suite = HELD[key][0]
        P = np.concatenate([state[:, :3], state[-1:, :3]], 0)
        ph = gen.phases(actions, P)
        self.grasp, self.release = state[ph["tc"], :3].copy(), state[ph["tr"], :3].copy()
        img0 = np.asarray(ep.load("top_image")[0])
        fd = {res: self.features(img0, res) for res in (RES_COARSE, RES_FINE)}
        self.desc = {}
        for name, p in (("grasp", self.grasp), ("release", self.release)):
            r, c = self.cam.to_pixel(p)
            self.desc[name] = ({res: self.sample(f, r, c) for res, f in fd.items()}, (r, c))
        # workspace mask on the 224 grid, per point height
        self.masks = {}
        x0, y0, x1, y1 = WORKSPACE[self.suite]
        rr, cc = np.meshgrid(np.arange(224) + 0.5, np.arange(224) + 0.5, indexing="ij")
        for name, p in (("grasp", self.grasp), ("release", self.release)):
            xy = np.stack([self.cam.to_world(r, c, p[2]) for r, c in zip(rr.ravel()[::4], cc.ravel()[::4])])
            m = np.zeros(224 * 224, dtype=bool)
            m[::4] = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
            m = m.reshape(224, 224)
            # fill the subsampled mask
            from scipy.ndimage import maximum_filter

            self.masks[name] = maximum_filter(m, size=3)

    def _sim(self, desc, fmap):
        sim = torch.einsum("c,chw->hw", desc, fmap[0])[None, None]
        return F.interpolate(sim, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

    def locate(self, fmaps: dict, name: str):
        desc, _ = self.desc[name]
        coarse = np.where(self.masks[name], self._sim(desc[RES_COARSE], fmaps[RES_COARSE]), -np.inf)
        r0, c0 = np.unravel_index(int(np.argmax(coarse)), coarse.shape)
        fine = self._sim(desc[RES_FINE], fmaps[RES_FINE])
        rr, cc = np.ogrid[:224, :224]
        win = (rr - r0) ** 2 + (cc - c0) ** 2 <= REFINE_PX ** 2
        sim = np.where(win & self.masks[name], fine, -np.inf)
        r, c = np.unravel_index(int(np.argmax(sim)), sim.shape)
        p = self.grasp if name == "grasp" else self.release
        xy = self.cam.to_world(r + 0.5, c + 0.5, p[2])
        return xy, float(sim[r, c]), (int(r), int(c))

    def displacements(self, image):
        f = {res: self.features(image, res) for res in (RES_COARSE, RES_FINE)}
        g_xy, g_s, g_rc = self.locate(f, "grasp")
        r_xy, r_s, r_rc = self.locate(f, "release")
        d_t, d_p = g_xy - self.grasp[:2], r_xy - self.release[:2]
        extra = {"match_grasp_rc": list(g_rc), "match_grasp_sim": round(g_s, 4), "match_release_rc": list(r_rc),
                 "match_release_sim": round(r_s, 4)}
        return d_t, d_p, extra
