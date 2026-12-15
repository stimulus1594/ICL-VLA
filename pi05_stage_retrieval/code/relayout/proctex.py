"""Procedural random texture maps for identity groups (v8, PROGRESS.md 2026-12-04).

The texture bank of relayout.gen_same holds the texture maps of 11 HOPE objects, so a policy trained on bank-textured
groups only ever matches looks from that bank. The offline pair fit (relayout.pairfit) shows that the policies with
identity groups find the target in the training swap pairs, including targets in the held-out targets' textures, but
reach for the old spot after a swap on the held-out tasks, where the target has its natural mesh and texture. A texture
drawn anew for every object of every group (the two-dimensional model's per-pair re-drawn features) leaves the
demonstration as the only source of the target's look in those pairs and no bank to memorise.

texture(seed) is a size x size RGB map: 2-4 colours (random hue, saturation 0.35-1, value 0.35-1) assigned by quantiles
of a smooth random field (a 3-8 cell grid, bicubic upsampling), with sinusoidal stripes at a random angle and frequency
added to the field with probability 0.5, and a little pixel noise. The same seed gives the same map.
"""

from __future__ import annotations

import colorsys

import numpy as np

SIZE = 1024


def texture(seed: int, size: int = SIZE) -> np.ndarray:
    from PIL import Image

    rng = np.random.default_rng(seed)
    k = int(rng.integers(2, 5))
    hues = (rng.random() + np.arange(k) / k + rng.uniform(-0.08, 0.08, size=k)) % 1.0  # spread hues apart
    cols = np.array([colorsys.hsv_to_rgb(h, rng.uniform(0.35, 1.0), rng.uniform(0.35, 1.0)) for h in hues])
    g = int(rng.integers(3, 9))
    grid = (rng.random((g, g)) * 255).astype(np.uint8)
    field = np.asarray(Image.fromarray(grid).resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
    if rng.random() < 0.5:
        th, f, ph = rng.uniform(0, np.pi), rng.uniform(4, 24), rng.uniform(0, 2 * np.pi)
        y, x = np.mgrid[0:size, 0:size] / size
        field = field + rng.uniform(0.2, 0.6) * np.sin(2 * np.pi * f * (x * np.cos(th) + y * np.sin(th)) + ph)
    levels = np.quantile(field, np.linspace(0, 1, k + 1)[1:-1])
    img = cols[np.digitize(field, levels)]
    img = img + rng.normal(0, 0.02, size=img.shape)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def write(seed: int, path) -> None:
    from PIL import Image

    Image.fromarray(texture(seed)).save(path)
