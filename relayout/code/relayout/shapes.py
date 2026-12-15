"""Prototype: HOPE objects with a randomly scaled shape (relayout v3 candidate: identity cues beyond appearance).

The two-dimensional model shows that randomising appearance only helps a policy transfer to new objects if no other
identity cue can be memorised: with a fixed per-object "shape" feature kept under re-drawing, unseen-task success stays
at 4-5% (toy/runs/shape_*.json). LIBERO's appearance groups permute textures and tint them but keep every object's
shape. Here an object's geometry is scaled per axis in its own frame: the visual mesh's scale attribute, the collision
boxes (position scaled; half-sizes scaled by the stretch of each box axis, exact for axis-aligned boxes and approximate
for the few rotated ones) and the placement sites (bottom / top / horizontal radius). The scaled object is registered
under a new category name ("<object>__<tag>") at run time, so a bddl file can use it like any LIBERO object.

  python -m relayout.shapes probe --object milk --scene 7 --scales 1.0,1.0,1.0 0.8,1.2,1.0 ...
"""

from __future__ import annotations

import os
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np

HOPE = pathlib.Path("/high_perf_store3/users/fuhu/shared/libero/LIBERO/libero/libero/assets/stable_hope_objects")
OUT = pathlib.Path(os.environ.get("RL_ROOT", "/high_perf_store3/users/fuhu/zero-wam/relayout")) / "data" / "shapes" / "assets"


def _floats(s: str) -> np.ndarray:
    return np.array([float(x) for x in s.split()])


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def scaled_xml(obj: str, scale, tag: str) -> pathlib.Path:
    """A copy of the object's XML with its geometry scaled by `scale` = (sx, sy, sz) in the object frame; the asset files
    are linked, not copied. -> path of the new XML."""
    S = np.asarray(scale, float)
    src_dir = HOPE / obj
    dst = OUT / f"{obj}__{tag}"
    dst.mkdir(parents=True, exist_ok=True)
    for f in src_dir.iterdir():
        if f.name.endswith(".xml"):
            continue
        link = dst / f.name
        if not link.exists():
            link.symlink_to(f)
    tree = ET.parse(src_dir / f"{obj}.xml")
    root = tree.getroot()
    for mesh in root.iter("mesh"):
        if "scale" in mesh.attrib:
            mesh.set("scale", _fmt(_floats(mesh.get("scale")) * S))
    for geom in root.iter("geom"):
        if "pos" in geom.attrib:
            geom.set("pos", _fmt(_floats(geom.get("pos")) * S))
        if geom.get("type") == "box" and "size" in geom.attrib:
            h = _floats(geom.get("size"))
            R = _quat_to_mat(_floats(geom.get("quat"))) if "quat" in geom.attrib else np.eye(3)
            stretch = np.linalg.norm(S[:, None] * R, axis=0)  # how much each box axis is stretched by S
            geom.set("size", _fmt(h * stretch))
        elif geom.get("type") in ("cylinder", "capsule", "sphere") and "size" in geom.attrib:
            sz = _floats(geom.get("size"))
            sz[0] *= float(np.sqrt(S[0] * S[1]))
            if len(sz) > 1:
                sz[1] *= S[2]
            geom.set("size", _fmt(sz))
    for site in root.iter("site"):
        if "pos" in site.attrib:
            site.set("pos", _fmt(_floats(site.get("pos")) * S))
    out = dst / f"{obj}.xml"
    tree.write(out)
    return out


def register_scaled(obj: str, scale, tag: str) -> str:
    """Register category "<obj>__<tag>" (an HOPE object with the scaled geometry); returns the category name."""
    from robosuite.models.objects import MujocoXMLObject

    from libero.libero.envs.base_object import OBJECTS_DICT
    from libero.libero.envs.objects import get_object_fn

    cat = f"{obj}__{tag}"
    if cat in OBJECTS_DICT:
        return cat
    base = get_object_fn(obj)
    proto = base()  # to copy its placement rotation
    path = str(scaled_xml(obj, scale, tag))
    rot, axis = proto.rotation, proto.rotation_axis

    class Scaled(MujocoXMLObject):
        def __init__(self, name=cat, obj_name=obj):
            super().__init__(path, name=name, joints=[dict(type="free", damping="0.0005")], obj_type="all",
                             duplicate_collision_geoms=False)
            self.category_name = cat
            self.rotation, self.rotation_axis = rot, axis
            self.object_properties = {"vis_site_names": {}}

    Scaled.__name__ = "Scaled_" + re.sub(r"\W", "_", cat)
    OBJECTS_DICT[cat] = Scaled
    return cat


def probe(obj: str, scene: int, scales: list[tuple[float, float, float]], src_key: str, n_inits: int = 3) -> list[dict]:
    """Replay the scene task's source demonstration with its target replaced by the scaled object (the R9 machinery):
    does the scaled object still end in the basket? Also renders the first frame of each variant to /tmp."""
    import imageio

    from libero.libero import get_libero_path

    from libero_icl import common
    from relayout import gen

    task = common.get_suite("libero_object").get_task(scene)
    src_txt = (pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file).read_text()
    old = re.search(r"\(:obj_of_interest\s+(\w+)_1", src_txt).group(1)
    sources = {s["key"]: s for s in gen.load_sources(task)}
    res = []
    for i, sc in enumerate(scales):
        tag = "s" + "_".join(f"{x:.2f}" for x in sc).replace(".", "p")
        cat = register_scaled(obj, sc, tag)
        txt = src_txt.replace(f"{old}_1 - {old}", f"{obj}_1 - {cat}").replace(f"{old}_1", f"{obj}_1")
        bddl = OUT.parent / f"probe_{cat}_in_{scene}.bddl"
        bddl.write_text(txt)
        from libero.libero.envs import OffScreenRenderEnv

        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        env.seed(0)
        r = gen.run(env, sources[src_key], record=True)
        ok = bool(env.env._eval_predicate(["in", f"{obj}_1", "basket_1_contain_region"]))
        imageio.imwrite(f"/tmp/shape_{cat}.png", np.concatenate([r["top_image"][0], r["wrist_image"][min(60, len(r["wrist_image"]) - 1)]], 1))
        env.close()
        res.append({"scale": sc, "category": cat, "success": bool(r["success"]), "in_basket": ok})
        print(res[-1], flush=True)
    return res


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["probe"])
    p.add_argument("--object", default="milk")
    p.add_argument("--scene", type=int, default=7)
    p.add_argument("--source", default="demo_32")
    p.add_argument("--scales", nargs="+", default=["1,1,1"])
    args = p.parse_args()
    from relayout import gen

    gen._patch_render()
    probe(args.object, args.scene, [tuple(float(x) for x in s.split(",")) for s in args.scales], args.source)


if __name__ == "__main__":
    main()
