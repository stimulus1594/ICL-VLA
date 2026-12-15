"""Re-run the ContextFlow-pi0.5 LIBERO evaluation with the training data's texture colours.

MuJoCo 3.8.1 (our eval env) reads the colorspace of PNG textures: files that carry an sRGB chunk (the LIBERO floor
tile, the salad-dressing bottle, several metal parts) are rendered as sRGB and come out darker. The LeRobot LIBERO
training data was rendered by an older MuJoCo that treated every texture as linear, so LIBERO-Object frames in our
eval are darker than in training (floor RGB about 130/117/105 vs 180/172/162). This wrapper adds
colorspace="linear" to every file texture when robosuite compiles the scene, which reproduces the training frames, and
then runs contextflow_pi05's eval script unchanged (read-only import). Results go to --out_dir, never into
contextflow_pi05/.

Usage (same arguments as libero_icl.eval_libero):
  source contextflow_pi05/env.sh
  PYTHONPATH=$PYTHONPATH:$ZW_ROOT/embodied_icl python -m eicl.cf_colorspace_eval --policy contextflow --config b0 \
      --checkpoint .../b0/run/29999 --suite libero_object --task_ids 5,7 --num_trials 50 --out_dir ...
"""

from __future__ import annotations

import os
import re
import sys


def patch_texture_colorspace() -> None:
    import robosuite.utils.binding_utils as bu

    orig = bu.MjSim.from_xml_string.__func__

    def from_xml_string(cls, xml):
        xml = re.sub(r"<texture(?![^>]*colorspace)([^>]*\sfile=)", r'<texture colorspace="linear"\1', xml)
        return orig(cls, xml)

    bu.MjSim.from_xml_string = classmethod(from_xml_string)


def main() -> None:
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.18")
    patch_texture_colorspace()
    from libero_icl import eval_libero

    eval_libero.main()


if __name__ == "__main__":
    sys.argv[0] = "cf_colorspace_eval"
    main()
