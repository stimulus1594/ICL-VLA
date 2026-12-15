---
license: cc-by-4.0
pretty_name: LIBERO-Ego
task_categories:
- robotics
tags:
- egocentric
- human-demonstrations
- imitation-learning
- virtual-reality
- hand-tracking
- LIBERO
- simulation
size_categories:
- 1K<n<10K
---

# LIBERO-Ego

2,000 egocentric human demonstrations, 50 for each of the 40 tasks of LIBERO-Spatial, -Object, -Goal and -Long,
recorded in virtual reality inside LIBERO's original scenes: a person in a Quest 3 headset performs each task with
bare, tracked hands, and the simulator provides appearance and physics (753,321 frames at 62.5 Hz). Every
demonstration is released only if LIBERO's robot completes the task when it replays the demonstration from its
recorded initial state through one fixed 6-DoF hand-to-gripper mapping.

Code (loading, the evaluation protocol and the VR collection system): https://github.com/LIBERO-EGO/LIBERO-Ego.
Project page: https://libero-ego.github.io.

## This release

This first release gives, for every demonstration, the first-person video, the head camera of every frame and the
tracked hands. A later release adds the simulator state of every frame and the scene model, from which a
demonstration can be rendered from any camera or replayed by LIBERO's robot, together with the headset's raw tracking.

## Contents

```
demos/<suite>/task<NN>/demo_<KK>.hdf5   hands and camera, one row per frame
demos/<suite>/task<NN>/demo_<KK>.mp4    the first-person video, one image per row
calibration/<suite>/task<NN>.json       per-task calibration used by the evaluation protocol
manifest.jsonl                          one line per demo: files, suite, task, language, bddl, n_frames, duration_s, fps
tasks.json                              the 40 tasks: suite, task id, instruction, bddl file
```

`<suite>` is LIBERO's name: `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` (LIBERO-Long).

```bash
pip install huggingface_hub
hf download libero-ego/LIBERO-Ego --repo-type dataset --local-dir data/LIBERO-Ego
# or, from the code repository: python scripts/download_data.py [--suites libero_object] [--tasks libero_goal_task03]
```

## Demonstration format

Each demonstration is one HDF5 file and one video with the same number of frames, at 62.5 Hz. Row `i` of every array
belongs to image `i` of the video. Poses are in LIBERO's world frame (metres); quaternions are (w, x, y, z).

| key | content |
|---|---|
| attrs | `suite`, `task_id`, `language`, `bddl` (relative to LIBERO's `bddl_files`), `fps`, `n_frames`, `duration` (s), `acting_hand` (`left` in LIBERO-Goal tasks 0 and 9, `right` otherwise), `video` (the file name of the video), `image_size` (640, 480) |
| `camera_K` | `(3, 3)` intrinsics of the head camera (vertical field of view 75 degrees) |
| `frames/t` | `(T,)` time from the first frame (s) |
| `frames/camera_c2w` | `(T, 4, 4)` head-camera pose, camera-to-world, OpenCV convention (x right, y down, z forward) |
| `frames/hand_pos`, `frames/hand_quat` | `(T, 2, 25, 3)`, `(T, 2, 25, 4)` the 25 WebXR joints of the left and right hand: the wrist, then four joints of the thumb and five of each finger, from the base to the tip |
| `frames/hand_valid` | `(T, 2)` whether each hand was tracked |
| `frames/hand_radius` | `(T, 2, 25)` joint radii (m) |

The video (H.264, 640 x 480) is rendered in LIBERO's scene from the head camera. It shows the operator's hand as MANO,
fitted to the tracked joints, with an arm that continues the wrist. Where the tracked hand passes into an object, the
drawn fingers stop at its surface, and while a drawer is pulled the drawn hand stays on its handle; this changes only
the image, and `hand_pos` keeps the tracked joints.

```python
import h5py, imageio, numpy as np
with h5py.File("data/LIBERO-Ego/demos/libero_object/task00/demo_00.hdf5") as f:
    print(f.attrs["language"], f.attrs["acting_hand"])
    K, c2w = f["camera_K"][()], f["frames/camera_c2w"][()]
    hands = f["frames/hand_pos"][()]                                     # (T, 2, 25, 3)
video = imageio.get_reader("data/LIBERO-Ego/demos/libero_object/task00/demo_00.mp4", "ffmpeg")
i, side = len(hands) // 2, 1                                             # a frame, the right hand
image = video.get_data(i)                                                # (480, 640, 3) uint8
p = (hands[i, side] - c2w[i, :3, 3]) @ c2w[i, :3, :3]                    # joints in the camera frame
uv = p[:, :2] / p[:, 2:] * np.diag(K)[:2] + K[:2, 2]                     # their pixels in image
```

## Calibration

`calibration/<suite>/task<NN>.json` is computed from the task's 50 demonstrations: `mean_c2w`, the mean head-camera
pose (4 x 4 camera-to-world, OpenCV convention), which is the test camera of the evaluation protocol; `ref_c2w`, the
mean first-frame head-camera pose, the policy's reference frame; `start_pinch` and `start_rot`, the mean start point
of the pinch and the gripper orientation there, from which the robot starts; `closing_axis` and `six_dof`, used by the
hand-to-gripper mapping.

## Evaluation

The benchmark trains one policy for all 40 tasks and evaluates it in closed loop on LIBERO's unmodified robot, tasks,
50 official initial states per task and success predicates, with no simulator state at test time. The protocol and a
harness for any policy are in the code repository (`libero_ego/protocol.py`, `scripts/evaluate.py`).

## License and citation

CC BY 4.0. The tasks, scenes and assets are LIBERO's (MIT).

```bibtex
@misc{liberoego2026,
  title  = {{LIBERO-Ego}: A Benchmark for Robot Learning from In-Scene Egocentric Human Demonstrations},
  author = {Anonymous},
  year   = {2026}
}
```
