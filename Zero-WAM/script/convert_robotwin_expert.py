"""Convert RoboTwin expert episodes into Zero-WAM's RoboTwin training format.

Output mirrors one task directory of HumanGen ``robotwin_data`` (LeRobot v2.1):

    <out_dir>/data/chunk-000/episode_XXXXXX.parquet     observation.state, action (16-d EE + gripper)
    <out_dir>/videos/chunk-000/<camera>/episode_XXXXXX.mp4
    <out_dir>/latents/chunk-000/<camera>/episode_XXXXXX_0_<T>.pth   Wan2.2 VAE latents + UMT5 text
    <out_dir>/meta/{info.json, episodes.jsonl, episodes_ori.jsonl, tasks.jsonl, episodes_stats.jsonl}

Conventions taken from the released data (checked by ``--verify-released``):
state = EE pose + gripper per arm in RoboTwin's ``endpose`` order, action[t] = state[t+1];
latents from every 4th frame (``frame_ids``), truncated to 1 + 4k frames, each camera
resized to 224x288 and encoded separately, normalized with the VAE latent mean/std,
stored as ``(F*H*W, 48)`` bf16; text embedding = UMT5 last hidden state, zero-padded
to 512 tokens.

Input HDF5 layouts:
  raw   RoboTwin ``collect_data.py`` / ``eval_multi_attempt.py --record_expert`` output
  v1.0  HF ``TianxingChen/RoboTwin2.0`` ``dataset/<task>/demo_clean.zip`` archives

Examples:
  python script/convert_robotwin_expert.py convert \\
      --episodes ep0.hdf5 ep1.hdf5 --out-dir OUT/adjust_bottle-dpt --device cuda
  python script/convert_robotwin_expert.py verify-released \\
      --task-dir data/HumanGen/robotwin_data/adjust_bottle-demo_clean_collect_200-1000 --episode 42
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import h5py
import imageio.v2 as imageio
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CAMERAS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
LAYOUTS = {
    "raw": {
        "frames": {
            CAMERAS[0]: "observation/head_camera/rgb",
            CAMERAS[1]: "observation/left_camera/rgb",
            CAMERAS[2]: "observation/right_camera/rgb",
        },
        "pose": ("endpose/left_endpose", "endpose/right_endpose"),
        "gripper": ("endpose/left_gripper", "endpose/right_gripper"),
        # RoboTwin passes RGB arrays to cv2.imencode, so cv2.imdecode returns RGB.
        "bgr": False,
    },
    "v1.0": {
        "frames": {
            CAMERAS[0]: "vision/cam_head/colors",
            CAMERAS[1]: "vision/cam_left_wrist/colors",
            CAMERAS[2]: "vision/cam_right_wrist/colors",
        },
        "pose": ("state/left_ee_poses", "state/right_ee_poses"),
        "gripper": ("state/left_ee_joint_states", "state/right_ee_joint_states"),
        "bgr": True,  # standard JPEGs
    },
}
FPS = 50
FRAME_STRIDE = 4
LATENT_HW = (224, 288)
TEXT_LEN = 512
STATE_NAMES = [
    "left_x", "left_y", "left_z", "left_q1", "left_q2", "left_q3", "left_q4", "left_gripper",
    "right_x", "right_y", "right_z", "right_q1", "right_q2", "right_q3", "right_q4", "right_gripper",
]
DEFAULT_MODEL = REPO_ROOT / "checkpoints" / "zero-wam-pretrain"
RELEASED_COLLECTION = REPO_ROOT / "data" / "HumanGen" / "robotwin_data"


# ------------------------------------------------------------------ reading episodes


def detect_layout(h5):
    for name, layout in LAYOUTS.items():
        if all(key in h5 for key in layout["frames"].values()):
            return name
    raise ValueError(f"unknown RoboTwin HDF5 layout: top-level keys {list(h5.keys())}")


def decode_jpeg(buffer, bgr):
    image = cv2.imdecode(np.frombuffer(bytes(buffer), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("JPEG decode failed")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if bgr else image


def read_episode(path):
    """frames {camera: uint8 [T,H,W,3] RGB}, state float32 [T,16], instructions (list|None)."""
    with h5py.File(path, "r") as h5:
        layout_name = detect_layout(h5)
        layout = LAYOUTS[layout_name]
        frames = {
            camera: np.stack([decode_jpeg(b, layout["bgr"]) for b in h5[key][:]])
            for camera, key in layout["frames"].items()
        }
        pose = [np.asarray(h5[key][:], np.float32).reshape(len(h5[key]), -1) for key in layout["pose"]]
        grip = [np.asarray(h5[key][:], np.float32).reshape(-1, 1) for key in layout["gripper"]]
        instructions = None
        if "instructions" in h5:
            raw = h5["instructions"][()]
            instructions = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
    state = np.concatenate([pose[0], grip[0], pose[1], grip[1]], axis=1)
    if state.shape[1] != 16:
        raise ValueError(f"expected a 16-d state, got {state.shape}")
    lengths = {len(state)} | {len(v) for v in frames.values()}
    if len(lengths) != 1:
        raise ValueError(f"inconsistent episode lengths {lengths} in {path}")
    return {"frames": frames, "state": state, "instructions": instructions, "layout": layout_name}


def actions_from_state(state):
    """Released convention: action[t] = state[t+1]; the last action repeats the last state."""
    return np.concatenate([state[1:], state[-1:]], axis=0)


def latent_frame_ids(num_frames, stride=FRAME_STRIDE):
    """Every ``stride``-th frame, truncated to 1 + 4k samples (Wan VAE causal grouping)."""
    ids = list(range(0, num_frames, stride))
    keep = 1 + 4 * ((len(ids) - 1) // 4)
    return ids[:keep]


# ------------------------------------------------------------------ models


class Encoders:
    """Wan2.2 VAE and UMT5 text encoder from a Zero-WAM model root (loaded lazily)."""

    def __init__(self, model_root=DEFAULT_MODEL, device="cpu"):
        self.model_root = Path(model_root)
        self.device = torch.device(device)
        # bf16 on GPU like the policy server; fp32 on CPU (bf16 conv3d is slow there).
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self._vae = self._tokenizer = self._text_encoder = None
        self._text_cache = {}

    @property
    def vae(self):
        if self._vae is None:
            from wan_va.modules.utils import load_vae
            self._vae = load_vae(str(self.model_root / "vae"), self.dtype, self.device).eval()
        return self._vae

    @torch.no_grad()
    def encode_video(self, frames, height=LATENT_HW[0], width=LATENT_HW[1]):
        """uint8 [N,H,W,3] RGB, N = 1 + 4k -> normalized latent (48, F, h, w) float32 on CPU.

        Same preprocessing as wan_va_server._encode_obs; encoded as the first frame
        followed by 4-frame chunks through WanVAEStreamingWrapper (diffusers' order).
        """
        from wan_va.modules.utils import WanVAEStreamingWrapper
        if (len(frames) - 1) % 4:
            raise ValueError(f"need 1 + 4k frames, got {len(frames)}")
        video = torch.from_numpy(np.ascontiguousarray(frames)).float().permute(3, 0, 1, 2)
        video = F.interpolate(video, size=(height, width), mode="bilinear", align_corners=False)
        video = (video / 255.0 * 2.0 - 1.0).unsqueeze(0).to(self.device, self.dtype)
        stream = WanVAEStreamingWrapper(self.vae)
        stream.clear_cache()
        chunks = [stream.encode_chunk(video[:, :, :1])]
        for start in range(1, video.shape[2], 4):
            chunks.append(stream.encode_chunk(video[:, :, start:start + 4]))
        stream.clear_cache()
        mu = torch.chunk(torch.cat(chunks, dim=2), 2, dim=1)[0].float()
        mean = torch.tensor(self.vae.config.latents_mean, device=mu.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.vae.config.latents_std, device=mu.device).view(1, -1, 1, 1, 1)
        return ((mu - mean) / std)[0].cpu()

    @torch.no_grad()
    def encode_text(self, text):
        """UMT5 embedding (512, 4096) bf16, zero-padded after the prompt tokens."""
        if text in self._text_cache:
            return self._text_cache[text]
        if self._text_encoder is None:
            from wan_va.modules.utils import load_text_encoder, load_tokenizer
            self._tokenizer = load_tokenizer(str(self.model_root / "tokenizer"))
            self._text_encoder = load_text_encoder(
                str(self.model_root / "text_encoder"), self.dtype, self.device).eval()
        inputs = self._tokenizer([text], padding="max_length", max_length=TEXT_LEN, truncation=True,
                                 add_special_tokens=True, return_attention_mask=True,
                                 return_tensors="pt")
        mask = inputs.attention_mask.to(self.device)
        hidden = self._text_encoder(inputs.input_ids.to(self.device), mask).last_hidden_state[0]
        length = int(mask.sum())
        emb = torch.zeros(TEXT_LEN, hidden.shape[-1], dtype=torch.bfloat16)
        emb[:length] = hidden[:length].to(torch.bfloat16).cpu()
        self._text_cache[text] = emb
        return emb


def latent_record(latent, frame_ids, num_frames, instruction, text_emb=None):
    """The .pth payload in the released robotwin_data layout.

    Only the head camera file carries ``local_instruction_emb``; the loader reads the
    text embedding from the first camera key.
    """
    channels, f, h, w = latent.shape
    record = {
        "latent": latent.permute(1, 2, 3, 0).reshape(f * h * w, channels).to(torch.bfloat16),
        "latent_num_frames": f,
        "latent_height": h,
        "latent_width": w,
        "video_num_frames": len(frame_ids),
        "video_height": LATENT_HW[0],
        "video_width": LATENT_HW[1],
        "task": instruction,
        "local_instruction": instruction,
        "text": instruction,
        "frame_ids": list(frame_ids),
        "start_frame": 0,
        "end_frame": num_frames,
        "fps": FPS / FRAME_STRIDE,
        "ori_fps": FPS,
    }
    if text_emb is not None:
        record["local_instruction_emb"] = text_emb
    return record


# ------------------------------------------------------------------ writing a task directory


def _parquet_table(state, action, episode_index, global_start, task_index):
    n = len(state)
    hf_features = {
        "observation.state": {"feature": {"dtype": "float32", "_type": "Value"}, "length": 16, "_type": "Sequence"},
        "action": {"feature": {"dtype": "float32", "_type": "Value"}, "length": 16, "_type": "Sequence"},
        "timestamp": {"dtype": "float32", "_type": "Value"},
        "frame_index": {"dtype": "int64", "_type": "Value"},
        "episode_index": {"dtype": "int64", "_type": "Value"},
        "index": {"dtype": "int64", "_type": "Value"},
        "task_index": {"dtype": "int64", "_type": "Value"},
    }
    vec = pa.list_(pa.float32(), 16)
    schema = pa.schema(
        [("observation.state", vec), ("action", vec), ("timestamp", pa.float32()),
         ("frame_index", pa.int64()), ("episode_index", pa.int64()), ("index", pa.int64()),
         ("task_index", pa.int64())],
        metadata={"huggingface": json.dumps({"info": {"features": hf_features}})},
    )
    return pa.table({
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(state.reshape(-1), pa.float32()), 16),
        "action": pa.FixedSizeListArray.from_arrays(pa.array(action.reshape(-1), pa.float32()), 16),
        "timestamp": pa.array(np.arange(n, dtype=np.float32) / FPS, pa.float32()),
        "frame_index": pa.array(np.arange(n), pa.int64()),
        "episode_index": pa.array(np.full(n, episode_index), pa.int64()),
        "index": pa.array(np.arange(global_start, global_start + n), pa.int64()),
        "task_index": pa.array(np.full(n, task_index), pa.int64()),
    }, schema=schema)


def _stats(values):
    values = np.asarray(values, np.float64)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": values.mean(axis=0).tolist(),
        "std": values.std(axis=0).tolist(),
    }


def episode_stats(state, action, frames, episode_index, global_start, task_index):
    n = len(state)
    stats = {}
    for key, values in (("observation.state", state), ("action", action)):
        stats[key] = {**_stats(values), "count": [n]}
    sample = np.linspace(0, n - 1, min(n, 100)).round().astype(int)
    for camera, video in frames.items():
        # per-channel stats in [0, 1] with LeRobot's (3, 1, 1) shape, on a pixel subsample
        pixels = video[sample, ::4, ::4].reshape(-1, 3).astype(np.float32) / 255.0
        stats[camera] = {
            name: [[[float(v)]] for v in fn(pixels, axis=0)]
            for name, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std))
        }
        stats[camera]["count"] = [len(sample)]
    scalars = {
        "timestamp": np.arange(n) / FPS,
        "frame_index": np.arange(n),
        "episode_index": np.full(n, episode_index),
        "index": np.arange(global_start, global_start + n),
        "task_index": np.full(n, task_index),
    }
    for key, values in scalars.items():
        stats[key] = {**_stats(np.asarray(values).reshape(-1, 1)), "count": [n]}
    return stats


def info_json(num_episodes, total_frames, num_tasks, frame_shape, codec="h264"):
    h, w = frame_shape
    features = {
        "observation.state": {"dtype": "float32", "shape": [16], "names": [STATE_NAMES]},
        "action": {"dtype": "float32", "shape": [16], "names": [STATE_NAMES]},
    }
    for camera in CAMERAS:
        features[camera] = {
            "dtype": "video", "shape": [3, h, w], "names": ["channels", "height", "width"],
            "info": {"video.height": h, "video.width": w, "video.codec": codec,
                     "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "video.fps": FPS,
                     "video.channels": 3, "has_audio": False},
        }
    for key, dtype in (("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"),
                       ("index", "int64"), ("task_index", "int64")):
        features[key] = {"dtype": dtype, "shape": [1], "names": None}
    return {
        "codebase_version": "v2.1", "robot_type": "aloha", "total_episodes": num_episodes,
        "total_frames": total_frames, "total_tasks": num_tasks, "total_videos": 3 * num_episodes,
        "total_chunks": 1, "chunks_size": 1000, "fps": FPS, "splits": {"train": f"0:{num_episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def write_video(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(path, fps=FPS, codec="libx264", quality=8, macro_block_size=1,
                                ffmpeg_log_level="error")
    for frame in frames:
        writer.append_data(frame)
    writer.close()


def _instruction_from_attempt_tree(path):
    """Instruction saved by eval_multi_attempt for an expert at <task>/seed_<s>/expert/data/."""
    meta = Path(path).resolve().parents[2] / "attempt_0" / "meta.json"
    if meta.is_file():
        return json.loads(meta.read_text(encoding="utf-8")).get("instruction")
    return None


def convert_task(episodes, out_dir, encoders, instructions=None, collection_stats=None):
    """Write ``episodes`` (list of HDF5 paths) as one LeRobot task directory.

    The instruction of episode i is ``instructions[i]`` if given, else the first one
    stored in the HDF5 (v1.0 layout), else the one eval_multi_attempt recorded for
    that scene.
    """
    out_dir = Path(out_dir)
    tmp = out_dir.with_name(out_dir.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "meta").mkdir(parents=True)
    tasks, episodes_meta, stats_lines, total, frame_shape = {}, [], [], 0, None
    sources = []  # episode index -> input HDF5, to pair targets with attempts on the same seed
    for index, path in enumerate(episodes):
        ep = read_episode(path)
        instruction = ((instructions[index] if instructions else None)
                       or (ep["instructions"] or [None])[0]
                       or _instruction_from_attempt_tree(path))
        if not instruction:
            raise ValueError(f"no instruction for {path}")
        task_index = tasks.setdefault(instruction, len(tasks))
        state = ep["state"]
        action = actions_from_state(state)
        n = len(state)
        frame_shape = frame_shape or ep["frames"][CAMERAS[0]].shape[1:3]
        pq.write_table(_parquet_table(state, action, index, total, task_index),
                       _mkparent(tmp / f"data/chunk-000/episode_{index:06d}.parquet"))
        ids = latent_frame_ids(n)
        text_emb = encoders.encode_text(instruction)
        for camera, video in ep["frames"].items():
            write_video(tmp / f"videos/chunk-000/{camera}/episode_{index:06d}.mp4", video)
            latent = encoders.encode_video(video[ids])
            record = latent_record(latent, ids, n, instruction,
                                   text_emb if camera == CAMERAS[0] else None)
            torch.save(record, _mkparent(tmp / f"latents/chunk-000/{camera}/episode_{index:06d}_0_{n}.pth"))
        entry = {"episode_index": index, "tasks": [instruction], "length": n}
        episodes_meta.append(entry)
        sources.append({"episode_index": index, "source": str(Path(path).resolve())})
        stats_lines.append({"episode_index": index,
                            "stats": episode_stats(state, action, ep["frames"], index, total, task_index)})
        total += n
        print(f"[convert] {path} -> episode {index}: {n} frames, {len(ids)} latent-source frames",
              flush=True)

    def write_jsonl(name, rows):
        with (tmp / "meta" / name).open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    write_jsonl("episodes_ori.jsonl", episodes_meta)
    write_jsonl("episodes.jsonl", [
        dict(e, action_config=[{"start_frame": 0, "end_frame": e["length"], "action_text": e["tasks"][0]}])
        for e in episodes_meta
    ])
    write_jsonl("tasks.jsonl", [{"task_index": i, "task": t} for t, i in tasks.items()])
    write_jsonl("episodes_stats.jsonl", stats_lines)
    write_jsonl("sources.jsonl", sources)
    with (tmp / "meta" / "info.json").open("w", encoding="utf-8") as handle:
        json.dump(info_json(len(episodes_meta), total, len(tasks), frame_shape), handle, indent=4)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)
    if collection_stats is not None:
        meta = out_dir.parent / "meta"
        meta.mkdir(exist_ok=True)
        if not (meta / "action_stats.json").exists():
            shutil.copy(collection_stats, meta / "action_stats.json")
    return out_dir


def _mkparent(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ------------------------------------------------------------------ verification


def _similarity(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return {
        "cosine": round(float(torch.nn.functional.cosine_similarity(a, b, dim=0)), 6),
        "rel_l2": round(float((a - b).norm() / b.norm()), 6),
        "max_abs": round(float((a - b).abs().max()), 4),
    }


def verify_released(task_dir, episode, encoders, cameras=CAMERAS):
    """Re-encode a released episode from its mp4 and compare with the released latent/text."""
    task_dir = Path(task_dir)
    report, head_ref = {}, None
    for camera in cameras:
        latent_files = sorted((task_dir / f"latents/chunk-000/{camera}").glob(f"episode_{episode:06d}_*.pth"))
        if not latent_files:
            raise FileNotFoundError(f"no released latent for episode {episode} / {camera}")
        ref = torch.load(latent_files[0], map_location="cpu", weights_only=False)
        head_ref = head_ref or (ref if "local_instruction_emb" in ref else None)
        frames = np.stack(imageio.mimread(task_dir / f"videos/chunk-000/{camera}/episode_{episode:06d}.mp4",
                                          memtest=False))
        ids = latent_frame_ids(int(ref["end_frame"]) - int(ref["start_frame"]))
        ids = [i + int(ref["start_frame"]) for i in ids]
        if ids != list(ref["frame_ids"]):
            raise AssertionError(f"frame_ids rule mismatch: {ids[:5]}... vs {list(ref['frame_ids'])[:5]}...")
        ours = latent_record(encoders.encode_video(frames[ids]), ids, len(frames), ref["local_instruction"])
        for key in ("latent_num_frames", "latent_height", "latent_width", "video_num_frames"):
            if ours[key] != ref[key]:
                raise AssertionError(f"{camera} {key}: {ours[key]} vs {ref[key]}")
        report[camera] = _similarity(ours["latent"], ref["latent"])
        print(f"[verify] {camera}: {report[camera]}", flush=True)
    if head_ref is None:
        raise KeyError("no released latent file carries local_instruction_emb")
    text = encoders.encode_text(head_ref["local_instruction"])
    stored = head_ref["local_instruction_emb"]
    n = int((stored.float().abs().sum(-1) > 0).sum())
    report["text"] = dict(_similarity(text[:n], stored[:n]),
                          tokens=n, padding_zero=bool((text[n:] == 0).all()))
    print(f"[verify] text: {report['text']}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    conv = sub.add_parser("convert", help="RoboTwin HDF5 episodes -> one LeRobot task directory")
    conv.add_argument("--episodes", nargs="+", required=True)
    conv.add_argument("--out-dir", required=True)
    conv.add_argument("--instructions", default=None,
                      help="JSON list (or file) with one instruction per episode")
    conv.add_argument("--collection-stats", default=str(RELEASED_COLLECTION / "meta" / "action_stats.json"),
                      help="copied to <out-dir>/../meta/action_stats.json if missing")
    ver = sub.add_parser("verify-released", help="re-encode a released episode and compare")
    ver.add_argument("--task-dir", required=True)
    ver.add_argument("--episode", type=int, required=True)
    for p in (conv, ver):
        p.add_argument("--model-root", default=str(DEFAULT_MODEL))
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--threads", type=int, default=32, help="CPU threads when --device cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    encoders = Encoders(args.model_root, args.device)
    if args.cmd == "verify-released":
        verify_released(args.task_dir, args.episode, encoders)
        return
    instructions = None
    if args.instructions:
        source = Path(args.instructions)
        instructions = json.loads(source.read_text() if source.is_file() else args.instructions)
    out = convert_task(args.episodes, args.out_dir, encoders, instructions, args.collection_stats)
    print(f"[convert] wrote {out}")


if __name__ == "__main__":
    main()
