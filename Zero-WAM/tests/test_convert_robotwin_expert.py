import importlib.util
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from einops import rearrange

SCRIPT = Path(__file__).parents[1] / "script" / "convert_robotwin_expert.py"
SPEC = importlib.util.spec_from_file_location("convert_robotwin_expert", SCRIPT)
CONV = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONV)
RELEASED = (Path(__file__).parents[1] / "data/HumanGen/robotwin_data"
            / "adjust_bottle-demo_clean_collect_200-1000")


def _jpeg(rgb, standard):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if standard else rgb
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tobytes()


def _write_episode(path, layout, n=9):
    colors = np.zeros((n, 24, 32, 3), np.uint8)
    colors[..., 0] = 200  # strongly red scene: a channel swap is easy to detect
    colors[..., 2] = 20
    state = np.arange(n * 16, dtype=np.float32).reshape(n, 16) / 100.0
    keys = CONV.LAYOUTS[layout]
    with h5py.File(path, "w") as h5:
        for key in keys["frames"].values():
            blobs = [_jpeg(img, standard=(layout == "v1.0")) for img in colors]
            h5.create_dataset(key, data=blobs, dtype=f"S{max(map(len, blobs))}")
        h5.create_dataset(keys["pose"][0], data=state[:, 0:7])
        h5.create_dataset(keys["gripper"][0], data=state[:, 7:8] if layout == "v1.0" else state[:, 7])
        h5.create_dataset(keys["pose"][1], data=state[:, 8:15])
        h5.create_dataset(keys["gripper"][1], data=state[:, 15:16] if layout == "v1.0" else state[:, 15])
        if layout == "v1.0":
            h5.create_dataset("instructions", data=json.dumps(["lift it", "raise it"]))
    return state


@pytest.mark.parametrize("layout", ["raw", "v1.0"])
def test_read_episode_handles_both_layouts_and_color_order(tmp_path, layout):
    state = _write_episode(tmp_path / "ep.hdf5", layout)
    ep = CONV.read_episode(tmp_path / "ep.hdf5")
    assert ep["layout"] == layout
    np.testing.assert_allclose(ep["state"], state)
    for frames in ep["frames"].values():
        assert frames.shape == (9, 24, 32, 3)
        red, blue = frames[..., 0].mean(), frames[..., 2].mean()
        assert red > 150 and blue < 60  # decoded as RGB
    assert ep["instructions"] == (["lift it", "raise it"] if layout == "v1.0" else None)


def test_actions_are_the_next_state():
    state = np.arange(12, dtype=np.float32).reshape(3, 4)
    np.testing.assert_array_equal(CONV.actions_from_state(state), state[[1, 2, 2]])


@pytest.mark.parametrize("n, last, count", [(143, 128, 33), (139, 128, 33), (5, 0, 1), (17, 16, 5)])
def test_latent_frame_ids_follow_released_rule(n, last, count):
    ids = CONV.latent_frame_ids(n)
    assert ids[0] == 0 and ids[-1] == last and len(ids) == count
    assert (len(ids) - 1) % 4 == 0


def test_latent_record_layout_matches_the_loader():
    latent = torch.randn(48, 3, 14, 18)
    rec = CONV.latent_record(latent, list(range(0, 36, 4))[:9], 36, "lift it", torch.zeros(512, 8))
    assert rec["latent"].shape == (3 * 14 * 18, 48) and rec["latent"].dtype == torch.bfloat16
    restored = rearrange(rec["latent"].float(), "(f h w) c -> c f h w",
                         f=rec["latent_num_frames"], h=rec["latent_height"], w=rec["latent_width"])
    torch.testing.assert_close(restored, latent.to(torch.bfloat16).float())
    assert "local_instruction_emb" in rec
    assert "local_instruction_emb" not in CONV.latent_record(latent, [0], 1, "x")


@pytest.mark.skipif(not RELEASED.is_dir(), reason="released RoboTwin data not downloaded")
def test_parquet_schema_matches_released_data():
    ours = CONV._parquet_table(np.zeros((4, 16), np.float32), np.zeros((4, 16), np.float32), 0, 0, 0).schema
    released = pq.read_schema(RELEASED / "data/chunk-000/episode_000042.parquet")
    assert ours.remove_metadata() == released.remove_metadata()
    assert json.loads(ours.metadata[b"huggingface"]) == json.loads(released.metadata[b"huggingface"])


@pytest.mark.skipif(not RELEASED.is_dir(), reason="released RoboTwin data not downloaded")
def test_episode_stats_have_released_structure():
    with (RELEASED / "meta/episodes_stats.jsonl").open() as handle:
        released = json.loads(handle.readline())["stats"]
    frames = {c: np.zeros((6, 8, 8, 3), np.uint8) for c in CONV.CAMERAS}
    ours = CONV.episode_stats(np.zeros((6, 16)), np.zeros((6, 16)), frames, 0, 0, 0)
    assert ours.keys() == released.keys()
    for key in ours:
        assert ours[key].keys() == released[key].keys(), key
        for stat in ("min", "max", "mean", "std"):
            assert np.asarray(ours[key][stat]).shape == np.asarray(released[key][stat]).shape, (key, stat)


def test_instruction_is_read_from_the_attempt_tree(tmp_path):
    seed_dir = tmp_path / "adjust_bottle" / "seed_50000"
    (seed_dir / "attempt_0").mkdir(parents=True)
    (seed_dir / "attempt_0" / "meta.json").write_text(json.dumps({"instruction": "lift the bottle"}))
    episode = seed_dir / "expert" / "data" / "episode0.hdf5"
    episode.parent.mkdir(parents=True)
    episode.touch()
    assert CONV._instruction_from_attempt_tree(episode) == "lift the bottle"
    assert CONV._instruction_from_attempt_tree(tmp_path / "x" / "y" / "z.hdf5") is None
