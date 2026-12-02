"""Read the pinned COLMAP text model and transfer a single RGB camera at a time."""

import json
import math
from functools import cache

import numpy as np
from PIL import Image
import torch

from scene.cameras import Camera
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
from scene.dataset_readers import fetchPly, getNerfppNorm, readColmapCameras


def read_captures(root, train_ids):
    sparse = root / "sparse" / "0"
    extrinsics = read_extrinsics_text(str(sparse / "images.txt"))
    intrinsics = read_intrinsics_text(str(sparse / "cameras.txt"))
    if any(camera.model != "PINHOLE" for camera in intrinsics.values()):
        raise ValueError("B00 requires undistorted PINHOLE captures")
    infos = readColmapCameras(
        extrinsics, intrinsics, str(root / "images"), unmasked_metadata=True,
    )
    by_colmap = {info.uid: info for info in infos}
    payload = json.loads((root / "captured-splits.json").read_text())
    if payload["schema"] != "court_weather_sun_captured_splits_v1":
        raise ValueError("Unexpected capture split schema")
    rows = payload["images"]
    if len(rows) != len(by_colmap) or {r["colmap_image_id"] for r in rows} != set(by_colmap):
        raise ValueError("The split must cover the COLMAP inventory exactly")
    by_split = {"train": {}, "validation": {}}
    all_ids = set()
    for row in rows:
        info = by_colmap[row["colmap_image_id"]]
        image = row["image"]
        if image != extrinsics[info.uid].name or image != info.image_path.rsplit("/", 1)[-1]:
            raise ValueError(f"Image name differs from COLMAP: {image}")
        capture_id = row["camera_id"]
        if capture_id in all_ids or row["split"] not in by_split:
            raise ValueError(f"Invalid capture split row: {row}")
        all_ids.add(capture_id)
        by_split[row["split"]][capture_id] = info
    train = by_split["train"]
    if not train_ids or len(set(train_ids)) != len(train_ids) or not set(train_ids) <= train.keys():
        raise ValueError("The ordered training selection must be a unique subset of the fixed split")
    return by_split, float(getNerfppNorm(list(train.values()))["radius"])


def seed_points(root):
    return fetchPly(str(root / "sparse" / "0" / "points3D.ply"))


@cache
def load_rgb(path, width, height):
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (width, height):
            raise ValueError(f"Expected an RGB raster of size {(width, height)}: {path}")
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous()


def make_camera(width, height, K, R_w2c, t_w2c, name, uid=0, rgb=None):
    K = np.asarray(K, dtype=np.float64)
    R = np.asarray(R_w2c, dtype=np.float64)
    t = np.asarray(t_w2c, dtype=np.float64)
    if K.shape != (3, 3) or R.shape != (3, 3) or t.shape != (3,):
        raise ValueError(f"Invalid camera array shape: {name}")
    if (not np.isfinite(K).all() or not np.isfinite(R).all() or not np.isfinite(t).all()
            or not np.allclose(R @ R.T, np.eye(3), rtol=0, atol=1e-6)
            or not np.isclose(np.linalg.det(R), 1, rtol=0, atol=1e-6)
            or not np.array_equal(K[[0, 1, 2, 2, 2], [1, 0, 0, 1, 2]], [0, 0, 0, 0, 1])
            or min(K[0, 0], K[1, 1]) <= 0
            or not (0 <= K[0, 2] < width and 0 <= K[1, 2] < height)):
        raise ValueError(f"Invalid pinhole camera: {name}")
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return Camera(
        colmap_id=uid, R=R.T, T=t, FoVx=2 * math.atan(width / (2 * fx)),
        FoVy=2 * math.atan(height / (2 * fy)), fx=fx, fy=fy, cx=cx, cy=cy,
        image=rgb, image_name=name, uid=uid, width=width, height=height,
        unmasked=True, pixel_centers=True,
    )


def capture_camera(info):
    rgb = load_rgb(info.image_path, info.width, info.height)
    rgb = rgb.to("cuda").float().mul_(1.0 / 255)
    K = [[info.fx, 0, info.cx], [0, info.fy, info.cy], [0, 0, 1]]
    return make_camera(info.width, info.height, K, info.R.T, info.T,
                       info.image_name, info.uid, rgb=rgb)


def render_camera(row):
    return make_camera(row["width"], row["height"], row["K"], row["R_w2c"],
                       row["t_w2c"], row["base_sample_id"])
