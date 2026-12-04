"""Checkpoints and bounded resource measurements for the headless runner."""

import hashlib
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import tempfile
import time

import numpy as np
import torch

from scene.direct_light_map import DirectLightMap
from scene.gaussian_model import GaussianModel
from .visibility import FROZEN_FIELDS, frozen_digest


SCHEMA = "r3dg_tennis_checkpoint_v1"
GIB = 1024**3


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish_json(path, value):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)


def sync_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as pending:
        torch.save(payload, pending)
        pending.flush()
        # Copy the file name permanently only once it is fully flushed.
        os.fsync(pending.fileno())
        os.link(pending.name, path)


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state():
    name, keys, position, has_gaussian, previous_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, torch.from_numpy(keys.astype(np.int64)), position, has_gaussian, previous_gaussian),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    name, keys, position, has_gaussian, previous_gaussian = state["numpy"]
    np.random.set_state((name, keys.numpy().astype(np.uint32), position, has_gaussian, previous_gaussian))
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])


def freeze_model(model):
    for name in (*FROZEN_FIELDS, "_visibility_dc", "_visibility_rest"):
        getattr(model, name).requires_grad_(False)


def save_checkpoint(path, model, env, stage, step, identity, remaining_cameras):
    sync_save({
        "schema": SCHEMA, "stage": stage, "step": step, "identity": identity,
        "gaussians": model.capture(), "env": None if env is None else env.capture(),
        "frozen_sha256": frozen_digest(model), "rng": rng_state(),
        "remaining_cameras": remaining_cameras,
    }, path)


def read_checkpoint(path):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if state["schema"] != SCHEMA or state["stage"] not in {"geometry", "material"}:
        raise ValueError(f"Unsupported S2 checkpoint: {path}")
    if (state["env"] is None) != (state["stage"] == "geometry"):
        raise ValueError(f"Stage and learned lighting disagree: {path}")
    return state


def restore_model(state, to_material=False, opt=None, resume=False):
    if resume and (opt is None or to_material):
        raise ValueError("A resume must use the optimizer from the same stage")
    material = state["stage"] == "material" or to_material
    model = GaussianModel(3, render_type="neilf" if material else "render")
    capture = state["gaussians"]
    if len(capture) != (21 if state["stage"] == "material" else 15):
        raise ValueError("Incomplete Gaussian state")
    # Optimizer state stays in host memory until load_state_dict, which maps
    # each buffer to its parameter's device. RNG states also stay on the host.
    arguments = []
    for value in capture:
        if isinstance(value, torch.nn.Parameter):
            value = torch.nn.Parameter(value.detach().cuda(), requires_grad=value.requires_grad)
        elif isinstance(value, torch.Tensor):
            value = value.cuda()
        arguments.append(value)
    model.restore(arguments, opt, is_training=resume, restore_optimizer=False)
    if frozen_digest(model) != state["frozen_sha256"]:
        raise ValueError("Checkpoint geometry digest mismatch")
    if to_material:
        model.initialize_materials()
    if material:
        freeze_model(model)
    if resume:
        model.optimizer.load_state_dict(capture[13])
    return model


def make_env(opt, state=None, train=False):
    env = DirectLightMap(H=16, light_init=opt.light_init if train else 3.0)
    if state is not None:
        params, optim = state["env"]
        if params.shape != (1, 16, 32, 3):
            raise ValueError("Unexpected learned environment size")
        env.env = torch.nn.Parameter(params.cuda(), requires_grad=train)
    if train:
        env.training_setup(opt)
        if state is not None:
            env.optimizer.load_state_dict(optim)
    return env


def ensure_sunlight_gate(path, payload, frozen_sha256):
    if path is None:
        raise ValueError("Production material fitting and rendering require a direct-sun v2 receipt")
    gate = json.loads(path.read_text())
    if (gate["schema"] != "r3dg_direct_sun_v2" or gate["passed"] is not True
            or gate["frozen_sha256"] != frozen_sha256
            or any(gate[field] != payload[field] for field in (
                "receiver_plan_sha256", "scene_sha256", "lighting_sha256", "view_sha256",
            ))):
        raise ValueError("Direct-sun qualification does not match the evaluated geometry and lighting")


def nvidia_used_mib():
    sample = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    return int(sample.stdout.strip())


class GpuLimits:
    def __init__(self, device_limit_gib=13, host_rss_limit_gib=8):
        if torch.cuda.device_count() != 1:
            raise RuntimeError("S2 measurement requires one visible CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free, total = torch.cuda.mem_get_info()
        start_used = max(total - free, nvidia_used_mib() * 1024**2)
        # Native Thrust temporary storage sits outside PyTorch's allocator.
        self.device_limit_bytes = min(device_limit_gib * GIB, total)
        self.host_limit_bytes = host_rss_limit_gib * GIB
        budget = self.device_limit_bytes - start_used - int(1.25 * GIB)
        if budget <= 0:
            raise RuntimeError(f"No VRAM headroom within the {device_limit_gib} GiB limit")
        torch.cuda.set_per_process_memory_fraction(budget / total)

    @staticmethod
    def used_bytes():
        free, total = torch.cuda.mem_get_info()
        return total - free


class Measurement:
    def __init__(self, gpu, stage, output):
        self.gpu = gpu
        self.stage = stage
        self.output = output
        self.start = time.perf_counter()
        self.smi_start = nvidia_used_mib()
        self.device_peak = 0
        self.step_seconds = []
        self.cuda_seconds = []
        torch.cuda.reset_peak_memory_stats()
        self.guard()

    def guard(self):
        current = self.gpu.used_bytes()
        self.device_peak = max(self.device_peak, current)
        if self.device_peak > self.gpu.device_limit_bytes:
            raise RuntimeError(
                f"GPU usage {self.device_peak / GIB:.2f} GiB exceeds {self.gpu.device_limit_bytes / GIB:.2f} GiB"
            )
        host_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if host_rss > self.gpu.host_limit_bytes:
            raise RuntimeError(f"Host peak RSS {host_rss / GIB:.2f} GiB exceeds {self.gpu.host_limit_bytes / GIB:.2f} GiB")
        return current

    def record_density(self, step, event, count):
        """Leave a pre-densification receipt even when a CUDA allocation fails."""
        current = self.guard()
        entry = {
            "step": step, "event": event, "gaussians": count,
            "device_used_bytes": current, "sampled_peak_device_bytes": self.device_peak,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        with (self.output / "densification.jsonl").open("a") as stream:
            stream.write(json.dumps(entry) + "\n")

    def finish(self, count, **extra):
        torch.cuda.synchronize()
        self.guard()
        smi_final = nvidia_used_mib()
        if max(self.smi_start, smi_final) * 1024**2 > self.gpu.device_limit_bytes:
            raise RuntimeError("nvidia-smi total usage exceeds the device limit")
        self.output.mkdir(parents=True, exist_ok=True)
        result = {
            "stage": self.stage,
            "gaussians": count,
            "wall_seconds": time.perf_counter() - self.start,
            "step_wall_seconds": self.step_seconds,
            "step_cuda_event_seconds": self.cuda_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "sampled_peak_device_bytes": self.device_peak,
            "nvidia_smi_start_mib": self.smi_start,
            "nvidia_smi_end_mib": smi_final,
            "host_max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "output_bytes": sum(f.stat().st_size for f in self.output.rglob("*") if f.is_file()),
            **extra,
        }
        path = self.output / f"{self.stage}-metrics.json"
        publish_json(path, result)
        print(json.dumps({"metrics": str(path), **result}), flush=True)


def checkpoint_path(output, stage, step):
    return Path(output) / f"{stage}-{step:06d}.pt"
