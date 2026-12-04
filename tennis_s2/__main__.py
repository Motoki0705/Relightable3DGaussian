"""Run one S2 stage in the fork's isolated, headless environment."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .fit import fit
from .fixture import fixture
from .qualification import probe
from .render import bake, render_scene
from .run_state import GpuLimits
from .settings import DENSITY_DIAGNOSTIC_OVERRIDES
from .visibility import validate_trace_scale


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=8192)
    parser.add_argument("--gpu-limit-gib", type=int, default=13)
    parser.add_argument("--host-rss-limit-gib", type=int, default=8)
    stages = parser.add_subparsers(dest="command", required=True)
    stages.add_parser("fixture").set_defaults(execute=fixture)
    training = stages.add_parser("fit")
    training.set_defaults(execute=fit)
    training.add_argument("stage", choices=("geometry", "material"))
    training.add_argument("--stop-after", type=int, required=True)
    training.add_argument("--save-every", type=int, default=1000)
    training.add_argument("--initialize-from", type=Path)
    training.add_argument("--resume", type=Path)
    training.add_argument("--expected-start-step", type=int)
    training.add_argument("--seed", type=int, default=42)
    density = training.add_mutually_exclusive_group()
    density.add_argument("--density-diagnostic", choices=tuple(DENSITY_DIAGNOSTIC_OVERRIDES))
    density.add_argument("--screen-gradients-only", action="store_true")
    training.add_argument("--smoke", action="store_true")
    training.add_argument("--sunlight-gate", type=Path)
    baking = stages.add_parser("bake")
    baking.set_defaults(execute=bake)
    baking.add_argument("--checkpoint", type=Path, required=True)
    qualification = stages.add_parser("probe")
    qualification.set_defaults(execute=probe)
    qualification.add_argument("--checkpoint", type=Path, required=True)
    rendering = stages.add_parser("render")
    rendering.set_defaults(execute=render_scene)
    rendering.add_argument("--checkpoint", type=Path, required=True)
    rendering.add_argument("--smoke", action="store_true")
    rendering.add_argument("--qa", action="store_true")
    rendering.add_argument("--sunlight-gate", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.request.read_text())
    schema = "r3dg_tennis_fixture_v1" if args.command == "fixture" else "r3dg_tennis_b00_v1"
    if payload["schema"] != schema or args.chunk < 1 or args.chunk > 8192:
        parser.error("Unexpected request schema or chunk size outside 1–8192")
    if payload.get("profile") == "production" and (
        "receiver_plan" not in payload or "receiver_plan_sha256" not in payload
    ):
        parser.error("Production B00 requests must declare the frozen receiver plan")
    validate_trace_scale(payload["units_per_metre"], payload["ray_bias_m"], payload["ray_near_m"])
    if "scene_root" in payload:
        payload["scene_root"] = Path(payload["scene_root"])
        if args.output.resolve().is_relative_to(payload["scene_root"].resolve()):
            parser.error("The frozen COLMAP input is read-only")
    args.output.mkdir(parents=True, exist_ok=True)
    if min(args.gpu_limit_gib, args.host_rss_limit_gib) <= 0:
        parser.error("GPU and host memory limits must be positive")
    args.execute(args, payload, GpuLimits(args.gpu_limit_gib, args.host_rss_limit_gib))


if __name__ == "__main__":
    main()
