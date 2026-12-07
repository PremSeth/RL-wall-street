"""Evaluate a trained wall-climb policy: approach, flip, landing, staying on the wall, and why episodes end.

Runs one episode per robot from floor starts (the floor-to-wall flip) and/or wall starts (holding on), with the
deterministic policy, and prints:
  * approach: how square the robot drives at the wall (|IR left - IR right| while the wall is in range)
  * flip: share that reached IR ~0 (flip phase), highest pitch reached, share that landed on the wall nose-up
  * on the wall: still on it at the end, wobble (body rotation speed), angle off straight-up
  * why episodes ended (timeout, or each termination reason by name)

Usage:
    uv run python scripts/evaluate_flip.py --checkpoint logs/rsl_rl/wall_street_wall_climb/<run>/model_1499.pt
    uv run python scripts/evaluate_flip.py --checkpoint <...> --start floor --json results.json
"""

import argparse
import json

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, help="RSL-RL checkpoint (model_XXX.pt).")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--start", choices=["floor", "wall", "both"], default="both")
parser.add_argument("--json", default=None, help="Also write the results to this JSON file.")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()

import sys  # noqa: E402

sys.argv = sys.argv[:1] + overrides  # Hydra overrides such as env.use_wheel_encoders=True

from typing import TYPE_CHECKING, cast  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.math import quat_apply  # noqa: E402

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import wall_street_rl.tasks  # noqa: E402,F401

if TYPE_CHECKING:  # type-only imports: nothing extra is loaded before the simulator starts
    from wall_street_rl.tasks.wall_climb_direct.config.wall_street.env import WallClimbEnv
    from wall_street_rl.tasks.wall_climb_direct.config.wall_street.env_cfg import WallClimbEnvCfg

TASK = "WallStreet-Wall-Climb-Direct"
START_PROBS = {"floor": (1.0, 0.0, 0.0), "wall": (0.0, 1.0, 0.0)}


@torch.inference_mode()
def run(env: RslRlVecEnvWrapper, policy, start: str) -> dict:
    u = cast("WallClimbEnv", env.unwrapped)
    u.cfg.start_mode_probs = START_PROBS[start]
    env.reset()
    obs = env.get_observations()
    n, dev = u.num_envs, u.device
    unit_x = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    reasons = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in u._term}
    began_flip = torch.zeros(n, dtype=torch.bool, device=dev)
    max_pitch = torch.zeros(n, device=dev)
    end_on_wall = torch.zeros(n, dtype=torch.bool, device=dev)
    ir_diff = [torch.zeros((), device=dev), torch.zeros((), device=dev)]  # sum, count
    wobble = [torch.zeros((), device=dev), torch.zeros((), device=dev), torch.zeros((), device=dev)]  # w, tilt, n

    for _ in range(int(u.max_episode_length)):
        obs, _, dones, _ = env.step(policy(obs))
        ended = dones.bool() & ~done
        for k, flag in u._term.items():
            reasons[k] |= flag & u.reset_terminated & ended
        # an env that ended this step has already been reset by Isaac Lab, so only read live envs below
        live = ~done & ~ended
        up = quat_apply(u.robot.data.root_quat_w.torch, unit_x)[:, 2]
        upright = u.wheels_on_wall.all(-1) & (up > u.cfg.wall_upright_min)
        end_on_wall[live] = upright[live]
        began_flip[live] |= u.flip_phase[live]
        max_pitch[live] = torch.maximum(max_pitch[live], torch.rad2deg(u.pitch[live]))
        seen = live & ~u.flip_phase & (u.ir_dist < u.cfg.ir_range[1] - 1e-3).all(-1)
        ir_diff[0] += (u.ir_dist[seen, 0] - u.ir_dist[seen, 1]).abs().sum()
        ir_diff[1] += seen.sum()
        m = live & upright
        wobble[0] += torch.linalg.norm(u.robot.data.root_ang_vel_b.torch[m], dim=-1).sum()
        wobble[1] += torch.rad2deg(torch.acos(up[m].clamp(-1, 1))).sum()
        wobble[2] += m.sum()
        done |= ended
        if done.all():
            break

    terminated = torch.stack(list(reasons.values())).any(dim=0)
    pct = lambda t: round(100.0 * t.float().mean().item(), 1)  # noqa: E731
    out = {
        "robots": n,
        "landed_on_wall_nose_up_pct": pct(end_on_wall),
        "ended_by_timeout_pct": pct(~terminated),
        "ended_by_pct": {k: pct(v) for k, v in reasons.items()},
    }
    if start == "floor":
        out["approach_ir_mismatch_cm"] = round(100 * (ir_diff[0] / ir_diff[1].clamp(min=1)).item(), 1)
        out["began_flip_pct"] = pct(began_flip)
        out["pitch_reached_pct"] = {f">={d}deg": pct(max_pitch >= d) for d in (30, 60, 80)}
    if wobble[2] > 0:
        out["wobble_rad_s"] = round((wobble[0] / wobble[2]).item(), 3)
        out["angle_off_vertical_deg"] = round((wobble[1] / wobble[2]).item(), 2)
    return out


def main():
    env_cfg, agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point")
    env_cfg = cast("WallClimbEnvCfg", env_cfg)  # resolve_task_config is typed generically
    env_cfg.scene.num_envs = args_cli.num_envs
    args_cli.device = env_cfg.sim.device
    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(cast("WallClimbEnv", gym.make(TASK, cfg=env_cfg)), clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
        runner.load(args_cli.checkpoint, map_location=env.unwrapped.device)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        starts = ["floor", "wall"] if args_cli.start == "both" else [args_cli.start]
        results = {s: run(env, policy, s) for s in starts}
        print(f"\n================ evaluation: {args_cli.checkpoint} ================")
        print(json.dumps(results, indent=2))
        if args_cli.json:
            with open(args_cli.json, "w") as f:
                json.dump({"checkpoint": args_cli.checkpoint, **results}, f, indent=2)
        env.close()


if __name__ == "__main__":
    main()
