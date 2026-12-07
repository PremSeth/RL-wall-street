"""Scripted checks of the floor-to-wall flip reward (no policy, no training). Run before every training run.

  1. no free reward: one zero-action step after reset pays ~0 flip_pitch / land, from every start mode
  2. falling back is charged: a mid-flip robot with its props off falls back to the floor and loses reward
  3. landed robots earn no landing reward for staying landed

Usage:
    PYTHONPATH=src python scripts/check_flip_reward.py
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num_envs", type=int, default=64)
add_launcher_args(parser)
args_cli = parser.parse_args()

import sys  # noqa: E402

sys.argv = sys.argv[:1]  # resolve_task_config re-parses sys.argv with Hydra; our flags are already consumed

from typing import TYPE_CHECKING, cast  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

import wall_street_rl.tasks  # noqa: E402,F401

if TYPE_CHECKING:
    from wall_street_rl.tasks.wall_climb_direct.config.wall_street.env import WallClimbEnv
    from wall_street_rl.tasks.wall_climb_direct.config.wall_street.env_cfg import WallClimbEnvCfg

TASK = "WallStreet-Wall-Climb-Direct"
MODES = {"floor": (1.0, 0.0, 0.0, 0.0), "wall": (0.0, 1.0, 0.0, 0.0), "mid-flip": (0.0, 0.0, 0.0, 1.0)}


@torch.inference_mode()
def episode_sums(u: "WallClimbEnv", env, probs, steps: int) -> dict[str, float]:
    """Reset into one start mode, step with zero actions, return the mean summed reward per term."""
    u.cfg.start_mode_probs = probs
    env.reset()
    for v in u._episode_sums.values():
        v.zero_()
    zero = torch.zeros(u.num_envs, 4, device=u.device)
    alive = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(zero)
        alive &= ~(term | trunc)
    # only robots that were never reset count (a reset clears their sums and starts a new episode)
    return {k: v[alive].mean().item() if alive.any() else 0.0 for k, v in u._episode_sums.items()}


def main():
    env_cfg, _ = resolve_task_config(TASK, "")
    env_cfg = cast("WallClimbEnvCfg", env_cfg)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.episode_length_s = 30.0
    env_cfg.airborne_time_limit = 1e3  # let robots fall freely instead of ending the episode
    env_cfg.terminate_on_wall_detach = False
    args_cli.device = env_cfg.sim.device
    with launch_simulation(env_cfg, args_cli):
        env = gym.make(TASK, cfg=env_cfg)
        u = cast("WallClimbEnv", env.unwrapped)
        results = {}
        for name, probs in MODES.items():
            s = episode_sums(u, env, probs, steps=1)
            free = max(abs(s["flip_pitch"]), abs(s["land"]))
            detail = f"flip_pitch {s['flip_pitch']:+.3f}, land {s['land']:+.3f}"
            results[f"no free reward ({name} start)"] = (free < 0.05, detail)
        s = episode_sums(u, env, MODES["mid-flip"], steps=50)  # 1 s, props off: falls back to the floor
        results["falling back from mid-flip is charged"] = (
            s["flip_pitch"] < -0.5 and s["land"] < -0.2,
            f"flip_pitch {s['flip_pitch']:+.2f}, land {s['land']:+.2f} (pitch {torch.rad2deg(u.pitch).mean():.0f} deg)",
        )
        s = episode_sums(u, env, MODES["wall"], steps=10)  # landed robots, 0.2 s
        results["no landing reward for staying landed"] = (abs(s["land"]) < 0.05, f"land {s['land']:+.3f}")

        print("\n================ flip reward checks ================")
        ok = True
        for name, (passed, detail) in results.items():
            ok &= passed
            print(f"  [{'PASS' if passed else 'FAIL'}] {name:40s} {detail}")
        print("=====================================================")
        env.close()
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
