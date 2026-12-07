"""Run Isaac Lab's `train` / `play` commands with our tasks registered, without pip-installing this package.

Logs and checkpoints go to ./logs/rsl_rl/<experiment>/<date>_<run_name>/ (ignored by git).

Usage (from the repository root, with Isaac Lab's Python):
    PYTHONPATH=src python scripts/run.py train --task WallStreet-Wall-Climb-Direct --num_envs 4096 --max_iterations 1500
    PYTHONPATH=src python scripts/run.py play  --task WallStreet-Wall-Climb-Direct --num_envs 16 visualizer=newton
"""

import sys

from isaaclab_rl.entrypoints import run_play_cli, run_train_cli

import wall_street_rl.tasks  # noqa: F401  registers the WallStreet-* tasks with gym

COMMANDS = {"train": run_train_cli, "play": run_play_cli}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    sys.exit(COMMANDS[sys.argv[1]](sys.argv[2:]))
