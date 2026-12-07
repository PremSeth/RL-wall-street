# RL for Wall Climbing Robot

Training a neural-network controller in simulation (NVIDIA Isaac Sim + Isaac Lab, PPO via RSL-RL) for a thrust-vectoring robot that can drive on the floor and flip itself onto a wall. Inspired by Disney Research / ETH Zurich's Vertigo robot.

**Project website:** https://piaswarup.github.io/RL-wall-street/

CompRobo Fall 2026

Team: Trevor McDonald, Pia Swarup, Aditi Lagisetty, Premkumar Sethumadhavan

## Supervised gimbal pretraining

The [controller imitation experiment](pretraining/README.md) trains the rear and front gimbal commands for the 4 kg chassis-matched controller. It runs independently of the Isaac Lab task.

## Contact-force reinforcement learning

The [contact RL experiment](contact_rl/README.md) targets 5 N on the floor and 10 N on the wall during the chassis-matched flip-up. It includes separate supervised and actuator-limited RL checkpoints.
