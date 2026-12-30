# Bootstrapping PPO: cube stacking with behavior cloning

A Franka Panda cube stacking environment in the [Genesis](https://github.com/Genesis-Embodied-AI/Genesis) simulator, with a training pipeline that clones scripted demonstrations and then fine-tunes the policy with PPO.

The task has three stages: put the first cube on a pad, stack the second cube on it, then stack the third on top. The environment checks each stage from cube positions, cube speed and gripper opening.

This was a four-person final project for CS/DS 551 (Reinforcement Learning) at Worcester Polytechnic Institute, Fall 2025.

**Team:** Pavan Ganesh Pabbineedi, Tanmayi Inaparthy, Manideep Duggi, Sakthidhar Koneru

## What worked and what did not

These are the qualitative findings from our final report. We did not measure a success rate.

| Method | Outcome |
| --- | --- |
| Behavior cloning (300 demonstrations) | Reproduced the reaching and transport motion. Did not grasp or stack reliably without hand-written gripper rules. |
| PPO from scratch, joint space | Learned to approach cubes and sometimes nudge them. Did not converge to stable grasping. |
| PPO initialized from behavior cloning | Smoother reaching and better grasp attempts than PPO from scratch. Grasping stayed inconsistent. |

**None of the learned policies stacked all three cubes reliably.** The three-cube video uses behavior cloning plus hand-written gripper rules.

## Environment and policy

The `bc_ppo` pipeline uses:

- **Observation:** a 128 x 128 RGB image and a 42-value state (joints, end-effector pose, target cube pose, pad pose, relative vectors and distances, stage progress, target cube)
- **Action:** 9 joint position targets (7 arm joints and 2 fingers)
- **Policy:** a CNN for the image, combined with the state in an MLP
- **Reward for PPO:** dense terms for reaching, grasping, lifting and placing, plus 8 for each completed stage

The `ppo` folder is a separate PPO-only experiment. It uses a 4-value action with inverse kinematics and a reach, grasp and lift curriculum, so its results are not directly comparable with `bc_ppo`.

## Layout

```
bc_ppo/
  demo_generation/envs/genesis_stacking.py   base stacking environment
  stacking_ppo_env.py                        dense reward and stacking diagnostics
  stacking_bc_dataset.py, stacking_bc_model.py, stacking_bc_train.py
  stacking_ppo_train.py                      PPO starting from the cloned policy
  stacking_bc_eval*.py, stacking_ppo_eval*.py
ppo/                                         PPO-only curriculum experiment
videos/                                      recorded rollouts
```

## Running it

A CUDA GPU is the default device for training.

```bash
pip install -r requirements.txt

cd bc_ppo
python stacking_bc_train.py --demo_root demos/genesis_dataset
python stacking_ppo_train.py --bc_ckpt checkpoints/bc/bc_stacking.pt
python stacking_bc_eval.py --ckpt checkpoints/bc/bc_stacking.pt
python stacking_ppo_eval_video_heuristic.py --ckpt checkpoints/ppo/ppo_ckpt_00100.pt
```

For the PPO-only experiment:

```bash
cd ppo
python train.py
python viz.py --ckpt training/checkpoints_curriculum/ppo_curriculum_best.pt
```

The demonstration dataset, the script that recorded it, and the trained checkpoints are not in this repository. Behavior cloning expects one `.npz` file per episode, with the keys listed in `stacking_bc_dataset.py`.

Paths that pointed at our own machines were replaced with relative ones for this release. The code has not been re-run since that change.

## Videos

| File | Shows |
| --- | --- |
| `Demostrations_for_BC.mp4` | Demonstrations used for behavior cloning |
| `BC_3CubeStacking_with_heuristics.mp4` | Behavior cloning with hand-written gripper rules |
| `BC+PPO.mp4` | PPO initialized from behavior cloning |
| `Comparision_BCPPO_vs_PPO.mp4` | BC-initialized PPO next to PPO |
| `PPO_with_Jointspace.mp4` | PPO in joint space |
| `PPO_with_Taskspace.mp4`, `PPO_with_Taskspace2.mp4` | PPO with inverse kinematics |
