# Hyperparameters Documentation

This file documents the hyperparameters used for the Curriculum PPO training and the environment configuration.

## PPO Algorithm Hyperparameters (`train.py`)

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `num_updates` | 500 | Total number of PPO updates |
| `num_steps` | 512 | Number of steps per rollout (per environment) |
| `num_envs` | 16 | Number of parallel environments |
| `batch_size` | 64 | Mini-batch size for PPO updates |
| `epochs` | 10 | Number of optimization epochs per update |
| `lr_actor` | 3e-4 | Learning rate for the policy (actor) network |
| `lr_critic` | 1e-3 | Learning rate for the value (critic) network |
| `gamma` | 0.99 | Discount factor |
| `gae_lambda` | 0.95 | Lambda for Generalized Advantage Estimation |
| `clip_coef` | 0.2 | PPO clipping coefficient |
| `ent_coef` | 0.001 | Entropy coefficient for exploration |
| `vf_coef` | 0.5 | Value function loss coefficient |
| `max_grad_norm` | 0.5 | Gradient clipping norm |
| `optimizer` | Adam | Optimizer used with eps=1e-5 |

## Environment Configuration (`env.py`)

### General
| Parameter | Value | Description |
| :--- | :--- | :--- |
| `max_episode_steps`| 500* | Max steps per episode (*Defaults to 500 in train.py, 1000 in env class) |
| `camera_res` | (128, 128) | Resolution of the agent's camera observation |
| `workspace` | X: (0.25, 0.65)<br>Y: (-0.20, 0.20)<br>Z: (0.20, 1.00) | Valid workspace coordinates (Red Box) |

### Reward Function Weights
The reward function is composed of several terms weighted as follows:

| Term | Weight/Value | Description |
| :--- | :--- | :--- |
| `w_reach` | 1.0 | Weight for reaching the object |
| `w_lift` | 2.0 | Weight for lifting the object |
| `alpha_dist` | 5.0 | Usage in exponential distance reward (`exp(-alpha * dist)`) |
| `reach_clip` | 0.4 | Distance clipping threshold for reach reward |
| `R_GRASP` | 1.0 | Bonus for a successful grasp |
| `R_SUCCESS` | 5.0 | Bonus for completing the task |
| `R_DROP` | -2.0 | Penalty for dropping the object |
| `R_FAIL` | -1.0 | Penalty for failure (if not successful at done) |
| `step_penalty` | -0.001 | Time penalty per step |

### Curriculum Stages
- **Stage 1**: Reach Only
- **Stage 2**: Reach + Grasp
- **Stage 3**: Full Pick + Lift (Success condition: Lift > 10cm above table)
