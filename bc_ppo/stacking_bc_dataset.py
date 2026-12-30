import glob
import os
from typing import List, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


class StackingNpzDataset(Dataset):
    """
    Optimized: Loads all episodes into RAM once.
    No repeated np.load calls in __getitem__.
    State features: joints, EE pose, target cube pose, pad pose, and relative vectors/distances.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        train_ratio: float = 0.9,
        max_episodes: int | None = None,
        stats: dict = None,
    ):
        super().__init__()

        assert split in ["train", "val"]

        all_files: List[str] = sorted(glob.glob(os.path.join(root_dir, "*.npz")))
        if len(all_files) == 0:
            raise ValueError(f"No .npz files found in {root_dir}")

        if max_episodes is not None:
            all_files = all_files[:max_episodes]

        n_train = max(1, int(len(all_files) * train_ratio))
        self.files = all_files[:n_train] if split == "train" else all_files[n_train:]

        if len(self.files) == 0:
            raise ValueError(f"No files for split={split}")

        # Load all episodes into RAM
        self.episodes = []
        self.index = []

        for fi, path in enumerate(self.files):
            d = np.load(path)

            # store arrays directly (much faster)
            episode = {
                "images": d["observations/image"],       # (T, H, W, 3)
                "joints": d["observations/joints"],      # (T, 9)
                "goal":   d["observations/goal"],        # (T, 6)
                "imu":    d["observations/imu"],         # (T, 6)
                "ee_pos": d["observations/ee_pos"],      # (T, 3)
                "ee_quat":d["observations/ee_quat"],     # (T, 4)
                "cube_pos": d["observations/cube_pos"],  # (T, 3, 3)
                "cube_quat":d["observations/cube_quat"], # (T, 3, 4)
                "pad_pos": d["observations/pad_pos"],    # (T, 3)
                "pad_quat":d["observations/pad_quat"],   # (T, 4)
                "target_id": d["target_cube_id"],        # (T,)
                "success_count": d["success_count"],     # (T,)
                "action": d["action"],                   # (T, 9)
            }
            self.episodes.append(episode)

            T = episode["action"].shape[0]
            for t in range(T):
                self.index.append((fi, t))

        # state_dim = joints(9) + ee_pos(3) + ee_quat(4) + target_pos(3) + target_quat(4)
        #             + pad_pos(3) + pad_quat(4) + vec_ee_to_cube(3) + vec_cube_to_pad(3)
        #             + dist_ee_to_cube(1) + dist_cube_to_pad(1) + success_count(1) + target_one_hot(3) = 42
        self.state_dim = 42
        self.action_dim = 9
        
        # Compute or use provided stats
        self.stats = stats
        if self.stats is None:
            # Collect all data to compute stats
            all_states = []
            all_actions = []
            for ep in self.episodes:
                tgt_ids = ep["target_id"].astype(int)
                target_pos = ep["cube_pos"][np.arange(len(tgt_ids)), tgt_ids]
                target_quat = ep["cube_quat"][np.arange(len(tgt_ids)), tgt_ids]
                vec_ee_to_cube = target_pos - ep["ee_pos"]
                vec_cube_to_pad = ep["pad_pos"] - target_pos
                dist_ee_to_cube = np.linalg.norm(vec_ee_to_cube, axis=1, keepdims=True)
                dist_cube_to_pad = np.linalg.norm(vec_cube_to_pad, axis=1, keepdims=True)
                sc = ep["success_count"].reshape(-1, 1)
                target_oh = np.eye(3, dtype=np.float32)[tgt_ids]
                s = np.concatenate(
                    [
                        ep["joints"],
                        ep["ee_pos"],
                        ep["ee_quat"],
                        target_pos,
                        target_quat,
                        ep["pad_pos"],
                        ep["pad_quat"],
                        vec_ee_to_cube,
                        vec_cube_to_pad,
                        dist_ee_to_cube,
                        dist_cube_to_pad,
                        sc,
                        target_oh,
                    ],
                    axis=-1,
                )
                all_states.append(s)
                all_actions.append(ep["action"])
            
            all_states = np.concatenate(all_states, axis=0)
            all_actions = np.concatenate(all_actions, axis=0)
            
            self.stats = {
                "state_mean": torch.from_numpy(all_states.mean(axis=0)).float(),
                "state_std": torch.from_numpy(all_states.std(axis=0)).float() + 1e-6,
                "action_mean": torch.from_numpy(all_actions.mean(axis=0)).float(),
                "action_std": torch.from_numpy(all_actions.std(axis=0)).float() + 1e-6,
            }

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        fi, t = self.index[idx]
        ep = self.episodes[fi]

        img = ep["images"][t]  
        joints = ep["joints"][t]
        goal = ep["goal"][t]
        imu = ep["imu"][t]
        ee_pos = ep["ee_pos"][t]
        ee_quat = ep["ee_quat"][t]
        cube_pos = ep["cube_pos"][t]
        cube_quat = ep["cube_quat"][t]
        pad_pos = ep["pad_pos"][t]
        pad_quat = ep["pad_quat"][t]
        target_id = int(ep["target_id"][t])
        target_pos = cube_pos[target_id]
        target_quat = cube_quat[target_id]
        success_count = float(ep["success_count"][t])
        action = ep["action"][t]

        img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

        vec_ee_to_cube = target_pos - ee_pos
        vec_cube_to_pad = pad_pos - target_pos
        dist_ee_to_cube = np.linalg.norm(vec_ee_to_cube).reshape(1)
        dist_cube_to_pad = np.linalg.norm(vec_cube_to_pad).reshape(1)
        target_oh = np.eye(3, dtype=np.float32)[target_id]
        success_arr = np.array([success_count], dtype=np.float32)

        state_np = np.concatenate(
            [
                joints,
                ee_pos,
                ee_quat,
                target_pos,
                target_quat,
                pad_pos,
                pad_quat,
                vec_ee_to_cube,
                vec_cube_to_pad,
                dist_ee_to_cube,
                dist_cube_to_pad,
                success_arr,
                target_oh,
            ],
            axis=-1,
        )
        state = torch.tensor(state_np, dtype=torch.float32)
        action = torch.tensor(action, dtype=torch.float32)
        
        # Normalize
        state = (state - self.stats["state_mean"]) / self.stats["state_std"]
        action = (action - self.stats["action_mean"]) / self.stats["action_std"]

        return {
            "image": img,
            "state": state,
            "action": action,
        }
