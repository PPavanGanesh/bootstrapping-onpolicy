import torch
import torch.nn as nn


class StackingBCPolicy(nn.Module):
    """
    Behavior cloning policy for Genesis stacking:
      input:  image (3x128x128), state(21)
      output: 9-dim joint position command
    """

    def __init__(self, img_channels: int = 3, state_dim: int = 42, action_dim: int = 9):
        super().__init__()

        # Simple Atari-style CNN; assumes 128x128 input
        self.cnn = nn.Sequential(
            nn.Conv2d(img_channels, 32, kernel_size=8, stride=4),  # -> 32x31x31
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),            # -> 64x14x14
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),            # -> 64x12x12
            nn.ReLU(),
            nn.Flatten(),
        )

        conv_out_dim = 64 * 12 * 12  # 9216 for 128x128
        hidden_dim = 256

        self.mlp = nn.Sequential(
            nn.Linear(conv_out_dim + state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """
        image: (B, 3, H, W)
        state: (B, 21)
        returns: (B, 9) joint position targets
        """
        feat = self.cnn(image)
        x = torch.cat([feat, state], dim=-1)
        action = self.mlp(x)
        return action
