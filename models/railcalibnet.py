"""RailCalibNet (Fig. 1): RGB/depth encoders, four CTBs, SFB and pose head."""

import re

import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models._utils import IntermediateLayerGetter


# These branches existed in earlier checkpoints but never ran in forward().
_UNUSED_KEY = re.compile(
    r"fuse_head\..+|"
    r"block_fuse[1-4]\.norm_(diff|rgb|depth|rgb2|depth2)\.(weight|bias)|"
    r"w[1-3]_[rd]\.liner[12]\.(weight|bias)"
)


def clean_state_dict(state_dict):
    """Strip DataParallel prefixes and obsolete keys before strict loading."""
    cleaned = {}
    for name, value in state_dict.items():
        if name.startswith("module."):
            name = name[len("module."):]
        if _UNUSED_KEY.fullmatch(name):
            continue
        if name in cleaned:
            raise ValueError(f"Duplicate checkpoint key: {name}")
        cleaned[name] = value
    return cleaned


class pre_head(nn.Module):
    """Shared projection followed by translation and unit quaternion branches."""

    def __init__(self, in_features):
        super().__init__()
        self.fc0 = nn.Linear(in_features, 2048)
        self.fc1 = nn.Linear(2048, 1024)
        self.fc2 = nn.Linear(2048, 1024)
        self.fc_tr = nn.Linear(1024, 3)
        self.fc_rot = nn.Linear(1024, 4)
        for layer in self.children():
            nn.init.xavier_normal_(layer.weight, gain=0.1)

    def forward(self, x):
        x = self.fc0(x.flatten(1))
        translation = self.fc_tr(self.fc1(x))
        rotation = F.normalize(self.fc_rot(self.fc2(x)), dim=1)
        return translation, rotation


class Mlp(nn.Module):
    """Two linear layers, matching the trained CTB weights."""

    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x):
        return self.fc2(self.fc1(x))


class sf_block(nn.Module):
    """Cross-attention transformer block (CTB), Eqs. (4)–(5)."""

    def __init__(self, input_dim=128, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.q_depth = nn.Linear(input_dim, input_dim, bias=False)
        self.q_rgb = nn.Linear(input_dim, input_dim, bias=False)
        self.kv_depth = nn.Linear(input_dim, input_dim * 2, bias=False)
        self.kv_rgb = nn.Linear(input_dim, input_dim * 2, bias=False)
        self.proj_depth = nn.Linear(input_dim, input_dim)
        self.proj_rgb = nn.Linear(input_dim, input_dim)
        self.mlp_depth = Mlp(input_dim)
        self.mlp_rgb = Mlp(input_dim)
        self.norm_depth1 = nn.LayerNorm(input_dim)
        self.norm_rgb1 = nn.LayerNorm(input_dim)

    def _attention(self, query, key_value):
        batch, tokens, channels = query.shape
        head_dim = channels // self.num_heads
        q = query.reshape(batch, tokens, self.num_heads, head_dim).transpose(1, 2)
        kv = key_value.reshape(batch, tokens, 2, self.num_heads, head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        output = F.scaled_dot_product_attention(q, k, v)
        return output.transpose(1, 2).reshape(batch, tokens, channels)

    def forward(self, rgb_token, lidar_token):
        # The two queries use opposite differences. K and V stay in each stream.
        diff = rgb_token - lidar_token
        rgb = self._attention(self.q_rgb(diff), self.kv_rgb(rgb_token))
        depth = self._attention(self.q_depth(-diff), self.kv_depth(lidar_token))
        rgb = self.norm_rgb1(rgb_token + self.proj_rgb(rgb))
        depth = self.norm_depth1(lidar_token + self.proj_depth(depth))
        return rgb + self.mlp_rgb(rgb), depth + self.mlp_depth(depth)


class SpatialFeatureToTokenWeights(nn.Module):
    """SFB scalar gate per token. Keep the original 'liner' checkpoint names."""

    def __init__(self):
        super().__init__()
        self.liner1 = nn.Linear(128, 64)
        self.relu1 = nn.ReLU(inplace=True)
        self.liner2 = nn.Linear(64, 1)
        self.sig1 = nn.Sigmoid()

    def forward(self, x):
        return self.sig1(self.liner2(self.relu1(self.liner1(x))))


def _token_embedding():
    return nn.Sequential(nn.Conv2d(256, 128, kernel_size=1), nn.BatchNorm2d(128), nn.ReLU())


class calib_net(nn.Module):
    def __init__(self, pretrained=True, input_shape=(540, 960)):
        super().__init__()
        self.input_shape = tuple(input_shape)
        height, width = self.input_shape
        if height <= 0 or width <= 0:
            raise ValueError("input_shape must contain positive height and width")

        self.conv1_lidar = nn.Conv2d(1, 3, kernel_size=5, padding=2)
        self.maxpool_lidar = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        return_layers = {"layer3": "layer3"}
        self.rgb_backbone = IntermediateLayerGetter(resnet18(weights=weights), return_layers)
        self.depth_backbone = IntermediateLayerGetter(resnet18(weights=weights), return_layers)
        self.rgb_conv = _token_embedding()
        self.depth_conv = _token_embedding()

        # Preserve registration order for migrating optimizer state from older runs.
        self.block_fuse4 = sf_block()
        self.block_fuse3 = sf_block()
        self.block_fuse1 = sf_block()
        self.block_fuse2 = sf_block()
        self.w4_r = SpatialFeatureToTokenWeights()
        self.w4_d = SpatialFeatureToTokenWeights()

        # ResNet layer3 rounds each spatial dimension up: 540×960 -> 34×60.
        num_tokens = ((height + 15) // 16) * ((width + 15) // 16)
        self.head = pre_head(num_tokens * 128)

    def forward(self, rgb, lidar):
        if (rgb.ndim != 4 or rgb.shape[1:] != (3, *self.input_shape)
                or lidar.shape != (rgb.shape[0], 1, *self.input_shape)):
            raise ValueError(
                f"Expected paired RGB [B,3,H,W] and depth [B,1,H,W] at {self.input_shape}, "
                f"got {tuple(rgb.shape)} and {tuple(lidar.shape)}"
            )
        lidar = self.maxpool_lidar(self.conv1_lidar(lidar))
        rgb_feature = self.rgb_backbone(rgb)["layer3"]
        depth_feature = self.depth_backbone(lidar)["layer3"]

        # Eq. (3): [B, 256, H', W'] -> [B, H' * W', 128].
        f_r = self.rgb_conv(rgb_feature).flatten(2).transpose(1, 2)
        f_d = self.depth_conv(depth_feature).flatten(2).transpose(1, 2)
        f_r, f_d = self.block_fuse1(f_r, f_d)
        f_r, f_d = self.block_fuse2(f_r, f_d)
        f_r, f_d = self.block_fuse3(f_r, f_d)
        f_r, f_d = self.block_fuse4(f_r, f_d)

        # Eq. (6): normalize over spatial tokens, gate each stream and average.
        fused = 0.5 * (
            self.w4_r(f_r) * F.normalize(f_r, dim=1, eps=1e-8)
            + self.w4_d(f_d) * F.normalize(f_d, dim=1, eps=1e-8)
        )
        return self.head(fused)
