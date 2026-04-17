import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from torchvision.models.feature_extraction import create_feature_extractor

class MobileNetV3Backbone(nn.Module):
    """
    Shared Lightweight Encoder using MobileNetV3-Small.
    Extracts multi-scale features for fusion.
    """
    def __init__(self):
        super(MobileNetV3Backbone, self).__init__()
        # Load weights using the updated API
        base_model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)

        # Mapping intermediate layers to feature names
        # layer1: 24ch, layer2: 48ch, layer3: 576ch (Output of features.12)
        return_nodes = {
            'features.3': 'layer1',
            'features.8': 'layer2',
            'features.12': 'layer3'
        }
        self.extractor = create_feature_extractor(base_model, return_nodes=return_nodes)
        self.out_channels = [24, 48, 576]

    def forward(self, x):
        return self.extractor(x)

class LightweightSR(nn.Module):
    """
    Thermal Super-Resolution Module.
    Upsamples Low-Res Thermal (112x112) to match RGB resolution (224x224).
    """
    def __init__(self, scale_factor=2):
        super(LightweightSR, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.res_block = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1)
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(32, (scale_factor**2) * 1, kernel_size=3, padding=1),
            nn.PixelShuffle(scale_factor)
        )

    def forward(self, x):
        out = self.conv1(x)
        out = out + self.res_block(out)
        return self.upsample(out)

class LearnableProjection(nn.Module):
    """
    Learnable domain bridge: maps single-channel thermal to 3-channel
    pseudo-RGB space using a learned spatial transformation, followed
    by adaptive instance normalization to align statistics with the
    RGB backbone's expected input distribution.
    """
    def __init__(self):
        super().__init__()

        # Step 1: Learn a spatial transformation from 1ch → 3ch.
        # A 3x3 conv here allows the network to learn local texture
        # synthesis — not just per-pixel scaling.
        self.channel_expand = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
        )

        # Step 2: Learnable affine parameters for instance normalization.
        # Initialized to ImageNet mean/std as a sensible prior for the
        # MobileNetV3 backbone.
        self.mu_target = nn.Parameter(torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.sigma_target = nn.Parameter(torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eps = 1e-6

    def forward(self, x_thermal):
        # (B, 1, H, W) → (B, 3, H, W) with learned spatial features
        x = self.channel_expand(x_thermal)

        # Instance normalize the 3-channel output
        mu = x.mean(dim=[2, 3], keepdim=True)
        sigma = x.std(dim=[2, 3], keepdim=True)
        x_normalized = (x - mu) / (sigma + self.eps)

        # Re-scale toward ImageNet statistics (learnable,
        # initialized to ImageNet mean/std as a sensible prior)
        return x_normalized * self.sigma_target + self.mu_target

class SimpleBiFPN(nn.Module):
    """
    Cross-modal Feature Fusion Neck.
    Fuses RGB and Thermal features with learnable weights.
    """
    def __init__(self, in_channels):
        super(SimpleBiFPN, self).__init__()
        self.w = nn.Parameter(torch.ones(2))
        self.epsilon = 1e-5
        self.conv_out = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, feat_rgb, feat_thermal):
        # Weighted normalized fusion
        w_norm = self.w / (torch.sum(self.w) + self.epsilon)
        fused = w_norm[0] * feat_rgb + w_norm[1] * feat_thermal
        return self.conv_out(fused)

class TreescapeFullModel(nn.Module):
    def __init__(self, num_species=4, num_health=3, scale_factor=2):
        super(TreescapeFullModel, self).__init__()
        self.sr_module = LightweightSR(scale_factor=scale_factor)
        self.projection = LearnableProjection()
        self.shared_backbone = MobileNetV3Backbone()

        last_channels = self.shared_backbone.out_channels[-1] # 576 channels
        self.neck = SimpleBiFPN(in_channels=last_channels)

        # Head 1: Tree species identification
        self.species_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(last_channels, 256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_species)
        )

        # Head 2: Health diagnosis
        self.health_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(last_channels, 256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_health)
        )

    def forward(self, x_rgb, x_thermal_lr):
        x_thermal_hr = self.sr_module(x_thermal_lr)
        x_thermal_proj = self.projection(x_thermal_hr)

        feat_rgb = self.shared_backbone(x_rgb)
        feat_th = self.shared_backbone(x_thermal_proj)

        fused_features = self.neck(feat_rgb['layer3'], feat_th['layer3'])

        return self.species_head(fused_features), self.health_head(fused_features)

    @torch.no_grad()
    def predict_with_viz(self, x_rgb, x_thermal_lr):
        self.eval()
        sr_output = self.sr_module(x_thermal_lr)
        proj_output = self.projection(sr_output)

        species_logits, health_logits = self.forward(x_rgb, x_thermal_lr)

        species_probs = torch.softmax(species_logits, dim=1)
        health_probs = torch.softmax(health_logits, dim=1)

        return {
            "species": torch.argmax(species_probs, dim=1),
            "health": torch.argmax(health_probs, dim=1),
            "confidence_health": torch.max(health_probs, dim=1).values,
            "sr_image": sr_output,
            "projected_image": proj_output
        }
