"""
Neural Network Models
======================
- Generator:              Noise + class label → synthetic cell image (128×128)
- MultiScaleDiscriminator: Image → real/fake + class prediction (two scales)
- PatchDiscriminator:      Single-scale patch discriminator with minibatch stddev
- Reconstructor:           Synthetic image → class prediction (proves identity)
"""
import torch
import torch.nn as nn


class Generator(nn.Module):
    """FCGAN-style Generator with StyleGAN-inspired intermediate noise injection.
    
    Removed Dropout for training stability. 
    Using per-layer noise for stochastic texture variation.
    """
    def __init__(self, z_dim, num_classes, img_channels, features):
        super().__init__()
        self.label_embed = nn.Embedding(num_classes, z_dim)

        # 4x4 -> 8x8
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(z_dim * 2, features*16, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(features*16, affine=True),
            nn.ReLU(inplace=True)
        )
        # 8x8 -> 16x16
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(features*16, features*8, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(features*8, affine=True),
            nn.ReLU(inplace=True)
        )
        # 16x16 -> 32x32
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(features*8, features*4, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(features*4, affine=True),
            nn.ReLU(inplace=True)
        )
        # 32x32 -> 64x64
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(features*4, features*2, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(features*2, affine=True),
            nn.ReLU(inplace=True)
        )
        # 64x64 -> 128x128
        self.final = nn.Sequential(
            nn.ConvTranspose2d(features*2, img_channels, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, z, labels):
        embed = self.label_embed(labels).unsqueeze(2).unsqueeze(3)
        embed = embed.expand(-1, -1, z.size(2), z.size(3))
        x = torch.cat([z, embed], dim=1)
        
        x = self.up1(x)
        # Intermediate noise injection (StyleGAN-style) for texture diversity
        # Small amplitude (0.02) to avoid structural artifacts
        x = x + torch.randn_like(x) * 0.02 
        
        x = self.up2(x)
        x = x + torch.randn_like(x) * 0.02
        
        x = self.up3(x)
        x = x + torch.randn_like(x) * 0.01  # Finer noise at higher res
        
        x = self.up4(x)
        return self.final(x)


class MultiScaleDiscriminator(nn.Module):
    """DSGAN Multi-Scale Discriminator with Mini-batch Standard Deviation for diversity."""
    def __init__(self, img_channels, num_classes, features):
        super().__init__()
        # Scale 1: 128x128
        self.scale1 = PatchDiscriminator(img_channels, num_classes, features)
        # Scale 2: 64x64
        self.scale2 = PatchDiscriminator(img_channels, num_classes, features)
        self.down = nn.AvgPool2d(3, stride=2, padding=[1, 1], count_include_pad=False)

    def forward(self, x):
        return self.scale1(x), self.scale2(self.down(x))


class PatchDiscriminator(nn.Module):
    """PatchGAN with Minibatch Standard Deviation (last layer) for diversity."""
    def __init__(self, img_channels, num_classes, features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, features, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(features, features*2, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(features*2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(features*2, features*4, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(features*4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(features*4, features*8, 4, 1, 1, bias=False),
            nn.InstanceNorm2d(features*8),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Minibatch StdDev logic will be applied in forward() before these heads:
        self.validity_head = nn.Conv2d(features*8 + 1, 1, 4, 1, 1)
        self.class_head = nn.Conv2d(features*8 + 1, num_classes, 4, 1, 1)

    def forward(self, x):
        features = self.net(x)
        
        # Mini-batch Standard Deviation Layer
        # Helps discriminator detect if all images in batch are too similar
        batch, channel, height, width = features.shape
        std = torch.std(features, dim=0, keepdim=True).mean().expand(batch, 1, height, width)
        features_with_std = torch.cat([features, std], dim=1)
        
        return self.validity_head(features_with_std), self.class_head(features_with_std).view(batch, -1)


class Reconstructor(nn.Module):
    """Auxiliary Reconstructor: x -> y (proves synthetic image contains class info)."""
    def __init__(self, img_channels, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(img_channels, 32, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)
