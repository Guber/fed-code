import torch
import torch.nn as nn


cfg = {
    "VGG11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "VGG13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "VGG16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
    "VGG19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}


def _choose_gn_groups(num_channels: int, max_groups: int = 32) -> int:
    """
    Choose a GroupNorm group count that divides num_channels.
    Starts from min(max_groups, num_channels) and searches downward.
    """
    g = min(max_groups, num_channels)
    while g > 1 and (num_channels % g != 0):
        g -= 1
    return g


class VGG(nn.Module):
    """
    VGG-style network for CIFAR-10 using GroupNorm instead of BatchNorm
    (better behaved in FL, no running stats buffers).
    """
    def __init__(self, vgg_name: str, num_classes: int = 10, gn_max_groups: int = 32):
        super().__init__()
        if vgg_name not in cfg:
            raise ValueError(f"Unknown VGG variant '{vgg_name}'. Available: {list(cfg.keys())}")

        self.gn_max_groups = gn_max_groups
        self.features = self._make_layers(cfg[vgg_name])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        out = self.features(x)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out

    def _make_layers(self, config_list):
        layers = []
        in_channels = 3
        for v in config_list:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                groups = _choose_gn_groups(v, self.gn_max_groups)
                layers.extend([
                    nn.Conv2d(in_channels, v, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=groups, num_channels=v),
                    nn.ReLU(inplace=True),
                ])
                in_channels = v
        return nn.Sequential(*layers)
