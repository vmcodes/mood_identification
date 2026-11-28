"""Step 1.18: models. Mini-Xception now; ResNet-18 and MobileNetV2 are added on Day 2.

Mini-Xception follows Arriaga et al. 2017 (Paper 2) as implemented in the authors' public code
(oarriaga/face_classification, `mini_XCEPTION`):
  conv3x3(8) -> BN -> ReLU -> conv3x3(8) -> BN -> ReLU        (no padding)
  4 residual modules with 16, 32, 64, 128 filters:
      main     : sepconv3x3 -> BN -> ReLU -> sepconv3x3 -> BN -> maxpool 3x3 stride 2
      shortcut : conv1x1 stride 2 -> BN
      output   : main + shortcut
  conv3x3(num_classes) -> global average pooling -> logits (softmax is applied in the loss / at prediction time)
sepconv = depthwise 3x3 followed by pointwise 1x1. The structure must still be compared with Figure 3 of the paper.
"""
import torch
import torch.nn as nn


class SeparableConv2d(nn.Module):
    """Depthwise 3x3 (one filter per channel) followed by pointwise 1x1 (mixes channels)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.depthwise = nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False)
        self.pointwise = nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ResidualModule(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=2, bias=False), nn.BatchNorm2d(cout))
        self.main = nn.Sequential(
            SeparableConv2d(cin, cout), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            SeparableConv2d(cout, cout), nn.BatchNorm2d(cout),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

    def forward(self, x):
        return self.main(x) + self.shortcut(x)


class MiniXception(nn.Module):
    def __init__(self, num_classes=7, in_channels=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, bias=False), nn.BatchNorm2d(8), nn.ReLU(inplace=True),
            nn.Conv2d(8, 8, 3, bias=False), nn.BatchNorm2d(8), nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(ResidualModule(8, 16), ResidualModule(16, 32),
                                    ResidualModule(32, 64), ResidualModule(64, 128))
        self.head = nn.Conv2d(128, num_classes, 3, padding=1)
        for m in self.modules():                       # Glorot (Xavier) init, as Keras does by default
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.head(self.blocks(self.stem(x)))
        return x.mean(dim=(2, 3))                      # global average pooling -> (B, num_classes)


def resnet18_fer(pretrained=True):
    """torchvision ResNet-18 (ImageNet weights) with a 7-class head. Standard layers kept; input 3x64x64."""
    import torchvision
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.resnet18(weights=w)
    m.fc = nn.Linear(m.fc.in_features, 7)
    return m


def mobilenetv2_fer(pretrained=True):
    """torchvision MobileNetV2 (ImageNet weights) with a 7-class head. Input 3x64x64."""
    import torchvision
    w = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.mobilenet_v2(weights=w)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 7)
    return m


# name -> (builder, input channels expected by the model)
MODELS = {
    "mini_xception": (lambda: MiniXception(7, 1), 1),
    "resnet18": (resnet18_fer, 3),
    "mbv2": (mobilenetv2_fer, 3),
}


def build_model(name):
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}'; available: {sorted(MODELS)}")
    return MODELS[name][0]()


def input_channels(name):
    return MODELS[name][1]


if __name__ == "__main__":
    m = MiniXception()
    n = sum(p.numel() for p in m.parameters())
    n_bn_buffers = sum(b.numel() for name, b in m.named_buffers() if "running" in name)
    print(f"Mini-Xception: {n:,} learned parameters (+{n_bn_buffers:,} batch-norm running statistics) — paper says ~60,000")
    x = torch.randn(2, 1, 64, 64)
    print("output shape:", tuple(m(x).shape))
    h = m.stem(x); print("after stem:", tuple(h.shape))
    for i, b in enumerate(m.blocks, 1):
        h = b(h); print(f"after module {i}:", tuple(h.shape))
    print("after head conv:", tuple(m.head(h).shape))
