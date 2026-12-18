"""Backbones. SmallCNN is the pilot network; ResNet18(nf=20) is the reduced ResNet-18 of Lopez-Paz & Ranzato
(GEM) and Chaudhry et al. (tiny episodic memories); ResNet18(nf=64) is the standard CIFAR ResNet-18."""
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """6 layers (4 conv + 2 fully connected), ~0.29 M parameters; the 54-unit hidden layer is the feature space."""

    def __init__(self, n_classes=10, hidden=54):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        self.features = nn.Sequential(*block(3, 32), *block(32, 32), nn.MaxPool2d(2),
                                      *block(32, 64), *block(64, 64), nn.MaxPool2d(2),
                                      nn.Flatten(), nn.Linear(64 * 8 * 8, hidden), nn.ReLU(inplace=True))
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x, return_feat=False):
        f = self.features(x)
        out = self.head(f)
        return (out, f) if return_feat else out


class BasicBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(o)
        self.short = nn.Sequential()
        if stride != 1 or i != o:
            self.short = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        out = F.relu(self.b1(self.c1(x)))
        out = self.b2(self.c2(out))
        return F.relu(out + self.short(x))


class ResNet18(nn.Module):
    """CIFAR ResNet-18 (3x3 stem, no max-pool). nf=20: reduced version (~1.1 M parameters, 160-d features);
    nf=64: standard (~11.2 M parameters, 512-d features)."""

    def __init__(self, n_classes=100, nf=20):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, nf, 3, 1, 1, bias=False), nn.BatchNorm2d(nf), nn.ReLU(inplace=True))
        layers, i = [], nf
        for o, s in ((nf, 1), (2 * nf, 2), (4 * nf, 2), (8 * nf, 2)):
            layers += [BasicBlock(i, o, s), BasicBlock(o, o, 1)]
            i = o
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(8 * nf, n_classes)

    def forward(self, x, return_feat=False):
        f = F.adaptive_avg_pool2d(self.layers(self.stem(x)), 1).flatten(1)
        out = self.head(f)
        return (out, f) if return_feat else out


def build_model(name, n_classes):
    if name == 'smallcnn':
        return SmallCNN(n_classes)
    if name == 'resnet18_reduced':
        return ResNet18(n_classes, nf=20)
    if name == 'resnet18':
        return ResNet18(n_classes, nf=64)
    raise ValueError(name)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def inference_copy(model):
    """Eval-mode copy with every BatchNorm folded into the preceding convolution (same outputs, faster
    inference on CPU). Used for scoring, feature extraction and evaluation; training uses the original."""
    import copy
    import torch
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    m = copy.deepcopy(model).eval()
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, nn.Sequential):
                kids = list(mod._modules.items())
                for (n1, a), (n2, b) in zip(kids, kids[1:]):
                    if isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d):
                        mod._modules[n1] = fuse_conv_bn_eval(a, b)
                        mod._modules[n2] = nn.Identity()
            if isinstance(mod, BasicBlock):
                mod.c1, mod.b1 = fuse_conv_bn_eval(mod.c1, mod.b1), nn.Identity()
                mod.c2, mod.b2 = fuse_conv_bn_eval(mod.c2, mod.b2), nn.Identity()
    return m
