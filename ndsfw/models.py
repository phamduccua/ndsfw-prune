"""Model zoo + definition of prunable "units".

A unit is a triple (producer, bn, consumer) of module names:
    producer conv --(out channels)--> BatchNorm --> ReLU --> consumer conv/linear --(in channels)
Channel c of a unit is removable when its BN pair x_c = (gamma_c, beta_c) is zero: the post-ReLU
activation is then identically 0 and the producer's output filter / the consumer's input slice can be cut
without changing the network function.

The CIFAR architectures replicate Torch-Pruning's `engine/models/cifar/{resnet_tiny,vgg}.py` module-for-module
(same parameter names), so the official DepGraph pretrained checkpoints load without conversion.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

PRETRAINED_URLS = {
    ('cifar10', 'resnet56'): 'https://github.com/VainF/Torch-Pruning/releases/download/v1.1.4/cifar10_resnet56.pth',
    ('cifar100', 'vgg19'): 'https://github.com/VainF/Torch-Pruning/releases/download/v1.1.4/cifar100_vgg19.pth',
}


# ----------------------------------------------------------------------------- CIFAR ResNet (option B shortcut)
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class CifarResNet(nn.Module):
    def __init__(self, depth=56, num_classes=10, widths=(16, 16, 32, 64)):
        super().__init__()
        assert (depth - 2) % 6 == 0
        n = (depth - 2) // 6
        self.inplanes = widths[0]
        self.conv1 = nn.Conv2d(3, widths[0], 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(widths[0])
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(widths[1], n)
        self.layer2 = self._make_layer(widths[2], n, stride=2)
        self.layer3 = self._make_layer(widths[3], n, stride=2)
        self.avgpool = nn.AvgPool2d(8)
        self.fc = nn.Linear(widths[3], num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1); nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers += [BasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        return self.fc(self.avgpool(x).flatten(1))

    def prunable_units(self):
        units = []
        for li in (1, 2, 3):
            for bi, _ in enumerate(getattr(self, f'layer{li}')):
                p = f'layer{li}.{bi}'
                units.append((f'{p}.conv1', f'{p}.bn1', f'{p}.conv2'))
        return units


# ----------------------------------------------------------------------------- CIFAR VGG (Torch-Pruning layout)
VGG_CFG = {
    'vgg11': [[64], [128], [256, 256], [512, 512], [512, 512]],
    'vgg13': [[64, 64], [128, 128], [256, 256], [512, 512], [512, 512]],
    'vgg16': [[64, 64], [128, 128], [256, 256, 256], [512, 512, 512], [512, 512, 512]],
    'vgg19': [[64, 64], [128, 128], [256, 256, 256, 256], [512, 512, 512, 512], [512, 512, 512, 512]],
}


class CifarVGG(nn.Module):
    """VGG-BN for CIFAR as in Torch-Pruning (RepDistiller). Note: for 32x32 inputs pool3 is skipped (as upstream)."""

    def __init__(self, name='vgg19', num_classes=100):
        super().__init__()
        cfg = VGG_CFG[name]
        cin = 3
        for i, block in enumerate(cfg):
            layers = []
            for v in block:
                layers += [nn.Conv2d(cin, v, 3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                cin = v
            setattr(self, f'block{i}', nn.Sequential(*layers[:-1]))
        for i in range(4):
            setattr(self, f'pool{i}', nn.MaxPool2d(2, 2))
        self.pool4 = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, (2.0 / n) ** 0.5)
                if m.bias is not None: m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1); m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01); m.bias.data.zero_()

    def forward(self, x):
        h = x.shape[2]
        x = self.pool0(F.relu(self.block0(x)))
        x = self.pool1(F.relu(self.block1(x)))
        x = self.pool2(F.relu(self.block2(x)))
        x = F.relu(self.block3(x))
        if h == 64:
            x = self.pool3(x)
        x = F.relu(self.block4(x))
        return self.classifier(self.pool4(x).flatten(1))

    def prunable_units(self):
        convs = []  # (conv_name, bn_name) in forward order
        for bi in range(5):
            blk = getattr(self, f'block{bi}')
            for j, m in enumerate(blk):
                if isinstance(m, nn.Conv2d):
                    convs.append((f'block{bi}.{j}', f'block{bi}.{j + 1}'))
        units = []
        for i, (c, b) in enumerate(convs):
            cons = convs[i + 1][0] if i + 1 < len(convs) else 'classifier'
            units.append((c, b, cons))
        return units


# ----------------------------------------------------------------------------- ImageNet ResNet-50 (torchvision)
def imagenet_resnet50(pretrained, tv_weights='V1'):
    import torchvision
    w = getattr(torchvision.models.ResNet50_Weights, f'IMAGENET1K_{tv_weights}') if pretrained else None
    m = torchvision.models.resnet50(weights=w)

    def prunable_units():
        units = []
        for li in (1, 2, 3, 4):
            for bi, _ in enumerate(getattr(m, f'layer{li}')):
                p = f'layer{li}.{bi}'
                units += [(f'{p}.conv1', f'{p}.bn1', f'{p}.conv2'), (f'{p}.conv2', f'{p}.bn2', f'{p}.conv3')]
        return units
    m.prunable_units = prunable_units
    return m


# ----------------------------------------------------------------------------- factory
NUM_CLASSES = {'cifar10': 10, 'cifar100': 100, 'imagenet': 1000}
INPUT_SIZE = {'cifar10': 32, 'cifar100': 32, 'imagenet': 224}


def build_model(arch, dataset, pretrained=False, cache_dir=None, tv_weights='V1'):
    nc = NUM_CLASSES[dataset]
    if arch.startswith('resnet') and dataset.startswith('cifar'):
        model = CifarResNet(int(arch[6:]), nc)
    elif arch.startswith('vgg') and dataset.startswith('cifar'):
        model = CifarVGG(arch, nc)
    elif arch == 'resnet50' and dataset == 'imagenet':
        return imagenet_resnet50(pretrained, tv_weights)
    else:
        raise ValueError(f'unsupported arch/dataset: {arch}/{dataset}')
    if pretrained:
        url = PRETRAINED_URLS.get((dataset, arch))
        if url is None:
            raise ValueError(f'no official pretrained checkpoint for {arch}/{dataset}; train one with method=dense')
        sd = torch.hub.load_state_dict_from_url(url, model_dir=cache_dir, map_location='cpu', progress=False)
        model.load_state_dict(sd)
    return model
