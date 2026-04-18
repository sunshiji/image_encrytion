import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNet(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_channels=64):
        super(ConvNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.BatchNorm2d(hidden_channels)
        self.norm2 = nn.BatchNorm2d(hidden_channels)

    def forward(self, x):
        x = F.relu(self.norm1(self.conv1(x)))
        x = F.relu(self.norm2(self.conv2(x)))
        x = self.conv3(x)
        return x


class AffineCouplingLayer(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, reverse=False, key_channels=32):
        super(AffineCouplingLayer, self).__init__()
        self.reverse = reverse
        self.in_channels = in_channels
        self.half_channels = in_channels // 2
        self.remaining_channels = in_channels - self.half_channels
        self.key_channels = key_channels
        
        self.scale_net = ConvNet(
            in_channels=self.half_channels,
            out_channels=self.remaining_channels,
            hidden_channels=hidden_channels
        )
        self.translate_net = ConvNet(
            in_channels=self.half_channels,
            out_channels=self.remaining_channels,
            hidden_channels=hidden_channels
        )
        
        self.key_transform = nn.Sequential(
            nn.Conv2d(key_channels, self.half_channels, kernel_size=1),
            nn.Tanh()
        )

    def forward(self, x, key=None):
        if self.reverse:
            return self.inverse(x, key)
        
        x1, x2 = x[:, :self.half_channels, :, :], x[:, self.half_channels:, :, :]
        
        if key is not None:
            key_transformed = self.key_transform(key)
            key_expanded = key_transformed.expand_as(x1)
            x1 = x1 + key_expanded
        
        scale = torch.tanh(self.scale_net(x1)) * 2
        translate = self.translate_net(x1)
        
        x2 = x2 * torch.exp(scale) + translate
        
        return torch.cat([x1, x2], dim=1)

    def inverse(self, x, key=None):
        x1, x2 = x[:, :self.half_channels, :, :], x[:, self.half_channels:, :, :]
        
        if key is not None:
            key_transformed = self.key_transform(key)
            key_expanded = key_transformed.expand_as(x1)
            x1 = x1 + key_expanded
        
        scale = torch.tanh(self.scale_net(x1)) * 2
        translate = self.translate_net(x1)
        
        x2 = (x2 - translate) * torch.exp(-scale)
        
        return torch.cat([x1, x2], dim=1)


class PermutationLayer(nn.Module):
    def __init__(self, in_channels, reverse=False):
        super(PermutationLayer, self).__init__()
        self.in_channels = in_channels
        self.reverse = reverse
        
        self.register_buffer('perm', torch.randperm(in_channels))
        self.register_buffer('inv_perm', torch.argsort(self.perm))

    def forward(self, x, key=None):
        if self.reverse:
            return self.inverse(x, key)
        
        return x[:, self.perm, :, :]

    def inverse(self, x, key=None):
        return x[:, self.inv_perm, :, :]


class InvertibleBlock(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, reverse=False, key_channels=32):
        super(InvertibleBlock, self).__init__()
        self.reverse = reverse
        
        self.coupling1 = AffineCouplingLayer(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            reverse=False,
            key_channels=key_channels
        )
        self.permutation = PermutationLayer(
            in_channels=in_channels,
            reverse=False
        )
        self.coupling2 = AffineCouplingLayer(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            reverse=False,
            key_channels=key_channels
        )

    def forward(self, x, key=None):
        if self.reverse:
            return self.inverse(x, key)
        
        x = self.coupling1(x, key)
        x = self.permutation(x, key)
        x = self.coupling2(x, key)
        return x

    def inverse(self, x, key=None):
        x = self.coupling2.inverse(x, key)
        x = self.permutation.inverse(x, key)
        x = self.coupling1.inverse(x, key)
        return x


class InvertibleNeuralNetwork(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=64, num_blocks=4, key_channels=32):
        super(InvertibleNeuralNetwork, self).__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_blocks = num_blocks
        self.key_channels = key_channels
        
        self.blocks = nn.ModuleList([
            InvertibleBlock(
                in_channels=in_channels,
                hidden_channels=hidden_channels,
                reverse=False,
                key_channels=key_channels
            ) for _ in range(num_blocks)
        ])
        
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, key=None):
        for block in self.blocks:
            x = block(x, key)
        return x

    def inverse(self, x, key=None):
        for block in reversed(self.blocks):
            x = block.inverse(x, key)
        return x

    def encrypt(self, image_tensor, key_tensor=None):
        return self.forward(image_tensor, key_tensor)

    def decrypt(self, encrypted_tensor, key_tensor=None):
        return self.inverse(encrypted_tensor, key_tensor)
