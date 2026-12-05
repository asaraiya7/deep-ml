import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()

        if in_channels == out_channels and stride == 1:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False), nn.BatchNorm2d(out_channels))

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        

    def forward(self, x):
        # TODO: conv1 -> bn1 -> relu -> conv2 -> bn2 -> add shortcut -> relu
        
        # Block 1 
        x_out = self.relu(self.bn1(self.conv1(x)))
        
        # Block 2 with residual add
        x_out = self.bn2(self.conv2(x_out))
        # Applying shortcut connection 
        x_out = self.relu(x_out + self.shortcut(x))

        return x_out 
