"""Formal 14-channel, 50-class SE-BiGRU architecture."""
import torch
import torch.nn as nn


class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SE_BiGRU2(nn.Module):
    def __init__(self, input_size=14, gesture_num=50, reduction=2):
        super().__init__()
        self.hidden_dim = 64
        self.gru = nn.GRU(input_size, self.hidden_dim, batch_first=True,
                          num_layers=2, bidirectional=True, dropout=0.4)
        self.ln_gru = nn.LayerNorm(self.hidden_dim * 2)
        self.fc1 = nn.Linear(self.hidden_dim * 2, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc = nn.Linear(512, gesture_num)
        self.ReLU = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.se_layer = SELayer(input_size, reduction=reduction)

    def forward(self, x):
        se_input = x.permute(0, 2, 1).unsqueeze(-1)
        hidden_se = self.se_layer.to(x.device)(se_input)
        x_se = hidden_se.squeeze(-1).permute(0, 2, 1)
        _, hidden = self.gru(x_se)
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        hidden = self.ln_gru(hidden)
        hidden = self.dropout(self.ReLU(self.bn1(self.fc1(hidden))))
        hidden = self.dropout(self.ReLU(self.bn2(self.fc2(hidden))))
        return self.fc(hidden)
