import torch
import torch.nn as nn

from ts_benchmark.baselines.srsnet.layers.SRS import SRS
from ts_benchmark.baselines.xpatch.layers.decomp import DECOMP
from ts_benchmark.baselines.xpatch.layers.revin import RevIN


class NetworkSRS(nn.Module):
    def __init__(
        self,
        seq_len,
        pred_len,
        patch_len,
        stride,
        srs_dropout,
        srs_hidden_size,
        srs_alpha,
        srs_pos,
    ):
        super(NetworkSRS, self).__init__()
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.dim = patch_len * patch_len

        self.srs_embedding = SRS(
            self.dim,
            patch_len,
            stride,
            seq_len,
            srs_dropout,
            srs_hidden_size,
            srs_alpha,
            srs_pos,
        )
        self.patch_num = self.srs_embedding.patch_num

        self.gelu1 = nn.GELU()
        self.bn1 = nn.BatchNorm1d(self.patch_num)
        self.conv1 = nn.Conv1d(
            self.patch_num, self.patch_num, patch_len, patch_len, groups=self.patch_num
        )
        self.gelu2 = nn.GELU()
        self.bn2 = nn.BatchNorm1d(self.patch_num)
        self.fc2 = nn.Linear(self.dim, patch_len)
        self.conv2 = nn.Conv1d(self.patch_num, self.patch_num, 1, 1)
        self.gelu3 = nn.GELU()
        self.bn3 = nn.BatchNorm1d(self.patch_num)
        self.flatten1 = nn.Flatten(start_dim=-2)
        self.fc3 = nn.Linear(self.patch_num * patch_len, pred_len * 2)
        self.gelu4 = nn.GELU()
        self.fc4 = nn.Linear(pred_len * 2, pred_len)

        self.fc5 = nn.Linear(seq_len, pred_len * 4)
        self.avgpool1 = nn.AvgPool1d(kernel_size=2)
        self.ln1 = nn.LayerNorm(pred_len * 2)
        self.fc6 = nn.Linear(pred_len * 2, pred_len)
        self.avgpool2 = nn.AvgPool1d(kernel_size=2)
        self.ln2 = nn.LayerNorm(pred_len // 2)
        self.fc7 = nn.Linear(pred_len // 2, pred_len)
        self.fc8 = nn.Linear(pred_len * 2, pred_len)

    def forward(self, s, t):
        s = s.permute(0, 2, 1)
        t = t.permute(0, 2, 1)

        batch_size, channels, input_size = s.shape
        s, _ = self.srs_embedding(s)
        t = torch.reshape(t, (batch_size * channels, input_size))

        s = self.gelu1(s)
        s = self.bn1(s)
        res = s

        s = self.conv1(s)
        s = self.gelu2(s)
        s = self.bn2(s)

        res = self.fc2(res)
        s = s + res

        s = self.conv2(s)
        s = self.gelu3(s)
        s = self.bn3(s)

        s = self.flatten1(s)
        s = self.fc3(s)
        s = self.gelu4(s)
        s = self.fc4(s)

        t = self.fc5(t)
        t = self.avgpool1(t)
        t = self.ln1(t)
        t = self.fc6(t)
        t = self.avgpool2(t)
        t = self.ln2(t)
        t = self.fc7(t)

        x = torch.cat((s, t), dim=1)
        x = self.fc8(x)
        x = torch.reshape(x, (batch_size, channels, self.pred_len))
        return x.permute(0, 2, 1)


class xPatch_SRSModel(nn.Module):
    def __init__(self, configs):
        super(xPatch_SRSModel, self).__init__()

        seq_len = configs.seq_len
        pred_len = configs.pred_len
        c_in = configs.enc_in

        self.revin = configs.revin
        self.revin_layer = RevIN(c_in, affine=True, subtract_last=False)
        self.ma_type = configs.ma_type
        self.decomp = DECOMP(self.ma_type, configs.alpha, configs.beta)
        self.net = NetworkSRS(
            seq_len,
            pred_len,
            configs.patch_len,
            configs.stride,
            getattr(configs, "srs_dropout", 0.0),
            getattr(configs, "srs_hidden_size", 64),
            getattr(configs, "srs_alpha", 2.0),
            getattr(configs, "srs_pos", True),
        )

    def forward(self, x):
        if self.revin:
            x = self.revin_layer(x, "norm")

        if self.ma_type == "reg":
            x = self.net(x, x)
        else:
            seasonal_init, trend_init = self.decomp(x)
            x = self.net(seasonal_init, trend_init)

        if self.revin:
            x = self.revin_layer(x, "denorm")

        return x
