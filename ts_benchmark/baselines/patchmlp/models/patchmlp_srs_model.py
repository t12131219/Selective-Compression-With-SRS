import torch
import torch.nn as nn

from ts_benchmark.baselines.patchmlp.models.patchmlp_model import (
    Encoder,
    series_decomp,
)
from ts_benchmark.baselines.srsnet.layers.SRS import SRS


class SRSEmbLayer(nn.Module):
    def __init__(
        self,
        patch_len,
        patch_step,
        seq_len,
        d_model,
        dropout,
        hidden_size,
        alpha,
        pos,
    ):
        super().__init__()
        self.srs = SRS(
            d_model,
            patch_len,
            patch_step,
            seq_len,
            dropout,
            hidden_size,
            alpha,
            pos,
        )
        patch_num = self.srs.patch_num
        self.flatten = nn.Flatten(start_dim=-2)
        self.projection = nn.Linear(patch_num * d_model, d_model)

    def forward(self, x):
        batch_size = x.shape[0]
        enc_out, n_vars = self.srs(x)
        enc_out = enc_out.reshape(batch_size, n_vars, enc_out.shape[-2], enc_out.shape[-1])
        enc_out = self.flatten(enc_out)
        return self.projection(enc_out)


class SRSEmb(nn.Module):
    def __init__(self, seq_len, d_model, dropout, hidden_size, alpha, pos):
        super().__init__()
        patch_lens = [min(patch_len, seq_len) for patch_len in [48, 24, 12, 6]]
        branch_dim = d_model // len(patch_lens)
        self.layers = nn.ModuleList(
            [
                SRSEmbLayer(
                    patch_len,
                    max(1, patch_len // 2),
                    seq_len,
                    branch_dim,
                    dropout,
                    hidden_size,
                    alpha,
                    pos,
                )
                for patch_len in patch_lens
            ]
        )

    def forward(self, x):
        return torch.cat([layer(x) for layer in self.layers], dim=-1)


class PatchMLP_SRSModel(nn.Module):
    def __init__(self, configs):
        super(PatchMLP_SRSModel, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm

        hidden_size = getattr(configs, "srs_hidden_size", configs.d_model)
        alpha = getattr(configs, "srs_alpha", 2.0)
        dropout = getattr(configs, "srs_dropout", configs.dropout)
        pos = getattr(configs, "srs_pos", True)

        self.decompsition = series_decomp(13)
        self.emb = SRSEmb(configs.seq_len, configs.d_model, dropout, hidden_size, alpha, pos)
        self.seasonal_layers = nn.ModuleList(
            [Encoder(configs.d_model, configs.enc_in) for _ in range(configs.e_layers)]
        )
        self.trend_layers = nn.ModuleList(
            [Encoder(configs.d_model, configs.enc_in) for _ in range(configs.e_layers)]
        )
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            x_enc /= stdev

        x = x_enc.permute(0, 2, 1)
        x = self.emb(x)
        seasonal_init, trend_init = self.decompsition(x)

        for mod in self.seasonal_layers:
            seasonal_init = mod(seasonal_init)
        for mod in self.trend_layers:
            trend_init = mod(trend_init)

        x = seasonal_init + trend_init
        dec_out = self.projector(x).permute(0, 2, 1)

        if self.use_norm:
            dec_out = dec_out * (
                stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            )
            dec_out = dec_out + (
                means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            )

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc)
        return dec_out[:, -self.pred_len :, :]
