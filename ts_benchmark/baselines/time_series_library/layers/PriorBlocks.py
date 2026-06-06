
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalProjector(nn.Module):
    """Project features from input length to prediction length along the temporal axis."""
    def __init__(self, seq_len, pred_len, channels, hidden_dim=128, dropout=0.1):
        super().__init__()
        hidden_dim = max(hidden_dim, 32)
        self.norm = nn.LayerNorm(channels)
        self.proj = nn.Sequential(
            nn.Linear(seq_len, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pred_len)
        )

    def forward(self, x):
        # x: [B, L, C]
        x = self.norm(x)
        x = x.transpose(1, 2)  # [B, C, L]
        x = self.proj(x)
        return x.transpose(1, 2)  # [B, pred_len, C]


class TrendBranch(nn.Module):
    def __init__(self, seq_len, pred_len, channels, hidden_dim, dropout=0.1):
        super().__init__()
        self.smoother = nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=max(1, channels), bias=False)
        self.mixer = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, channels)
        )
        self.projector = TemporalProjector(seq_len, pred_len, channels, hidden_dim, dropout)

    def forward(self, trend_x):
        x = self.smoother(trend_x.transpose(1, 2)).transpose(1, 2)
        x = x + self.mixer(x)
        return self.projector(x)


class FrequencyBlock(nn.Module):
    """FEDformer-style light frequency prior: keep top-k frequencies and reconstruct."""
    def __init__(self, seq_len, pred_len, channels, top_k=8, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.top_k = top_k
        self.refine = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, channels)
        )
        self.projector = TemporalProjector(seq_len, pred_len, channels, hidden_dim, dropout)

    def forward(self, seasonal_x):
        # seasonal_x: [B, L, C]
        xf = torch.fft.rfft(seasonal_x, dim=1)
        amp = torch.abs(xf)
        k = min(self.top_k, amp.shape[1])
        topk_idx = torch.topk(amp, k=k, dim=1).indices
        mask = torch.zeros_like(xf, dtype=torch.bool)
        mask.scatter_(1, topk_idx, True)
        xf = torch.where(mask, xf, torch.zeros_like(xf))
        x = torch.fft.irfft(xf, n=seasonal_x.shape[1], dim=1)
        x = x + self.refine(x)
        return self.projector(x)


class RegimeBlock(nn.Module):
    """Shift/stationarity prior via local statistics and adaptive gating."""
    def __init__(self, seq_len, pred_len, channels, window=25, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.window = max(3, int(window))
        self.stat_mlp = nn.Sequential(
            nn.Linear(channels * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, channels),
            nn.Sigmoid()
        )
        self.refine = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, channels)
        )
        self.projector = TemporalProjector(seq_len, pred_len, channels, hidden_dim, dropout)

    def _moving_stats(self, x):
        # x: [B, L, C]
        xt = x.transpose(1, 2)
        pad = self.window // 2
        mean = F.avg_pool1d(F.pad(xt, (pad, pad), mode='replicate'), kernel_size=self.window, stride=1)
        sq_mean = F.avg_pool1d(F.pad(xt * xt, (pad, pad), mode='replicate'), kernel_size=self.window, stride=1)
        var = (sq_mean - mean * mean).clamp_min(1e-5)
        return mean.transpose(1, 2), var.transpose(1, 2)

    def forward(self, x):
        mean, var = self._moving_stats(x)
        shift_mean = torch.abs(mean - torch.roll(mean, shifts=1, dims=1))
        shift_var = torch.abs(var - torch.roll(var, shifts=1, dims=1))
        shift_mean[:, 0, :] = 0.0
        shift_var[:, 0, :] = 0.0
        features = torch.cat([x, mean, shift_mean, shift_var], dim=-1)
        gate = self.stat_mlp(features)
        out = gate * x + (1.0 - gate) * (x - mean) / torch.sqrt(var + 1e-5)
        out = out + self.refine(out)
        return self.projector(out)


class TransitionBlock(nn.Module):
    """Transition prior via local derivatives and multi-scale temporal convolutions."""
    def __init__(self, seq_len, pred_len, channels, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.conv_small = nn.Conv1d(channels * 2, hidden_dim, kernel_size=3, padding=1)
        self.conv_large = nn.Conv1d(channels * 2, hidden_dim, kernel_size=5, padding=4, dilation=2)
        self.out = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim * 2, channels, kernel_size=1)
        )
        self.projector = TemporalProjector(seq_len, pred_len, channels, hidden_dim, dropout)

    def forward(self, x):
        dx = x - torch.roll(x, shifts=1, dims=1)
        ddx = dx - torch.roll(dx, shifts=1, dims=1)
        dx[:, 0, :] = 0.0
        ddx[:, :2, :] = 0.0
        feat = torch.cat([dx, ddx], dim=-1).transpose(1, 2)
        h1 = self.conv_small(feat)
        h2 = self.conv_large(feat)
        h = self.out(torch.cat([h1, h2], dim=1)).transpose(1, 2)
        return self.projector(h)


class ChannelCorrelationBlock(nn.Module):
    """Correlation prior via channel self-attention over variables."""
    def __init__(self, seq_len, pred_len, channels, hidden_dim=128, num_heads=4, dropout=0.1):
        super().__init__()
        self.channels = channels
        self.num_heads = max(1, min(num_heads, channels))
        self.input_proj = nn.Linear(seq_len, hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, self.num_heads, dropout=dropout, batch_first=True)
        self.output_proj = nn.Linear(hidden_dim, seq_len)
        self.refine = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, channels)
        )
        self.projector = TemporalProjector(seq_len, pred_len, channels, hidden_dim, dropout)

    def forward(self, x):
        # x: [B, L, C]
        if self.channels <= 1:
            return self.projector(self.refine(x))
        xc = x.transpose(1, 2)  # [B, C, L]
        tokens = self.input_proj(xc)  # [B, C, H]
        corr_tokens, _ = self.attn(tokens, tokens, tokens)
        corr = self.output_proj(corr_tokens).transpose(1, 2)  # [B, L, C]
        corr = corr + self.refine(corr)
        return self.projector(corr)


class FeatureFusionBlock(nn.Module):
    """Sample-adaptive fusion over base forecast and prior branches.

    Notes
    -----
    branch feature dimension and context feature dimension may differ:
    - branch_outputs[i]: [B, L, C_branch]
    - context:           [B, Lc, C_ctx]
    In Autoformer, encoder context usually lives in d_model space, while branch
    outputs live in c_out space. Therefore the gating MLP must read C_ctx rather
    than C_branch.
    """
    def __init__(self, num_branches, channels, context_dim=None, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.num_branches = num_branches
        self.channels = channels
        self.context_dim = channels if context_dim is None else context_dim
        self.weight_net = nn.Sequential(
            nn.Linear(self.context_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_branches)
        )
        self.out_proj = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, channels)
        )

    def forward(self, branch_outputs, context):
        # branch_outputs: list of [B, L, C_branch], context: [B, Lc, C_ctx]
        ctx = context.mean(dim=1)
        weights = torch.softmax(self.weight_net(ctx), dim=-1)  # [B, K]
        fused = torch.zeros_like(branch_outputs[0])
        for i, out in enumerate(branch_outputs):
            fused = fused + out * weights[:, i].view(-1, 1, 1)
        fused = fused + self.out_proj(fused)
        return fused, weights
