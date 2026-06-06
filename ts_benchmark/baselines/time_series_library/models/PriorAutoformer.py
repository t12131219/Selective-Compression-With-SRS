
import torch
import torch.nn as nn
from ..layers.Embed import DataEmbedding_wo_pos
from ..layers.AutoCorrelation import AutoCorrelation, AutoCorrelationLayer
from ..layers.Autoformer_EncDec import Encoder, Decoder, EncoderLayer, DecoderLayer, my_Layernorm, series_decomp
from ..layers.PriorBlocks import (
    TrendBranch,
    FrequencyBlock,
    RegimeBlock,
    TransitionBlock,
    ChannelCorrelationBlock,
    FeatureFusionBlock,
)


class PriorAutoformer(nn.Module):
    """
    PriorAutoformer:
    Autoformer backbone + structure-prior branches.

    Branches
    --------
    1) trend branch
    2) seasonality / frequency branch
    3) shift / stationarity branch
    4) transition branch
    5) correlation branch
    6) adaptive fusion block
    """
    def __init__(self, configs):
        super(PriorAutoformer, self).__init__()
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention
        self.channels = configs.c_out

        # feature flags
        self.use_trend_branch = getattr(configs, 'use_trend_branch', True)
        self.use_freq_branch = getattr(configs, 'use_freq_branch', True)
        self.use_regime_branch = getattr(configs, 'use_regime_branch', True)
        self.use_transition_branch = getattr(configs, 'use_transition_branch', True)
        self.use_corr_branch = getattr(configs, 'use_corr_branch', True)

        kernel_size = configs.moving_avg
        self.decomp = series_decomp(kernel_size)

        self.enc_embedding = DataEmbedding_wo_pos(configs.enc_in, configs.d_model, configs.embed, configs.freq,
                                                  configs.dropout)
        self.dec_embedding = DataEmbedding_wo_pos(configs.dec_in, configs.d_model, configs.embed, configs.freq,
                                                  configs.dropout)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(False, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    moving_avg=configs.moving_avg,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=my_Layernorm(configs.d_model)
        )

        self.decoder = Decoder(
            [
                DecoderLayer(
                    AutoCorrelationLayer(
                        AutoCorrelation(True, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=False),
                        configs.d_model, configs.n_heads),
                    AutoCorrelationLayer(
                        AutoCorrelation(False, configs.factor, attention_dropout=configs.dropout,
                                        output_attention=False),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.c_out,
                    configs.d_ff,
                    moving_avg=configs.moving_avg,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.d_layers)
            ],
            norm_layer=my_Layernorm(configs.d_model),
            projection=nn.Linear(configs.d_model, configs.c_out, bias=True)
        )

        hidden_dim = max(getattr(configs, 'prior_hidden_dim', configs.d_model // 2), 32)
        self.trend_branch = TrendBranch(self.seq_len, self.pred_len, configs.c_out, hidden_dim, configs.dropout)
        self.freq_branch = FrequencyBlock(self.seq_len, self.pred_len, configs.c_out,
                                          top_k=getattr(configs, 'freq_topk', 8),
                                          hidden_dim=hidden_dim,
                                          dropout=configs.dropout)
        self.regime_branch = RegimeBlock(self.seq_len, self.pred_len, configs.c_out,
                                         window=getattr(configs, 'regime_window', configs.moving_avg),
                                         hidden_dim=hidden_dim,
                                         dropout=configs.dropout)
        self.transition_branch = TransitionBlock(self.seq_len, self.pred_len, configs.c_out,
                                                 hidden_dim=hidden_dim,
                                                 dropout=configs.dropout)
        self.corr_branch = ChannelCorrelationBlock(self.seq_len, self.pred_len, configs.c_out,
                                                   hidden_dim=hidden_dim,
                                                   num_heads=getattr(configs, 'corr_heads', configs.n_heads),
                                                   dropout=configs.dropout)

        # base forecast + 5 prior branches
        self.fusion_block = FeatureFusionBlock(num_branches=6,
                                               channels=configs.c_out,
                                               context_dim=configs.d_model,
                                               hidden_dim=hidden_dim,
                                               dropout=configs.dropout)
        self.fusion_projection = nn.Linear(configs.c_out, configs.c_out)
        self.last_branch_weights = None

    def _backbone_forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                           enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        mean = torch.mean(x_enc, dim=1, keepdim=True).repeat(1, self.pred_len, 1)
        zeros = torch.zeros([x_dec.shape[0], self.pred_len, x_dec.shape[2]], device=x_enc.device)
        seasonal_init, trend_init = self.decomp(x_enc)

        trend_init_dec = torch.cat([trend_init[:, -self.label_len:, :], mean], dim=1)
        seasonal_init_dec = torch.cat([seasonal_init[:, -self.label_len:, :], zeros], dim=1)

        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(seasonal_init_dec, x_mark_dec)
        seasonal_part, trend_part = self.decoder(dec_out, enc_out, x_mask=dec_self_mask,
                                                 cross_mask=dec_enc_mask, trend=trend_init_dec)
        base_out = trend_part + seasonal_part
        return base_out[:, -self.pred_len:, :], attns, seasonal_init, trend_init, enc_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        base_out, attns, seasonal_src, trend_src, enc_context = self._backbone_forecast(
            x_enc, x_mark_enc, x_dec, x_mark_dec,
            enc_self_mask=enc_self_mask,
            dec_self_mask=dec_self_mask,
            dec_enc_mask=dec_enc_mask,
        )

        branch_outputs = [base_out]

        trend_out = self.trend_branch(trend_src) if self.use_trend_branch else torch.zeros_like(base_out)
        freq_out = self.freq_branch(seasonal_src) if self.use_freq_branch else torch.zeros_like(base_out)
        regime_out = self.regime_branch(x_enc) if self.use_regime_branch else torch.zeros_like(base_out)
        transition_out = self.transition_branch(x_enc) if self.use_transition_branch else torch.zeros_like(base_out)
        corr_out = self.corr_branch(x_enc) if self.use_corr_branch else torch.zeros_like(base_out)

        branch_outputs.extend([trend_out, freq_out, regime_out, transition_out, corr_out])
        fused, weights = self.fusion_block(branch_outputs, enc_context)
        self.last_branch_weights = weights.detach()
        out = self.fusion_projection(fused)

        if self.output_attention:
            return out[:, -self.pred_len:, :], attns
        return out[:, -self.pred_len:, :]
