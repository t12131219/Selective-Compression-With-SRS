import math

from ts_benchmark.baselines.srsnet.layers.SRS import SRS
from ts_benchmark.baselines.time_series_library.models.PatchTST import (
    FlattenHead,
    PatchTST,
)


class PatchTST_SRS(PatchTST):
    """
    PatchTST with SRS plugged into the patch embedding position.
    """

    def __init__(self, config):
        super(PatchTST_SRS, self).__init__(config)

        hidden_size = getattr(config, "srs_hidden_size", config.d_model)
        alpha = getattr(config, "srs_alpha", 2.0)
        pos = getattr(config, "srs_pos", True)
        dropout = getattr(config, "srs_dropout", config.dropout)

        self.patch_embedding = SRS(
            config.d_model,
            self.patch_len,
            self.stride,
            config.seq_len,
            dropout,
            hidden_size,
            alpha,
            pos,
        )

        self.head_nf = config.d_model * (
            math.ceil((config.seq_len - self.patch_len) / self.stride) + 1
        )
        if (
            self.task_name == "long_term_forecast"
            or self.task_name == "short_term_forecast"
        ):
            self.head = FlattenHead(
                config.enc_in,
                self.head_nf,
                config.pred_len,
                head_dropout=config.dropout,
            )
        elif self.task_name == "imputation" or self.task_name == "anomaly_detection":
            self.head = FlattenHead(
                config.enc_in,
                self.head_nf,
                config.seq_len,
                head_dropout=config.dropout,
            )
        elif self.task_name == "classification":
            self.projection = self.projection.__class__(
                self.head_nf * config.enc_in, config.num_class
            )
