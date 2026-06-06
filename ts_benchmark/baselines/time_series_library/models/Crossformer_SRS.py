from ts_benchmark.baselines.srsnet.layers.SRS import SRS
from ts_benchmark.baselines.time_series_library.models.Crossformer import Crossformer


class Crossformer_SRS(Crossformer):
    """
    Crossformer with SRS replacing the segment value embedding.
    """

    def __init__(self, configs):
        super(Crossformer_SRS, self).__init__(configs)

        hidden_size = getattr(configs, "srs_hidden_size", configs.d_model)
        alpha = getattr(configs, "srs_alpha", 2.0)
        dropout = getattr(configs, "srs_dropout", 0.0)
        pos = getattr(configs, "srs_pos", False)

        self.enc_value_embedding = SRS(
            configs.d_model,
            self.seg_len,
            self.seg_len,
            configs.seq_len,
            dropout,
            hidden_size,
            alpha,
            pos,
        )
