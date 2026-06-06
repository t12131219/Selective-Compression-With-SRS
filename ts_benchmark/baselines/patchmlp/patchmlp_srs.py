import torch

from ts_benchmark.baselines.deep_forecasting_model_base import DeepForecastingModelBase
from ts_benchmark.baselines.patchmlp.patchmlp import MODEL_HYPER_PARAMS
from ts_benchmark.baselines.patchmlp.models.patchmlp_srs_model import PatchMLP_SRSModel


SRS_MODEL_HYPER_PARAMS = {
    **MODEL_HYPER_PARAMS,
    "srs_alpha": 2.0,
    "srs_dropout": 0.0,
    "srs_hidden_size": 256,
    "srs_pos": True,
}


class PatchMLP_SRS(DeepForecastingModelBase):
    def __init__(self, **kwargs):
        super(PatchMLP_SRS, self).__init__(SRS_MODEL_HYPER_PARAMS, **kwargs)

    @property
    def model_name(self):
        return "PatchMLP_SRS"

    def _init_model(self):
        return PatchMLP_SRSModel(self.config)

    def _process(self, input, target, input_mark, target_mark):
        dec_inp = torch.zeros_like(target[:, -self.config.pred_len :, :]).float()
        dec_inp = (
            torch.cat([target[:, : self.config.label_len, :], dec_inp], dim=1)
            .float()
            .to(input.device)
        )
        if self.config.use_amp == 1:
            with torch.cuda.amp.autocast():
                if self.config.output_attention == 1:
                    outputs = self.model(input, input_mark, dec_inp, target_mark)[0]
                else:
                    outputs = self.model(input, input_mark, dec_inp, target_mark)
                outputs = outputs[:, -self.config.pred_len :, :]
        else:
            if self.config.output_attention:
                outputs = self.model(input, input_mark, dec_inp, target_mark)[0]
            else:
                outputs = self.model(input, input_mark, dec_inp, target_mark)

        return {"output": outputs}
