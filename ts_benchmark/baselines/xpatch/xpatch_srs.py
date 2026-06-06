import math

import numpy as np
import torch

from ts_benchmark.baselines.deep_forecasting_model_base import DeepForecastingModelBase
from ts_benchmark.baselines.xpatch.models.xPatch_SRS import xPatch_SRSModel
from ts_benchmark.baselines.xpatch.utils.tools import adjust_learning_rate
from ts_benchmark.baselines.xpatch.xpatch import MODEL_HYPER_PARAMS


SRS_MODEL_HYPER_PARAMS = {
    **MODEL_HYPER_PARAMS,
    "srs_alpha": 2.0,
    "srs_dropout": 0.0,
    "srs_hidden_size": 64,
    "srs_pos": True,
}


class xPatch_SRS(DeepForecastingModelBase):
    def __init__(self, **kwargs):
        super(xPatch_SRS, self).__init__(SRS_MODEL_HYPER_PARAMS, **kwargs)

    @property
    def model_name(self):
        return "xPatch_SRS"

    def _init_model(self):
        return xPatch_SRSModel(self.config)

    def _adjust_lr(self, optimizer, epoch, config):
        adjust_learning_rate(optimizer, epoch, config)

    def _post_process(self, output, target):
        self.ratio = np.array(
            [
                -1 * math.atan(i + 1) + math.pi / 4 + 1
                for i in range(self.config.horizon)
            ]
        )
        self.ratio = torch.tensor(self.ratio).unsqueeze(-1).to(output.device)
        return output * self.ratio, target * self.ratio

    def _process(self, input, target, input_mark, target_mark):
        output = self.model(input)
        return {"output": output}
