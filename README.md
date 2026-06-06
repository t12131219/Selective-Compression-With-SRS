# TFB-master-With-SRS

`TFB-master-With-SRS` 是一个基于 TFB 改造的时间序列预测与压缩联合实验项目。它保留了 TFB 原有的预测评测流程，同时加入了 SRS 模型、SRS 片段打分、选择性混合压缩和压缩感知预测评估流程。

本项目主要支持：

- 训练或加载 SRS 预测模型 checkpoint；
- 使用 SRS 中的 scorer MLP 对时间序列片段打分；
- 对高价值片段使用无损压缩，对其余片段使用有损压缩；
- 生成只重构训练集、测试集保持原始值的 forecasting CSV；
- 调用 TFB 原生预测脚本进行预测评估；
- 合并压缩指标和预测指标，输出可分析的 CSV 报告。

## 目录结构

```text
TFB-master-With-SRS/
├── config/                                  # TFB 评估配置
├── dataset/forecasting/                    # 原始数据集和生成的数据集
├── scripts/
│   ├── multivariate_forecast/              # 多变量预测脚本
│   └── univariate_forecast/                # 单变量预测脚本
├── ts_benchmark/                           # TFB 核心代码、模型和评估逻辑
├── Compress_Test_Sripts/
│   └── forecasting_compression_benchmark.py
├── Verification_SRS_Selective/
│   ├── srs_selective_mix_compress.py       # 单次选择性混合压缩实验入口
│   ├── run_selective_mix_grid.py           # 网格实验入口
│   └── result/                             # 默认输出目录
├── SRS_Selective_Mix_Compress_Scripts/     # 历史版本和备选实验脚本
├── requirements.txt
├── requirements-docker.txt
└── README_CN.md                            # 上游 TFB 中文 README
```

当前推荐使用的入口脚本是：

- `Verification_SRS_Selective/srs_selective_mix_compress.py`
- `Verification_SRS_Selective/run_selective_mix_grid.py`

## 环境安装

建议使用 Python 3.8，与上游 TFB 的测试环境保持一致。

```bash
cd TFB-master-With-SRS
pip install -r requirements.txt
```

如果希望尽量复现实验脚本中的结果，可以使用锁定版本的依赖文件：

```bash
pip install -r requirements-docker.txt
```

部分压缩 codec 可能依赖额外库。如果本地没有安装 `lz4`、`snappy`、`zfp` 或 `sz`，建议先使用更稳妥的内置组合：

- 无损压缩：`gzip`
- 有损压缩：`dct_trunc`、`fft_trunc`、`dwt_trunc`、`paa`、`pla_sliding`、`rdp_simplification`、`tdsam`

## 数据准备

预测数据集需要放在：

```text
dataset/forecasting/
```

脚本中的 `--dataset` 参数使用 CSV 文件名，例如：

```text
ETTh1.csv
weather_dataset_806.csv
m4_hourly_dataset_240.csv
```

网格脚本也可以根据下面的元数据文件批量展开单变量数据集：

```text
dataset/forecasting/FORECAST_META.csv
```

选择性压缩实验生成的新数据集也会写回 `dataset/forecasting/`。生成文件名通常会包含 score model、压缩 codec、压缩强度、top-percent 和 variant 等信息。

## 实验流程

一次选择性混合压缩实验大致包含以下步骤：

1. 按 TFB 的 forecasting 设置切分训练段和测试段。
2. 只对 TFB 训练段做压缩和重构。
3. 测试段保持原始未压缩数据。
4. 使用 SRS scorer MLP 给训练段中的片段打分。
5. 构造四类数据集变体：
   - `all_lossless`：所有片段使用无损压缩；
   - `all_lossy`：所有片段使用有损压缩；
   - `random_mix`：随机选中的片段使用无损压缩；
   - `srs_mix`：SRS 高分片段使用无损压缩。
6. 调用 TFB 预测脚本，在生成数据集上训练并预测。
7. 保存压缩指标、TFB 预测指标和合并后的结果表。

这个流程可以用于比较不同片段选择策略下的压缩效率和预测精度。

## 单次实验

在项目根目录运行：

```bash
cd TFB-master-With-SRS

python Verification_SRS_Selective/srs_selective_mix_compress.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS \
  --checkpoint /path/to/PatchTST_SRS_checkpoint.pth \
  --top-percent 20 \
  --lossless-codec gzip \
  --lossless-gzip-level 6 \
  --lossy-codec dct_trunc \
  --lossy-strength 0.05 \
  --lossy-strength-semantics fidelity_level \
  --predict-models corresponding \
  --horizons 96 \
  --output-dir Verification_SRS_Selective/result
```

如果暂时没有 checkpoint，可以不传 `--checkpoint`，脚本会使用 fallback scorer。这适合快速检查流程，但正式实验建议使用训练好的 SRS checkpoint。

```bash
python Verification_SRS_Selective/srs_selective_mix_compress.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS \
  --top-percent 20 \
  --lossless-codec gzip \
  --lossy-codec dct_trunc \
  --lossy-strength 0.05 \
  --predict-models PatchTST \
  --horizons 96 \
  --dry-run
```

`--dry-run` 会打印将要执行的 TFB 命令，但不会真正启动预测评估。

## 网格实验

如果需要批量扫描多个数据集、模型、codec、压缩强度和 top-percent，可以使用网格脚本：

```bash
cd TFB-master-With-SRS

python Verification_SRS_Selective/run_selective_mix_grid.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS \
  --model-run-mode separate \
  --checkpoints PatchTST_SRS=/path/to/PatchTST_SRS.pth,Crossformer_SRS=/path/to/Crossformer_SRS.pth,PatchMLP_SRS=/path/to/PatchMLP_SRS.pth,xPatch_SRS=/path/to/xPatch_SRS.pth \
  --predict-models corresponding \
  --lossless-codecs gzip \
  --lossy-codecs dct_trunc,fft_trunc,paa,rdp_simplification \
  --lossy-strengths 0.01,0.05,0.1 \
  --top-percents 10,20,50 \
  --horizons 96 \
  --output-dir Verification_SRS_Selective/result/grid_runs \
  --continue-on-error
```

先检查命令是否正确时，可以加 `--dry-run`：

```bash
python Verification_SRS_Selective/run_selective_mix_grid.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS \
  --lossless-codecs gzip \
  --lossy-codecs dct_trunc \
  --lossy-strengths 0.05 \
  --top-percents 20 \
  --horizons 96 \
  --dry-run
```

## 单变量数据集批量实验

可以通过 `FORECAST_META.csv` 按频率展开单变量数据集：

```bash
python Verification_SRS_Selective/run_selective_mix_grid.py \
  --univariate-frequencies hourly,daily \
  --max-datasets 5 \
  --score-models PatchTST_SRS \
  --model-run-mode separate \
  --predict-models corresponding \
  --lossless-codecs gzip \
  --lossy-codecs rdp_simplification \
  --lossy-strengths 0.05 \
  --top-percents 50 \
  --horizons 48 \
  --forecast-script-mode univariate \
  --output-dir Verification_SRS_Selective/result/grid_runs
```

支持的频率名称包括：

```text
yearly, quarterly, monthly, weekly, daily, hourly, other, all
```

## 先训练 SRS 再压缩

`srs_selective_mix_compress.py` 可以在压缩前调用 SRS 训练脚本：

```bash
python Verification_SRS_Selective/srs_selective_mix_compress.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS,Crossformer_SRS \
  --train-srs \
  --train-srs-models PatchTST_SRS,Crossformer_SRS \
  --srs-checkpoint-dir Verification_SRS_Selective/result/trained_checkpoints \
  --srs-patience 10 \
  --srs-num-epochs 50 \
  --top-percent 20 \
  --lossless-codec gzip \
  --lossy-codec dct_trunc \
  --lossy-strength 0.05 \
  --predict-models corresponding \
  --horizons 96
```

这个方式比较方便，但会耗时较长。更推荐先单独训练并保存 checkpoint，然后在压缩实验中通过 `--checkpoints` 显式传入。

## 常用参数

### 片段选择参数

| 参数 | 说明 |
| --- | --- |
| `--score-model` | 单个 SRS scorer 所属模型，保留用于兼容旧用法。 |
| `--score-models` | 多个 SRS scorer 所属模型，逗号分隔。 |
| `--checkpoint` | 单个 scorer 的 checkpoint。 |
| `--checkpoints` | 多个 scorer 的 checkpoint 映射，格式为 `MODEL=/path/to/checkpoint.pth`。 |
| `--top-percent` | 选择分数最高的 N% 片段。 |
| `--score-threshold` | 选择 softmax 归一化分数大于阈值的片段。 |
| `--segment-len` | 片段长度。checkpoint 的输入宽度可能覆盖该值。 |
| `--selection-stride` | 候选窗口步长。小于片段长度时会产生重叠候选窗口。 |

### 压缩参数

| 参数 | 说明 |
| --- | --- |
| `--lossless-codec` | 高分片段使用的无损 codec，可选 `gzip`、`lz4`、`snappy`、`gorilla`。 |
| `--lossy-codec` | 低分片段使用的有损 codec。 |
| `--lossy-strength` | 有损压缩强度，具体含义由 codec 和 semantics 决定。 |
| `--lossy-strength-semantics` | 可选 `native`、`compression_level`、`fidelity_level`。 |
| `--lossy-error-mode` | error-bound codec 的误差解释方式，可选 `absolute` 或 `relative_range`。 |
| `--tdsam-lambda` | 使用 `tdsam` 时的直接 lambda 阈值。 |

### 预测参数

| 参数 | 说明 |
| --- | --- |
| `--predict-models` | `corresponding` 或显式模型名列表。 |
| `--horizons` | 预测 horizon，多个值用逗号分隔。 |
| `--forecast-script-mode` | 可选 `auto`、`multivariate`、`univariate`。 |
| `--multivariate-template-dataset` | 强制使用 multivariate 模式时，可复用其他数据集的脚本目录。 |
| `--predict-patience` | 覆盖预测脚本中的 patience。 |
| `--predict-num-epochs` | 覆盖预测脚本中的训练 epoch。 |

## 输出文件

普通实验的输出位于 `--output-dir`，默认常见位置是：

```text
Verification_SRS_Selective/result/
```

常见输出如下：

| 文件 | 说明 |
| --- | --- |
| `*_compression_results.csv` | 压缩率、大小、重构 RMSE/MAE/最大误差、选择策略元信息。 |
| `*_tfb_report_long.csv` | 从 TFB report 读取出的长表格式预测指标。 |
| `*_combined_results.csv` | 压缩指标和 TFB 预测指标合并后的宽表。 |
| `*_manifest.json` | 本次运行的元信息、生成数据集名称、checkpoint 映射和输出路径。 |
| `tfb_like_metrics/` | 按生成数据集和预测模型保存的 metric 摘要。 |
| `grid_run_summary.csv` | 网格实验汇总，包含命令、状态、耗时和参数。 |

TFB 原生 report 通常会写入：

```text
result/<save-path>/
```

生成的 forecasting CSV 会写入：

```text
dataset/forecasting/
```

## 预测指标说明

预测指标由 TFB 原生评估流程计算，不是在压缩脚本里直接计算。选择性压缩脚本负责生成数据集并启动 TFB 命令，之后 TFB 会计算：

- `mae`
- `mse`
- `rmse`
- `mape`
- `smape`
- `mase`
- `wape`
- `msmape`

在本项目的选择性压缩实验里，训练段会被压缩重构，测试段保持原始值。因此：

- `actual` 来自原始未压缩测试段；
- `predicted` 来自使用重构训练段训练出的模型；
- `mase` 的历史 baseline 也来自重构后的训练段。

解释压缩感知预测结果时，需要注意这一点。尤其是 `mase` 不只受预测误差影响，还会受到训练段季节性差分尺度的影响。

## 推荐 Smoke Test

建议先用一个数据集、一个模型、一个 horizon 和 `--dry-run` 检查流程：

```bash
python Verification_SRS_Selective/run_selective_mix_grid.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS \
  --model-run-mode separate \
  --predict-models corresponding \
  --lossless-codecs gzip \
  --lossy-codecs dct_trunc \
  --lossy-strengths 0.05 \
  --top-percents 20 \
  --horizons 96 \
  --dry-run
```

确认命令无误后，再去掉 `--dry-run` 正式运行。

## 常见问题

### 找不到数据集

确认 CSV 文件位于：

```text
dataset/forecasting/
```

`--dataset` 需要传完整文件名，包括 `.csv`。

### 缺少 checkpoint

如果使用 `--checkpoints`，每个被选中的 score model 都需要提供 checkpoint 映射，例如：

```text
PatchTST_SRS=/path/to/PatchTST_SRS.pth
```

如果只是检查流程，可以先不传 checkpoint，使用 fallback scorer。

### 找不到 forecasting 脚本

多变量数据集默认会查找：

```text
scripts/multivariate_forecast/<DATASET_STEM>_script/
```

单变量数据集建议使用：

```bash
--forecast-script-mode univariate
```

也可以使用默认的 `--forecast-script-mode auto`，让脚本自动回退到单变量 aggregate 脚本。

### 可选 codec 不可用

先使用最稳妥的组合：

```bash
--lossless-codec gzip --lossy-codec dct_trunc
```

确认主流程跑通后，再添加其他 codec 的依赖。

## 与上游 TFB 的关系

本项目是基于 TFB 的改造版本。原始 TFB 的模型、adapter、config 和 benchmark 流程仍然保留。SRS 选择性混合压缩相关代码主要位于：

```text
Verification_SRS_Selective/
SRS_Selective_Mix_Compress_Scripts/
Compress_Test_Sripts/
```

如果只需要了解 TFB 原生用法，可以参考 `README_CN.md` 和 `scripts/` 下的原始实验脚本。

## 引用

如果使用了基础 TFB benchmark，请引用原始 TFB 论文：

```bibtex
@article{qiu2024tfb,
  title   = {TFB: Towards Comprehensive and Fair Benchmarking of Time Series Forecasting Methods},
  author  = {Xiangfei Qiu and Jilin Hu and Lekui Zhou and Xingjian Wu and Junyang Du and Buang Zhang and Chenjuan Guo and Aoying Zhou and Christian S. Jensen and Zhenli Sheng and Bin Yang},
  journal = {Proc. {VLDB} Endow.},
  volume  = {17},
  number  = {9},
  pages   = {2363--2377},
  year    = {2024}
}
```
