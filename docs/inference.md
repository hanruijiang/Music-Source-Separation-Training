# 六个精选预训练模型的推理指南

项目仓库：[hanruijiang/Music-Source-Separation-Training](https://github.com/hanruijiang/Music-Source-Separation-Training)。
推理接口包括命令行 `python inference.py` / `vocal-separate` 和 Python API `inference.separate_folder`。

| 模型 | `--model_type` | 配置 |
|---|---|---|
| MDX23C | `mdx23c` | `configs/config_vocals_mdx23c.yaml` |
| BS Roformer (viperx) | `bs_roformer` | `configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml` |
| BS-RoFormer SW Fixed | `bs_roformer` | `configs/bs_roformer_sw.yaml` |
| SubRoformer Base | `sub_roformer` | `configs/sub_roformer_base.yaml` |
| SubRoformer Perceptual FT (SiLU) | `sub_roformer` | `configs/sub_roformer_perceptual_ft.yaml` |
| SCNet-Roformer (MUSDB + MoisesDB) | `scnet_roformer` | `configs/scnet_roformer_moises.yaml` |

安装时选择与预训练权重对应的 extra，例如 `python -m pip install -e ".[bs_roformer]"`。绘制频谱图需额外安装 `.[spectrogram]`。

## 命令行示例

```bash
vocal-separate \
  --model_type bs_roformer \
  --config_path configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml \
  --start_check_point /path/to/model_bs_roformer_ep_317_sdr_12.9755.ckpt \
  --input_folder input_audio \
  --store_dir outputs \
  --extract_instrumental
```

支持 `--force_cpu`、`--use_tta`、`--bigshifts`、
`--flac_file`、`--pcm_type`、`--draw_spectro` 和 `--compile`。
默认输出保留输入的相对目录（`{dir_name}/{file_name}/{instr}`），
同一次运行中若输出路径冲突会报错；可用 `--filename_template` 指定不同模板。
若同一目录有同名不同扩展名的输入，可使用 `{dir_name}/{source_name}/{instr}`（`source_name` 包含扩展名）。
重复运行仍可覆盖此前的结果。输入目录无可处理音频时会报错。

## Python API

```python
from inference import separate_folder

written = separate_folder(
    model_type="bs_roformer",
    config_path="configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml",
    checkpoint_path="/path/to/model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    input_folder="audio",
    output_folder="results",
)
```

YAML 配置包含音频、模型、输出音轨、AMP 和推理参数。
使用与配置匹配的预训练权重，并从可信来源获取 checkpoint。

CUDA 推理在 YAML 的 `training` 段设置 `use_amp: true` 启用混合精度，
`amp_dtype` 默认为 `float16`，支持 `bfloat16`（需要设备支持）。
`use_amp: false` 关闭 AMP；CPU、MPS 不使用 AMP。

两个 SubRoformer 预设在 CUDA 掩码网络默认启用 FP16 AMP，子带 DSP、STFT 和波形重建使用 FP32。推理采用周期性 Hamming 窗、两次重叠，末段补零。

## 可选推理前模型优化

使用 `--optimization safe`（Python API: `optimization="safe"`）启用推理优化，
默认为 `off`。加载 checkpoint 后执行模型转换，再移动到目标设备并按需编译。

- BS Roformer：QKV + Gate 投影合并；按频带形状分组的 BandSplit / MaskEstimator 批量 GEMM（每组最多四个频带）；默认 Hann window 缓存。
- MDX23C：单设备 STFT window 缓存。
- SubRoformer Perceptual FT：CUDA 合成时缓存 DSP3 滤波器的 FFT 频谱。
- 普通 Dropout 替换为 Identity。
- `advanced` 在上述基础上额外尝试单 CUDA GPU 的 MDX23C channels-last 权重布局；不对其他架构启用。

`--compile` 独立控制。优化性能、显存及浮点误差取决于模型、设备、精度和输入。
使用 `--optimization off` 运行未转换的模型。优化后的 state_dict 不用于加载预训练权重。

## 多轨推理

使用对应的 `--model_type`、YAML 和 checkpoint，其他参数与人声模型相同。SW 输出 bass、drums、other、vocals、guitar、piano；SubRoformer 和 SCNet-Roformer 输出 vocals、bass、drums、other。默认保存全部音轨，启用 `--extract_instrumental` 时额外生成混音减人声的伴奏。SubRoformer 使用 48 kHz，SW 和 SCNet-Roformer 使用 44.1 kHz。

安装 SubRoformer 依赖：`python -m pip install -e ".[sub_roformer]"`。Base 使用标准 DSP 和 GEGLU 融合，Perceptual FT 使用 DSP3 和 SiLU 融合。DSP3 原生加速需要相应的 C++/Ninja、Triton 或 MPS 环境；不可用时使用 PyTorch 实现。
