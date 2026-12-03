# 九个精选预训练模型的推理指南

项目仓库：[hanruijiang/Music-Source-Separation-Training](https://github.com/hanruijiang/Music-Source-Separation-Training)。
推理接口包括命令行 `python inference.py` / `vocal-separate` 和 Python API `inference.separate_folder`。

| 模型 | `--model_type` | 配置 |
|---|---|---|
| MDX23C | `mdx23c` | `configs/config_vocals_mdx23c.yaml` |
| Segm Models (VitLarge23) | `segm_models` | `configs/config_vocals_segm_models.yaml` |
| BS Roformer (viperx) | `bs_roformer` | `configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml` |
| MelBand Roformer (KimberleyJensen) | `mel_band_roformer` | `configs/KimberleyJensen/config_vocals_mel_band_roformer_kj.yaml` |
| BS PolarFormer (PoPE) | `bs_polarformer` | `configs/model_bs_polarformer_float16.yaml` |
| BS-RoFormer SW Fixed | `bs_roformer` | `configs/bs_roformer_sw.yaml` |
| SubRoformer Base | `sub_roformer` | `configs/sub_roformer_base.yaml` |
| SubRoformer Perceptual FT (SiLU) | `sub_roformer` | `configs/sub_roformer_perceptual_ft.yaml` |
| SCNet-Roformer (MUSDB + MoisesDB) | `scnet_roformer` | `configs/scnet_roformer_moises.yaml` |

安装时选择与预训练权重对应的 extra，如
`python -m pip install -e ".[bs_polarformer]"`。
`bs_polarformer` 是启用 `model.use_pope: true` 的 BS Roformer，
专用 extra 会安装 `PoPE-pytorch`。绘制频谱图需额外安装
`.[spectrogram]`。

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
    model_type="bs_polarformer",
    config_path="configs/model_bs_polarformer_float16.yaml",
    checkpoint_path="/path/to/model_bs_polarformer_float16.ckpt",
    input_folder="audio",
    output_folder="results",
)
```

YAML 配置包含音频、模型、输出音轨、AMP 和推理参数。
使用与配置匹配的预训练权重，并从可信来源获取 checkpoint。

CUDA 推理在 YAML 的 `training` 段设置 `use_amp: true` 启用混合精度，
`amp_dtype` 默认为 `float16`，支持 `bfloat16`（需要设备支持）。
`use_amp: false` 关闭 AMP；CPU、MPS 不使用 AMP。

SubRoformer Base 和 Perceptual FT 默认在 CUDA 掩码网络启用 FP16 AMP。子带 DSP、STFT、逆 STFT 和波形重建使用 FP32。

两个 SubRoformer 预设使用周期性 Hamming 窗进行加权重叠相加，`num_overlap: 2`，末段不足时补零。

## 可选推理前模型优化

使用 `--optimization safe`（Python API: `optimization="safe"`）启用推理优化，
默认为 `off`。加载 checkpoint 后执行模型转换，再移动到目标设备并按需编译。

- BS Roformer / Mel Band Roformer：QKV + Gate 投影合并。
- BS PolarFormer：保留独立 QKV / Gate 投影；在 eval、无梯度、CUDA、
  无掩码、非因果、零 dropout 且末维 stride 为 1 的标准自注意力中，
  使用 PoPE-pytorch 0.2.1 的 Triton forward launcher，跳过 Q/K/V
  布局复制；其他情况使用公开 PoPE API。
- 三个 Roformer：按频带形状分组的 BandSplit / MaskEstimator 批量 GEMM
  （每组最多四个频带）、默认 Hann window 缓存。
- SubRoformer Perceptual FT (DSP3) 在 CUDA 合成时复用插值滤波器的 FFT 频谱。
- Segm Models：融合 Sequential 中相邻的标准 Conv2d + BatchNorm2d。
- MDX23C / Segm Models：单设备 STFT window 缓存。
- 普通 Dropout 替换为 Identity。
- `advanced` 在上述基础上额外尝试单 CUDA GPU 的 MDX23C / Segm Models channels-last 权重布局；不对其他架构启用。

`--compile` 独立控制。优化性能、显存及浮点误差取决于模型、设备、精度和输入。
使用 `--optimization off` 运行未转换的模型。优化后的 state_dict 不用于加载预训练权重。

## 多轨推理

使用对应的 `--model_type`、YAML 和 checkpoint，其他参数与人声模型相同。SW 输出 bass、drums、other、vocals、guitar、piano。两个 SubRoformer 预设与 SCNet-Roformer 输出 vocals、bass、drums、other。默认保存全部音轨，启用 `--extract_instrumental` 时额外生成混音减人声的伴奏。SubRoformer 使用 48 kHz，SW 和 SCNet-Roformer 使用 44.1 kHz。

两个 SubRoformer 预设都使用 waveform subband、PyTorch STFT/SDPA 和 SwiGLU/RoPE。Base 采用标准 DSP 和 GEGLU 融合，Perceptual FT 采用 DSP3 和 SiLU 融合。DSP3 原生 CPU 加速需要可用的 C++ 编译器和 Ninja，CUDA 加速需要兼容的 Triton，MPS 加速需要支持 `torch.mps.compile_shader` 的运行环境。原生后端不可用时使用 PyTorch 实现。DSP3 在 MPS 上使用 FFT 缓存。
