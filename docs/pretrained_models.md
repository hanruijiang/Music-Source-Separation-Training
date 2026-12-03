# Selected pretrained models

以下为五个人声预训练模型的配置与权重。SDR 为上游 Multisong Dataset 参考结果。

| 模型 | `model_type` | Vocal SDR | 本地配置 | 原始 checkpoint |
|---|---|---|---|---|
| MDX23C | `mdx23c` | 10.17 | [YAML](../configs/config_vocals_mdx23c.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.0/model_vocals_mdx23c_sdr_10.17.ckpt) |
| Segm Models (VitLarge23) | `segm_models` | 9.77 | [YAML](../configs/config_vocals_segm_models.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.0/model_vocals_segm_models_sdr_9.77.ckpt) |
| BS Roformer (viperx) | `bs_roformer` | 10.87 | [YAML](../configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml) | [Weights](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt) |
| MelBand Roformer (KimberleyJensen) | `mel_band_roformer` | 10.98 | [YAML](../configs/KimberleyJensen/config_vocals_mel_band_roformer_kj.yaml) | [Weights](https://huggingface.co/KimberleyJSN/melbandroformer/resolve/main/MelBandRoformer.ckpt) |
| BS PolarFormer (PoPE) | `bs_polarformer` | 11.00 | [YAML](../configs/model_bs_polarformer_float16.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.20/model_bs_polarformer_float16.ckpt) |

BS PolarFormer: BS Roformer + PoPE，
[原始配置](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.20/model_bs_polarformer_float16.yaml)。
需安装 `.[bs_polarformer]`。

## 多轨模型

| 模型 | model_type | 轨数 | 本地配置 | 权重 |
|---|---|---:|---|---|
| BS-RoFormer SW Fixed | `bs_roformer` | 6 轨 | [YAML](../configs/bs_roformer_sw.yaml) | [Weights](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt) |
| SubRoformer Base | `sub_roformer` | 4 轨 | [YAML](../configs/sub_roformer_base.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.23/sub_roformer_base_4stem.ckpt) |
| SubRoformer Perceptual FT (SiLU) | `sub_roformer` | 4 轨 | [YAML](../configs/sub_roformer_perceptual_ft.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.23/sub_roformer_base_4stem_silu.ckpt) |
| SCNet-Roformer (MUSDB + MoisesDB) | `scnet_roformer` | 4 轨 | [YAML](../configs/scnet_roformer_moises.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt) |

SW 配置源：[SW Fixed](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/blob/main/BS-Rofo-SW-Fixed.yaml)。
SubRoformer Base 采用标准 DSP 和 GEGLU 融合，Perceptual FT 采用 DSP3 和 SiLU 融合。两个本地预设使用 48 kHz，默认在 CUDA 掩码网络启用 FP16 AMP。参见 [原作者 Base 配置](https://github.com/ArchiMickey/SubRoformer/blob/main/subroformer/configs/sbroformer_base_4stem.yaml)、[原作者 SiLU 配置](https://github.com/ArchiMickey/SubRoformer/blob/main/subroformer/configs/sbroformer_base_4stem_silu.yaml) 和 [v1.0.23 发布文件](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/expanded_assets/v1.0.23)。
SCNet-Roformer 的配置与权重均来自 [v1.0.24](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.24)。本地预设采用 [MoisesDB 权重配套 YAML](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/scnet_roformer_fp16_musdb_moises_sdr_9.3759.yaml) 的五频带结构。
SW 权重许可未明确。
