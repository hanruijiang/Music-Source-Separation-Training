# Selected pretrained models

以下为原有五个人声预训练模型的配置与权重。SDR 为上游 Multisong Dataset 参考结果。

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
| SubRoformer Perceptual FT (SiLU) | `sub_roformer` | 4 轨 | [YAML](../configs/sub_roformer_perceptual_ft.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.23/sub_roformer_base_4stem_silu.ckpt) |
| SCNet-Roformer (MUSDB + MoisesDB) | `scnet_roformer` | 4 轨 | [YAML](../configs/scnet_roformer_moises.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt) |

SW 配置源：[SW Fixed](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/blob/main/BS-Rofo-SW-Fixed.yaml)。
SubRoformer Perceptual FT 配置源：[作者 SiLU YAML](https://github.com/ArchiMickey/SubRoformer/blob/main/subroformer/configs/sbroformer_base_4stem_silu.yaml)，权重来自 [v1.0.23](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.23)。固定使用 DSP3、PyTorch STFT/SDPA、SiLU fusion；使用 48 kHz，默认关闭 AMP 以保守处理 DSP。
SCNet-Roformer 配置源：[上游配置](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/484b2d432b2eb79c8ab91bcb67805a8e1eb85f36/configs/config_musdb18_scnet_roformer.yaml)，权重来自 [v1.0.24](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.24)。
网络源码来自上游 commit `484b2d432b2eb79c8ab91bcb67805a8e1eb85f36`；实际 release YAML 附件及严格 checkpoint 加载尚待实测核对。SW 权重许可未明确。
