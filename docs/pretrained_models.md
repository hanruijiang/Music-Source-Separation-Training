# Selected pretrained models

以下为两个人声预训练模型的配置与权重。SDR 为上游 Multisong Dataset 参考结果。

| 模型 | `model_type` | Vocal SDR | 本地配置 | 原始 checkpoint |
|---|---|---|---|---|
| MDX23C | `mdx23c` | 10.17 | [YAML](../configs/config_vocals_mdx23c.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.0/model_vocals_mdx23c_sdr_10.17.ckpt) |
| BS Roformer (viperx) | `bs_roformer` | 10.87 | [YAML](../configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml) | [Weights](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt) |

## 多轨模型

| 模型 | model_type | 轨数 | 本地配置 | 权重 |
|---|---|---:|---|---|
| BS-RoFormer SW Fixed | `bs_roformer` | 6 轨 | [YAML](../configs/bs_roformer_sw.yaml) | [Weights](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt) |
| SubRoformer Base | `sub_roformer` | 4 轨 | [YAML](../configs/sub_roformer_base.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.23/sub_roformer_base_4stem.ckpt) |
| SubRoformer Perceptual FT (SiLU) | `sub_roformer` | 4 轨 | [YAML](../configs/sub_roformer_perceptual_ft.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.23/sub_roformer_base_4stem_silu.ckpt) |
| SCNet-Roformer (MUSDB + MoisesDB) | `scnet_roformer` | 4 轨 | [YAML](../configs/scnet_roformer_moises.yaml) | [Weights](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt) |

SW 配置源：[SW Fixed](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/blob/main/BS-Rofo-SW-Fixed.yaml)。
SCNet-Roformer 的配置与权重均来自 [v1.0.24](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/tag/v1.0.24)。本地预设采用 [MoisesDB 权重配套 YAML](https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/scnet_roformer_fp16_musdb_moises_sdr_9.3759.yaml) 的五频带结构。
SW 权重许可未明确。
