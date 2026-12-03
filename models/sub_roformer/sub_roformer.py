"""Inference architecture for the selected SubRoformer checkpoints."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from .frontend.subband.dsp import SubbandFilter, mel_linear_banks_triangle
from .frontend.subband.dsp.inference_optimized import InferenceSubbandFilter
from .frontend.subband.dsp3 import SubbandFilter as DSP3SubbandFilter
from .frontend.subband.dsp3.inference_optimized import InferenceSubbandFilter as DSP3InferenceSubbandFilter


class MPSCompatibleLinear(nn.Linear):
    """Keep bias addition explicit on MPS, including virtualized Metal GPUs."""

    def forward(self, x: Tensor) -> Tensor:
        if x.device.type == "mps" and self.bias is not None:
            output = F.linear(x, self.weight)
            return output + self.bias.to(output.dtype)
        return super().forward(x)


class RoPE(nn.Module):
    def __init__(self, head_dim: int, max_len: int = 8192, base: int = 10000):
        r"""Rotary position embedding.

        [1] Su, Jianlin, et al. "Roformer: Enhanced transformer with rotary
        position embedding." Neurocomputing, 2024

        h: head_dim
        l: seq_len
        """
        super().__init__()

        self.head_dim = head_dim

        # Calculate θ = 1 / 10000**(2i/h)
        theta = 1.0 / (base ** (torch.arange(0, head_dim, 2) / head_dim))  # (h/2,)

        # Matrix pθ
        pos_theta = torch.outer(torch.arange(max_len), theta).float()  # (l, h/2)

        # Rotation matrix
        w = torch.stack([torch.cos(pos_theta), torch.sin(pos_theta)], dim=-1)  # (l, h/2, 2)
        self.register_buffer(name="w", tensor=w)

    def forward(self, x: Tensor) -> Tensor:
        r"""Apply RoPE.

        b: batch_size
        l: seq_len
        n: heads_num
        h: head_dim

        Args:
            x: (b, l, n, h)

        Outputs:
            out: (b, l, n, h)
        """

        L = x.shape[1]
        x = rearrange(x, 'b l n (h c) -> b l n h c', c=2)  # (b, l, n, h/2, 2)
        w = self.w[0 : L][None, :, None, :, :].to(device=x.device, dtype=x.dtype)  # (1, l, 1, h/2, 2)
        x = self.rotate(x, w)  # (b, l, n, h/2, 2)
        x = rearrange(x, 'b l n h c -> b l n (h c)')  # (b, l, n, h)

        return x

    def rotate(self, x: Tensor, w: Tensor) -> Tensor:
        r"""Rotate x.

        x0 = cos(θp)·x0 - sin(θp)·x1
        x1 = sin(θp)·x0 + cos(θp)·x1

        b: batch_size
        l: seq_len
        n: heads_num
        h: head_dim

        Args:
            x: (b, l, n, h/2, 2)
            w: (1, l, 1, h/2, 2)

        Outputs:
            out: (b, l, n, h/2, 2)
        """

        out = torch.stack([
            w[..., 0] * x[..., 0] - w[..., 1] * x[..., 1],
            w[..., 0] * x[..., 1] + w[..., 1] * x[..., 0]
            ],
            dim=-1,
        )  # (b, l, n, h/2, 2)

        return out


class TransformerBlock(nn.Module):
    """Self-attention and SwiGLU feed-forward block."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.attn = SelfAttention(dim, num_heads)
        self.ffn = SwiGLU(dim, intermediate_dim=dim * 4)

    def forward(self, x: Tensor, rope: RoPE) -> Tensor:
        x = x + self.attn(self.norm1(x), rope)
        return x + self.ffn(self.norm2(x))


class RMSNorm(nn.Module):
    r"""Root Mean Square Layer Normalization.

    Ref: https://github.com/meta-llama/llama/blob/main/llama/model.py
    """

    def __init__(self, dim: int, eps: float = 1e-6):

        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""RMSNorm.

        Args:
            x: (b, t, d)

        Outputs:
            x: (b, t, d)
        """

        input_dtype = x.dtype
        if input_dtype in {torch.float16, torch.bfloat16}:
            x = x.float()
        norm_x = torch.mean(x ** 2, dim=-1, keepdim=True)
        output = (x * torch.rsqrt(norm_x + self.eps)).to(input_dtype) * self.scale
        return output


class SelfAttention(nn.Module):
    """Global self-attention with RoPE and PyTorch SDPA."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.head_dim = dim // num_heads
        self.qkv_linear = MPSCompatibleLinear(dim, 3 * dim)
        self.norm_q = RMSNorm(dim)
        self.norm_k = RMSNorm(dim)
        self.proj = MPSCompatibleLinear(dim, dim)

    def forward(self, x: Tensor, rope: RoPE) -> Tensor:
        q, k, v = self.qkv_linear(x).chunk(chunks=3, dim=2)  # shapes: (b, l, d)
        q = rearrange(self.norm_q(q), 'b l (n h) -> b l n h', h=self.head_dim)  # (b, l, n, h)
        k = rearrange(self.norm_k(k), 'b l (n h) -> b l n h', h=self.head_dim)  # (b, l, n, h)
        v = rearrange(v, 'b l (n h) -> b l n h', h=self.head_dim)  # (b, l, n, h)
        q = rope(q)
        k = rope(k)
        x = F.scaled_dot_product_attention(
            query=rearrange(q, 'b l n h -> b n l h'),
            key=rearrange(k, 'b l n h -> b n l h'),
            value=rearrange(v, 'b l n h -> b n l h'),
            dropout_p=0.0,
        )
        x = rearrange(x, 'b n l h -> b l n h')
        x = rearrange(x, 'b l n h -> b l (n h)')
        return self.proj(x)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, intermediate_dim: int):
        super().__init__()

        intermediate_dim = intermediate_dim * 2 // 3

        self.gate_proj = MPSCompatibleLinear(dim, intermediate_dim)
        self.up_proj = MPSCompatibleLinear(dim, intermediate_dim)
        self.down_proj = MPSCompatibleLinear(intermediate_dim, dim)
        self.act_fn = nn.SiLU()


    def forward(self, x: Tensor) -> Tensor:
        r"""Gated MLP.

        Args:
            x: (b, l, d)

        Outputs:
            out: (b, l, d)
        """

        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class RMSNorm2d(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(1, dim, 1, 1))

    # Excluded from torch.compile: inside the full model graph inductor (torch 2.11) returns the grad of
    # `scale` with shape (dim,) instead of (1, dim, 1, 1) -> "CompiledFunctionBackward returned an invalid
    # gradient". Used only in the fusion block, so the graph break costs almost nothing.
    @torch.compiler.disable
    def forward(self, x: Tensor) -> Tensor:
        r"""RMSNorm over channel dimension for 2D feature map.

        Args:
            x: (b, d, t, f)

        Outputs:
            output: (b, d, t, f)
        """

        norm_x = x.norm(2, dim=1, keepdim=True)
        rms = norm_x * (x.shape[1] ** -0.5)
        x = x / (rms + self.eps)
        return x * self.scale

class GatedFusion(nn.Module):
    """Fuse decoder and skip features with a GEGLU or SiLU gate."""

    def __init__(self, dim: int, dim_mult: float, fusion_type: str):
        super().__init__()
        if fusion_type == "geglu":
            self.act = nn.GELU()
        elif fusion_type == "silu":
            self.act = nn.SiLU()
        else:
            raise ValueError(f"Unsupported fusion_type: {fusion_type}")

        # 1. Normalization (Pre-norm) - separate norms for decoder and encoder
        self.norm_dec = RMSNorm2d(dim)
        self.norm_enc = RMSNorm2d(dim)

        # 2. Projection
        # We take 2 * dim inputs (enc + dec)
        # We project to 2 * (dim * dim_mult) for gate/value splitting
        hidden_dim = int(dim * dim_mult)
        self.proj_in = nn.Conv2d(dim * 2, hidden_dim * 2, kernel_size=1)

        # 3. Output projection
        self.proj_out = nn.Conv2d(hidden_dim, dim, kernel_size=1)

    def forward(self, x_dec, x_enc):
        """
        Args:
            x_dec: Decoder features (B, C, H, W) -> Acts as the residual backbone
            x_enc: Encoder features (B, C, H', W')
        """
        # 1. Spatial Alignment (Crucial for U-Nets)
        if x_enc.shape[-2:] != x_dec.shape[-2:]:
            x_enc = F.interpolate(x_enc, size=x_dec.shape[-2:], mode='bilinear', align_corners=False)

        # 2. Prepare inputs
        # We apply the residual connection to the Decoder stream, so we save x_dec
        residual = x_dec

        # Norm and Concat
        # (Using separate norms for decoder and encoder features)
        x_dec = self.norm_dec(x_dec)
        x_enc = self.norm_enc(x_enc)

        combined = torch.cat([x_dec, x_enc], dim=1)

        # 3. Project and Split (gate/value projection)
        # Project to [B, 2*hidden, H, W]
        gate_value = self.proj_in(combined)

        # Split into two chunks along channel dim
        gate, value = gate_value.chunk(2, dim=1)

        # 4. Gating
        hidden = self.act(gate) * value

        # 5. Output Project + Residual
        return residual + self.proj_out(hidden)

class GRN(nn.Module):
    """ GRN (Global Response Normalization) layer
    """
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        Gx = torch.norm(x, p=2, dim=1, keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x

class TimeMixBlock(nn.Module):
    def __init__(self, dim, dim_mult=4):
        super().__init__()
        hidden_dim = int(dim * dim_mult * 2 // 3)
        projection_dim = hidden_dim * 2
        self.act = nn.SiLU()
        self.pwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = RMSNorm(dim)

        self.proj = MPSCompatibleLinear(dim, projection_dim)
        self.grn = GRN(hidden_dim)
        self.proj_out = MPSCompatibleLinear(hidden_dim, dim)

    def forward(self, x):
        h = self.pwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.proj(h)
        gate, value = h.chunk(2, dim=-1)
        h = self.act(gate) * value
        h = self.grn(h)
        h = self.proj_out(h)
        return x + h


class BSRoformerBlock(nn.Module):
    """Time and frequency processing with optional time mixing."""

    def __init__(self, dim, n_heads, use_time_mix=False):
        super().__init__()
        self.use_time_mix = use_time_mix
        if use_time_mix:
            self.time_block = TimeMixBlock(dim)
        else:
            self.time_block = TransformerBlock(dim, n_heads)
        self.freq_block = TransformerBlock(dim, n_heads)

    def forward(self, x: Tensor, rope: RoPE) -> Tensor:
        batch = x.shape[0]
        x = rearrange(x, 'b d t f -> (b f) t d')
        if self.use_time_mix:
            x = self.time_block(x)
        else:
            x = self.time_block(x, rope)
        x = rearrange(x, '(b f) t d -> b d t f', b=batch)
        x = rearrange(x, 'b d t f -> (b t) f d')
        x = self.freq_block(x, rope)
        return rearrange(x, '(b t) f d -> b d t f', b=batch)


class SBRoformer(nn.Module):
    """Four-stem waveform-subband separator with STFT analysis."""

    def __init__(
        self,
        audio_channels: int = 2,
        num_stems: int = 4,
        sample_rate: int = 48000,
        subband_n_bands: int = 118,
        dim: int = 576,
        dim_head: int = 32,
        patch_size: list[int] | tuple[int, int] = (4, 1),
        n_layers: int = 12,
        n_pre_layers: int = 1,
        n_post_layers: int = 1,
        rope_len: int = 8192,
        n_fft: int = 32,
        stft_hop_length: int = 8,
        subband_factor: int | None = None,
        max_half_bandwidth: int = 390,
        chunk_size: int = 16,
        bandpass_filter_len: int = 48000,
        upsample_filter_len: int = 12000,
        fusion_dim_mult: float = 2,
        fusion_type: str = "geglu",
        dsp_backend: str = "dsp3",
    ) -> None:
        super().__init__()
        self.audio_channels = audio_channels
        self.num_stems = int(num_stems)
        if self.num_stems != 4:
            raise ValueError("SubRoformer requires four stems")
        self.patch_size = tuple(int(v) for v in patch_size)
        if len(self.patch_size) != 2 or any(value < 1 for value in self.patch_size):
            raise ValueError(f"patch_size must contain two positive integers, got {self.patch_size}")
        self.n_fft = int(n_fft)
        self.stft_hop_length = int(stft_hop_length)
        self.stft_bins = self.n_fft
        self.sb_factor = int(subband_factor or max(sample_rate // 800, 1))
        if dsp_backend == "dsp":
            filter_class, inference_filter_class = SubbandFilter, InferenceSubbandFilter
        elif dsp_backend == "dsp3":
            filter_class, inference_filter_class = DSP3SubbandFilter, DSP3InferenceSubbandFilter
        else:
            raise ValueError(f"Unsupported dsp_backend: {dsp_backend}")
        banks = mel_linear_banks_triangle(sample_rate, int(subband_n_bands), int(max_half_bandwidth))
        self.sb_filter = inference_filter_class(filter_class(
            sample_rate, banks, self.sb_factor,
            chunk_size=chunk_size,
            bandpass_filter_len=bandpass_filter_len,
            upsample_filter_len=upsample_filter_len,
        ))
        self.rope = RoPE(head_dim=dim_head, max_len=rope_len)
        self.feature_dim = audio_channels * self.stft_bins * 2
        if self.feature_dim % dim_head != 0:
            raise ValueError(f"feature_dim={self.feature_dim} must be divisible by dim_head={dim_head}")
        self.down = nn.Conv2d(self.feature_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.up = nn.ConvTranspose2d(dim, self.feature_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.fusion = GatedFusion(self.feature_dim, dim_mult=fusion_dim_mult, fusion_type=fusion_type)
        self.pre_blocks = nn.ModuleList(
            BSRoformerBlock(self.feature_dim, self.feature_dim // dim_head, use_time_mix=True)
            for _ in range(n_pre_layers)
        )
        self.post_blocks = nn.ModuleList(
            BSRoformerBlock(self.feature_dim, self.feature_dim // dim_head, use_time_mix=True)
            for _ in range(n_post_layers)
        )
        self.blocks = nn.ModuleList(
            BSRoformerBlock(dim, dim // dim_head)
            for _ in range(n_layers)
        )
        self.stem_mask_heads = nn.ModuleList(
            nn.Conv2d(self.feature_dim, self.feature_dim, kernel_size=1)
            for _ in range(self.num_stems)
        )

    def predict_mask(self, features: Tensor) -> Tensor:
        frames_num, bands_num = features.shape[2:]
        x = self.pad_tensor(features)
        for block in self.pre_blocks:
            x = block(x, self.rope)
        h = x
        x = self.down(x)
        for block in self.blocks:
            x = block(x, self.rope)
        x = self.up(x)
        x = self.fusion(x, h)
        for block in self.post_blocks:
            x = block(x, self.rope)
        return torch.stack(
            [head(x)[:, :, :frames_num, :bands_num] for head in self.stem_mask_heads],
            dim=1,
        )

    def forward(self, audio: Tensor) -> Tensor:
        return self.separate(audio)

    def separate(self, audio: Tensor) -> Tensor:
        audio_length = audio.shape[-1]
        # Limit CUDA autocast to the mask network.
        with torch.amp.autocast("cuda", enabled=False):
            audio = self.pad_audio(audio, self.sb_factor)
            subbands = self.sb_filter.analysis(audio)
            subband_length = subbands.shape[-1]
            features = self.stft_analysis(subbands)
        mask = self.predict_mask(features)
        batch_size = subbands.shape[0]
        with torch.amp.autocast("cuda", enabled=False):
            flat_features = rearrange(
                features[:, None].expand(-1, self.num_stems, -1, -1, -1),
                "b n d t k -> (b n) d t k",
            )
            flat_mask = rearrange(mask, "b n d t k -> (b n) d t k")
            estimates = self.apply_mask_and_synthesize(flat_features, flat_mask, subband_length)
            estimates = self.sb_filter.synthesis(estimates)
            estimates = self.trim_or_pad_output(estimates, audio_length)
        return rearrange(estimates, "(b n) c l -> b n c l", b=batch_size, n=self.num_stems)

    def apply_mask_and_synthesize(self, features: Tensor, mask: Tensor, length: int) -> Tensor:
        complex_sp = self.stft_channels_to_complex(features)
        complex_mask = self.stft_channels_to_complex(mask)
        return self.istft(complex_sp * complex_mask, length)

    def stft_analysis(self, x: Tensor) -> Tensor:
        return self.complex_stft_to_channels(self.stft(x))

    def complex_stft_to_channels(self, x: Tensor) -> Tensor:
        return rearrange(torch.view_as_real(x), "b c k t f ri -> b (c f ri) t k")

    def stft_channels_to_complex(self, x: Tensor) -> Tensor:
        x = rearrange(
            x,
            "b (c f ri) t k -> b c k t f ri",
            c=self.audio_channels,
            f=self.stft_bins,
            ri=2,
        )
        return torch.view_as_complex(x.contiguous().float())

    def stft(self, x: Tensor) -> Tensor:
        B, C = x.shape[0:2]
        x = rearrange(x, "b c k l -> (b c k) l")
        x = torch.stft(
            input=x,
            n_fft=self.n_fft,
            hop_length=self.stft_hop_length,
            window=torch.hann_window(self.n_fft, device=x.device),
            normalized=True,
            onesided=False,
            return_complex=True,
        )
        return rearrange(x, "(b c k) f t -> b c k t f", b=B, c=C)

    def istft(self, x: Tensor, length: int) -> Tensor:
        B, C = x.shape[0:2]
        x = rearrange(x, "b c k t f -> (b c k) f t")
        x = torch.istft(
            input=x,
            n_fft=self.n_fft,
            hop_length=self.stft_hop_length,
            window=torch.hann_window(self.n_fft, device=x.device),
            normalized=True,
            onesided=False,
            return_complex=True,
            length=length,
        )
        return rearrange(x, "(b c k) l -> b c k l", b=B, c=C)

    def pad_tensor(self, x: Tensor) -> Tensor:
        pad_t = -x.shape[2] % self.patch_size[0]
        pad_f = -x.shape[3] % self.patch_size[1]
        return F.pad(x, pad=(0, pad_f, 0, pad_t))

    def pad_audio(self, audio: Tensor, multiple_l: int) -> Tensor:
        pad_l = -audio.shape[-1] % multiple_l
        return F.pad(audio, pad=(0, pad_l))

    def trim_or_pad_output(self, out: Tensor, audio_length: int) -> Tensor:
        out = out[..., :audio_length]
        if out.shape[-1] < audio_length:
            out = F.pad(out, pad=(0, audio_length - out.shape[-1]))
        return out
