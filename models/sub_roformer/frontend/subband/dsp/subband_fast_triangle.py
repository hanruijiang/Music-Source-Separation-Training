
import math

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import firwin, firwin2
from torch import Tensor

from .analytic import analytic_to_real, real_to_analytic
from .convolve import polyphase_fftconvolve
from .upsample import polyphase_fftupsample


class SubbandFilter(nn.Module):
    """FIR subband analysis and synthesis."""

    def __init__(
        self,
        sr: int,
        banks: list[tuple[int, int]],
        factor: int,
        chunk_size = 4,
        bandpass_filter_len = 48000,
        upsample_filter_len = 12000
    ):
        r"""
        k: n_bands
        m: filter_len
        """

        super().__init__()

        self.sr = sr
        self.banks = banks
        self.window_type = "hamming"
        self.factor = factor
        self.chunk_size = chunk_size
        self.bandpass_filter_len = bandpass_filter_len
        self.upsample_filter_len = upsample_filter_len

        # Bandpass filter
        n_banks = len(banks)
        N = self.bandpass_filter_len - 1
        w = torch.zeros((n_banks, self.bandpass_filter_len))  # (k, n)
        for i in range(n_banks):
            if i == 0:
                w[i, 1 : ] = self.lowpass(banks[i], N)
            elif i == n_banks - 1:
                w[i, 1 :] = self.highpass(banks[i], N)
            else:
                w[i, 1 :] = self.bandpass(banks[i], N)
        self.register_buffer("w", w)  # (k, n)

        # Check Nyquist sampling rate
        bandwidths = [bank[-1] - bank[0] for bank in banks]  # (k,)
        assert max(bandwidths) <= sr / self.factor

        # Center frequency
        self.register_buffer("f_center", Tensor([np.mean(bank) for bank in banks]))  # (k,)

        # Upsample filter
        up = torch.zeros(self.upsample_filter_len)
        up[1 :] = torch.from_numpy(firwin(
            numtaps=self.upsample_filter_len - 1,
            cutoff=1. / self.factor,
            pass_zero="lowpass",
            window="hamming"
        ))
        self.register_buffer("up", up)

    def _shift(self, inputs: Tensor, frequencies: Tensor, stride: int = 1) -> Tensor:
        if frequencies.dtype in (torch.float16, torch.bfloat16):
            frequencies = frequencies.float()
        omega = frequencies / (self.sr / 2) * math.pi
        positions = torch.arange(inputs.shape[-1], device=inputs.device) * stride
        return inputs * torch.exp(1j * omega[:, None] * positions[None, :])

    def analysis(self, x: Tensor) -> Tensor:
        """Convert [batch, channels, samples] to decimated complex subbands."""
        batch, channels, length = x.shape
        analytic = real_to_analytic(x).reshape(batch * channels, length)
        band_count = len(self.banks)
        downsampled_length = math.ceil(length / self.factor)
        output = analytic.new_empty((batch * channels, band_count, downsampled_length))
        for start in range(0, band_count, self.chunk_size):
            end = min(start + self.chunk_size, band_count)
            subbands = polyphase_fftconvolve(analytic, self.w[start:end], self.factor)
            output[:, start:end] = self._shift(subbands, -self.f_center[start:end], self.factor)
        return output.reshape(batch, channels, band_count, downsampled_length)

    def synthesis(self, x: Tensor) -> Tensor:
        """Reconstruct [batch, channels, samples] from complex subbands."""
        batch, channels, band_count, downsampled_length = x.shape
        subbands = x.reshape(batch * channels, band_count, downsampled_length)
        length = downsampled_length * self.factor
        output = x.new_zeros((batch * channels, length))
        for start in range(0, band_count, self.chunk_size):
            end = min(start + self.chunk_size, band_count)
            band_chunk = subbands[:, start:end].reshape(-1, downsampled_length)
            interpolated = polyphase_fftupsample(band_chunk * self.factor, self.up, self.factor)
            interpolated = interpolated.reshape(batch * channels, end - start, length)
            modulated = self._shift(interpolated, self.f_center[start:end])
            output.add_(modulated.sum(dim=1))
        return analytic_to_real(output.reshape(batch, channels, length))

    def lowpass(self, banks: list[float], n: int) -> Tensor:
        h = firwin2(
            numtaps=n,
            freq=banks + [self.sr / 2],
            gain=[1., 0., 0.],
            fs=self.sr,
            window=self.window_type
        )
        return torch.from_numpy(h)  # (n,)

    def bandpass(self, banks: list[float], n: int) -> Tensor:
        if banks[0] == 0:
            h = firwin2(
                numtaps=n,
                freq=banks + [self.sr / 2],
                gain=[0., 1., 0., 0.],
                fs=self.sr,
                window=self.window_type
            )
        elif banks[-1] == self.sr / 2:
            h = firwin2(
                numtaps=n,
                freq=[0.] + banks,
                gain=[0., 0., 1., 0.],
                fs=self.sr,
                window=self.window_type
            )
        else:
            h = firwin2(
                numtaps=n,
                freq=[0.] + banks + [self.sr / 2],
                gain=[0., 0., 1., 0., 0.],
                fs=self.sr,
                window=self.window_type
            )
        return torch.from_numpy(h)  # (n,)

    def highpass(self, banks: list[float], n: int) -> Tensor:
        h = firwin2(
            numtaps=n,
            freq=[0.] + banks,
            gain=[0., 0., 1.],
            fs=self.sr,
            window=self.window_type
        )
        return torch.from_numpy(h)  # (n,)
