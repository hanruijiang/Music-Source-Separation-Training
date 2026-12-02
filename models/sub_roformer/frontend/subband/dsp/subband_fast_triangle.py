
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import firwin, firwin2
from torch import Tensor



class SubbandFilter(nn.Module):
    r"""Shared FIR filter initialization for DSP3."""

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
