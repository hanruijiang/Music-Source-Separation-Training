"""Inference FFT caching with DSP3 modulation."""

from ..dsp.inference_optimized import InferenceSubbandFilter as CachedSubbandFilter

from .subband_fast_triangle import SubbandFilter


class InferenceSubbandFilter(CachedSubbandFilter, SubbandFilter):
    """Cache FFTs on MPS and optionally cache the CUDA synthesis spectrum."""

    def __init__(self, source: SubbandFilter):
        super().__init__(source)
        self.cache_cuda_synthesis = False

    def analysis(self, inputs):
        if inputs.device.type != "mps":
            return SubbandFilter.analysis(self, inputs)
        return super().analysis(inputs)

    def synthesis(self, inputs):
        device = inputs.device.type
        if device == "mps" or (device == "cuda" and self.cache_cuda_synthesis):
            return super().synthesis(inputs)
        return SubbandFilter.synthesis(self, inputs)
