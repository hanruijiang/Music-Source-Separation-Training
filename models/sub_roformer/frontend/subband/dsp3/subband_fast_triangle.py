"""FIR subband analysis and synthesis with fixed-point modulation."""

from torch import Tensor

from ..dsp.subband_fast_triangle import SubbandFilter as FIRSubbandFilter
from .utils import shift_frequency


class SubbandFilter(FIRSubbandFilter):
    """Apply fixed-point modulation to FIR subbands."""

    def _shift(self, inputs: Tensor, frequencies: Tensor, stride: int = 1) -> Tensor:
        return shift_frequency(inputs, frequencies, self.sr, stride)
