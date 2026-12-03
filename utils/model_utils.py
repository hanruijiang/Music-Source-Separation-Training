"""Inference-only demixing, augmentation and checkpoint utilities."""
import os
import shutil
from typing import Dict, List, Union

import numpy as np
import torch
import torch.nn as nn
from ml_collections import ConfigDict
from tqdm.auto import tqdm

from utils.settings import get_amp_dtype


def compile_model(model: torch.nn.Module) -> torch.nn.Module:
    """Compile inference for a single device, using fixed-size demix batches.

    Roformer transformer blocks and band modules are compiled in place.
    """
    # triton builds its helper module with the compiler from CC env var; if it points to a missing
    # executable (e.g. "cc -mavx2" on Windows), drop it so triton uses its bundled TinyCC / MSVC
    cc = os.environ.get("CC")
    if cc and shutil.which(cc.split()[0]) is None:
        print(f"torch.compile: CC='{cc}' not found, ignore it for triton")
        os.environ.pop("CC")

    # Let PyTorch choose its writable cache directory; respect user overrides.
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

    if all(hasattr(model, name) for name in ("layers", "band_split", "mask_estimators")):
        print("Use torch.compile for model submodules (first batch will be slower due to compilation)")
        for layer in model.layers:
            for block in layer:
                block.compile(dynamic=False)
        model.band_split.compile(dynamic=False)
        for mask_estimator in model.mask_estimators:
            mask_estimator.compile(dynamic=False)
        model.compiled_submodules = True
        return model

    print("Use torch.compile for model (first batch will be slow due to compilation)")
    return torch.compile(model, dynamic=False)


def is_compiled_model(model: torch.nn.Module) -> bool:
    model = getattr(model, "module", model)  # DataParallel wrapper
    return hasattr(model, "_orig_mod") or getattr(model, "compiled_submodules", False)


def bigshifts_wrapper(
    config: ConfigDict,
    model: torch.nn.Module,
    mix: Union[np.ndarray, torch.Tensor],
    device: torch.device,
    pbar: bool = False,
    bigshifts: int = 1
) -> Dict[str, np.ndarray]:
    """BigShifts wrapper for inference-time demixing."""

    if bigshifts <= 0:
        bigshifts = 1

    if isinstance(mix, torch.Tensor):
        mix = mix.detach().cpu().numpy()

    shift_in_samples = mix.shape[1] // bigshifts
    shifts = [x * shift_in_samples for x in range(bigshifts)]
    results = []

    if pbar:
        shifts_iterator = tqdm(shifts, desc="BigShifts passes...", leave=False)
    else:
        shifts_iterator = shifts

    for shift in shifts_iterator:
        shifted_mix = np.concatenate((mix[:, -shift:], mix[:, :-shift]), axis=-1)
        sources = demix(config, model, shifted_mix, device, pbar=pbar)

        unshifted = {
            k: np.concatenate((v[..., shift:], v[..., :shift]), axis=-1)
            for k, v in sources.items()
        }
        results.append(unshifted)

    return {k: np.mean([r[k] for r in results], axis=0) for k in results[0]}


def demix(
    config: ConfigDict,
    model: torch.nn.Module,
    mix: Union[np.ndarray, torch.Tensor],
    device: torch.device,
    pbar: bool = False
) -> Dict[str, np.ndarray]:
    """
    Perform audio source separation with a given model.

    Supports overlapping chunk-based inference with optional progress bar display.
    Handles padding, fading, and batching to reduce artifacts during separation.

    Args:
        config (ConfigDict): Configuration object with audio and inference
            parameters (chunk size, overlap, batch size, etc.).
        model (torch.nn.Module): Source separation model for inference.
        mix (Union[np.ndarray, torch.Tensor]): Input audio array of shape (channels, time).
        device (torch.device): Device on which to run inference (CPU or CUDA).
        pbar (bool, optional): If True, show a progress bar during chunk
            processing. Defaults to False.

    Returns:
        Dict[str, np.ndarray]: Mapping of instrument names to estimated waveforms.
    """

    mix = torch.tensor(mix, dtype=torch.float32)

    num_instruments = len(prefer_target_instrument(config))

    # keep whole track and accumulators on GPU (avoids per chunk transfers and slow CPU accumulation)
    acc_device = _get_accumulation_device(device, (num_instruments + 1) * mix.numel() * 4 * 1.5)
    mix = mix.to(acc_device)

    if 'chunk_size' in config.inference:
        chunk_size = config.inference.chunk_size
    else:
        chunk_size = config.audio.chunk_size
    num_overlap = config.inference.num_overlap
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError('chunk_size must be a positive integer')
    if type(num_overlap) is not int or not 1 <= num_overlap <= chunk_size:
        raise ValueError('num_overlap must be an integer between 1 and chunk_size')
    step = chunk_size // num_overlap
    hamming = config.inference.get('window') == 'hamming'
    border = chunk_size - step
    fade_size = min(chunk_size // 10, border)
    length_init = mix.shape[-1]
    windowing_array = (torch.hamming_window(chunk_size, periodic=True, device=acc_device)
                       if hamming else _getWindowingArray(chunk_size, fade_size).to(acc_device))
    if not hamming and length_init > 2 * border and border > 0:
        mix = nn.functional.pad(mix, (border, border), mode="reflect")

    batch_size = config.inference.batch_size
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('batch_size must be a positive integer')
    pad_batch = is_compiled_model(model)

    use_amp = getattr(config.training, 'use_amp', True)
    amp_dtype = get_amp_dtype(config)
    amp_enabled = use_amp and torch.device(device).type == 'cuda'
    if amp_enabled and amp_dtype == torch.bfloat16:
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError('CUDA device does not support bfloat16 AMP; use float16 or disable AMP')

    with torch.amp.autocast(device_type='cuda', dtype=amp_dtype, enabled=amp_enabled):
        # Use no_grad because some models populate mutable lazy inference caches.
        with torch.no_grad():
            # Initialize result and counter tensors (counter is the same for all instruments and channels)
            req_shape = (num_instruments,) + mix.shape
            result = torch.zeros(req_shape, dtype=torch.float32, device=acc_device)
            counter = torch.zeros(mix.shape[-1], dtype=torch.float32, device=acc_device)

            i = 0
            batch_data = []
            batch_locations = []
            if pbar:
                progress_bar = tqdm(
                    total=mix.shape[1], desc="Processing audio chunks", leave=False
                )
            else:
                progress_bar = None

            # The official SubRoformer path stops after the first segment that
            # covers the end, padding that segment with zeros.
            segment_end = (1 + max(0, (length_init - chunk_size + step - 1) // step)) * step if hamming else mix.shape[1]
            while i < segment_end:
                # Extract chunk and apply padding if necessary
                part = mix[:, i:i + chunk_size].to(device)
                chunk_len = part.shape[-1]
                if not hamming and chunk_len > chunk_size // 2:
                    pad_mode = "reflect"
                else:
                    pad_mode = "constant"
                part = nn.functional.pad(part, (0, chunk_size - chunk_len), mode=pad_mode, value=0)

                batch_data.append(part)
                batch_locations.append((i, chunk_len))
                i += step

                # Process batch if it's full or the end is reached
                if len(batch_data) >= batch_size or i >= segment_end:
                    arr = torch.stack(batch_data, dim=0)
                    if pad_batch and arr.shape[0] < batch_size:
                        # keep batch shape constant for compiled model (avoid recompilation)
                        arr = nn.functional.pad(arr, (0, 0, 0, 0, 0, batch_size - arr.shape[0]))
                    x = model(arr).to(acc_device, torch.float32)
                    if x.ndim == 3:
                        x = x.unsqueeze(1)
                    expected = (arr.shape[0], num_instruments, mix.shape[0], chunk_size)
                    if tuple(x.shape) != expected:
                        raise RuntimeError(f'Model output shape {tuple(x.shape)} does not match {expected}')

                    for j, (start, seg_len) in enumerate(batch_locations):
                        first = start == 0
                        last = start + step >= mix.shape[1]
                        window = windowing_array.clone() if not hamming and fade_size and (first or last) else windowing_array
                        if not hamming and fade_size and first:
                            window[:fade_size] = 1
                        if not hamming and fade_size and last:
                            window[-fade_size:] = 1
                        result[..., start:start + seg_len] += x[j, ..., :seg_len] * window[..., :seg_len]
                        counter[start:start + seg_len] += window[..., :seg_len]

                    batch_data.clear()
                    batch_locations.clear()

                if progress_bar:
                    progress_bar.update(step)

            if progress_bar:
                progress_bar.close()

            # Compute final estimated sources
            estimated_sources = result.div_(counter)

            # Remove overlap padding.
            if not hamming and length_init > 2 * border and border > 0:
                estimated_sources = estimated_sources[..., border:-border]

            estimated_sources = estimated_sources.cpu().numpy()
            np.nan_to_num(estimated_sources, copy=False, nan=0.0)

    return dict(zip(prefer_target_instrument(config), estimated_sources))

def apply_tta(
    config,
    model: torch.nn.Module,
    mix: np.ndarray,
    waveforms_orig: dict[str, np.ndarray],
    device: torch.device,
    bigshifts: int = 1,
    pbar: bool = False
) -> dict[str, np.ndarray]:
    """
    Enhance source separation results using Test-Time Augmentation (TTA).

    Applies augmentations such as channel reversal and polarity inversion to
    the input mixture, reprocesses with the model, and combines the results
    with the original predictions by averaging.

    Args:
        config: Configuration object with model and inference parameters.
        model (torch.nn.Module): Trained source separation model.
        mix (np.ndarray): Input mixture array of shape (channels, time).
        waveforms_orig (dict[str, np.ndarray]): Dictionary of separated
            sources before augmentation.
        device (torch.device): Computation device (CPU or CUDA).

    Returns:
        dict[str, np.ndarray]: Dictionary of separated sources after applying TTA.
    """

    # Create augmentations: channel inversion and polarity inversion
    track_proc_list = [mix[::-1].copy(), -1.0 * mix.copy()]

    # Process each augmented mixture
    for i, augmented_mix in enumerate(track_proc_list):
        waveforms = bigshifts_wrapper(
            config,
            model,
            augmented_mix,
            device,
            bigshifts=bigshifts,
            pbar=pbar
        )
        for el in waveforms:
            if i == 0:
                waveforms_orig[el] += waveforms[el][::-1].copy()
            else:
                waveforms_orig[el] -= waveforms[el]

    # Average the results across augmentations
    for el in waveforms_orig:
        waveforms_orig[el] /= len(track_proc_list) + 1

    return waveforms_orig


def _get_accumulation_device(device: Union[torch.device, str], required_bytes: float) -> torch.device:
    """
    Choose device to store the whole track and overlap-add accumulators in demix.

    Use the CUDA device if the buffers take less than half of its available memory
    (free + cached by PyTorch allocator), otherwise fall back to CPU (e.g. for very long tracks).
    """
    device = torch.device(device)
    if device.type != 'cuda':
        return torch.device('cpu')
    free, _ = torch.cuda.mem_get_info(device)
    available = free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return device if required_bytes < 0.5 * available else torch.device('cpu')


def _getWindowingArray(window_size: int, fade_size: int) -> torch.Tensor:
    """
    Generate a windowing array with a linear fade-in at the beginning and a fade-out at the end.

    This function creates a window of size `window_size` where the first `fade_size` elements
    linearly increase from 0 to 1 (fade-in) and the last `fade_size` elements linearly decrease
    from 1 to 0 (fade-out). The middle part of the window is filled with ones.

    Parameters:
    ----------
    window_size : int
        The total size of the window.
    fade_size : int
        The size of the fade-in and fade-out regions.

    Returns:
    -------
    torch.Tensor
        A tensor of shape (window_size,) containing the generated windowing array.

    Example:
    -------
    If `window_size=10` and `fade_size=3`, the output will be:
    tensor([0.0000, 0.5000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 0.5000, 0.0000])
    """

    fadein = torch.linspace(0, 1, fade_size)
    fadeout = torch.linspace(1, 0, fade_size)

    window = torch.ones(window_size)
    if fade_size:
        window[-fade_size:] = fadeout
        window[:fade_size] = fadein
    return window


def prefer_target_instrument(config: ConfigDict) -> List[str]:
    """
        Return the list of target instruments based on the configuration.
        If a specific target instrument is specified in the configuration,
        it returns a list with that instrument. Otherwise, it returns the list of instruments.

        Parameters:
        ----------
        config : ConfigDict
            Configuration object containing the list of instruments or the target instrument.

        Returns:
        -------
        List[str]
            A list of target instruments.
        """
    if getattr(config.training, 'target_instrument', None):
        return [config.training.target_instrument]
    else:
        return config.training.instruments


def strip_compile_prefix(state_dict: dict) -> dict:
    """
    Remove the `_orig_mod.` parts that torch.compile (not in place) adds to state_dict keys,
    e.g. "blocks.0._orig_mod.time_block.norm1.scale" -> "blocks.0.time_block.norm1.scale".
    This preserves compatibility with compiled inference checkpoints.
    """
    if not any('_orig_mod.' in k for k in state_dict):
        return state_dict
    return {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}



class STFT:
    """Subband-sliced STFT/ISTFT helper shared by convolutional vocal models."""

    def __init__(self, config):
        self.n_fft = config.n_fft
        self.hop_length = config.hop_length
        self.window = torch.hann_window(window_length=self.n_fft, periodic=True)
        self.dim_f = config.dim_f

    def __call__(self, x):
        window = self.window.to(x.device)
        batch_dims = x.shape[:-2]
        c, t = x.shape[-2:]
        x = x.reshape([-1, t])
        x = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            center=True,
            return_complex=True
        )
        x = torch.view_as_real(x)
        x = x.permute([0, 3, 1, 2])
        x = x.reshape([*batch_dims, c, 2, -1, x.shape[-1]]).reshape([*batch_dims, c * 2, -1, x.shape[-1]])
        return x[..., :self.dim_f, :]

    def inverse(self, x):
        window = self.window.to(x.device)
        batch_dims = x.shape[:-3]
        c, f, t = x.shape[-3:]
        n = self.n_fft // 2 + 1
        f_pad = torch.zeros([*batch_dims, c, n - f, t]).to(x.device)
        x = torch.cat([x, f_pad], -2)
        x = x.reshape([*batch_dims, c // 2, 2, n, t]).reshape([-1, 2, n, t])
        x = x.permute([0, 2, 3, 1])
        x = x[..., 0] + x[..., 1] * 1.j
        x = torch.istft(x, n_fft=self.n_fft, hop_length=self.hop_length, window=window, center=True)
        x = x.reshape([*batch_dims, 2, -1])
        return x


def load_start_checkpoint(model: torch.nn.Module, old_model) -> None:
    """Load a **full** inference checkpoint, strictly, without LoRA/fine-tuning.

    Accepts raw state dicts as well as wrapped checkpoint dicts. Only load
    checkpoints from trusted sources (torch.load may unpickle Python objects).
    """
    state = old_model
    for key in ('state', 'state_dict', 'model_state_dict'):
        if isinstance(state, dict) and key in state:
            state = state[key]
    if not isinstance(state, dict):
        raise ValueError('Checkpoint must contain a model state dict')
    model.load_state_dict(strip_compile_prefix(state), strict=True)
