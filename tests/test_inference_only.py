"""Contract tests for selected pretrained vocal and multistem models."""
from pathlib import Path
import ast
import subprocess
import sys
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIGS = {
    "mdx23c": "configs/config_vocals_mdx23c.yaml",
    "segm_models": "configs/config_vocals_segm_models.yaml",
    "bs_roformer": "configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml",
    "mel_band_roformer": "configs/KimberleyJensen/config_vocals_mel_band_roformer_kj.yaml",
    "bs_polarformer": "configs/model_bs_polarformer_float16.yaml",
}
MULTISTEM_CONFIGS = {
    "configs/bs_roformer_sw.yaml": "bs_roformer",
    "configs/sub_roformer_perceptual_ft.yaml": "sub_roformer",
    "configs/scnet_roformer_moises.yaml": "scnet_roformer",
}
MODEL_FILES = {
    "mdx23c_tfc_tdf_v3.py", "segm_models.py",
    "bs_roformer/__init__.py", "bs_roformer/attend.py",
    "bs_roformer/bs_roformer.py", "bs_roformer/mel_band_roformer.py",
}


def test_selected_model_types():
    from utils.settings import VOCAL_MODEL_TYPES, SUPPORTED_MODEL_TYPES
    assert VOCAL_MODEL_TYPES == frozenset(MODEL_CONFIGS)
    assert SUPPORTED_MODEL_TYPES == frozenset(MODEL_CONFIGS) | set(MULTISTEM_CONFIGS.values())


def test_only_selected_checkpoint_presets_and_needed_modules():
    presets = {str(p.relative_to(ROOT)) for p in (ROOT / "configs").rglob("*.yaml")}
    model_files = {str(p.relative_to(ROOT / "models"))
                   for p in (ROOT / "models").rglob("*.py")}
    assert presets == set(MODEL_CONFIGS.values()) | set(MULTISTEM_CONFIGS)
    assert model_files == MODEL_FILES | {
        "scnet_roformer/__init__.py",
        "scnet_roformer/scnet_roformer.py",
        "sub_roformer/__init__.py",
        "sub_roformer/frontend/__init__.py",
        "sub_roformer/frontend/subband/__init__.py",
        "sub_roformer/frontend/subband/dsp/__init__.py",
        "sub_roformer/frontend/subband/dsp/analytic.py",
        "sub_roformer/frontend/subband/dsp/banks.py",
        "sub_roformer/frontend/subband/dsp/convolve.py",
        "sub_roformer/frontend/subband/dsp/inference_optimized.py",
        "sub_roformer/frontend/subband/dsp/overlap_add.py",
        "sub_roformer/frontend/subband/dsp/subband_fast_triangle.py",
        "sub_roformer/frontend/subband/dsp/upsample.py",
        "sub_roformer/frontend/subband/dsp/utils.py",
        "sub_roformer/frontend/subband/dsp3/__init__.py",
        "sub_roformer/frontend/subband/dsp3/cpu_kernel.py",
        "sub_roformer/frontend/subband/dsp3/cuda_kernel.py",
        "sub_roformer/frontend/subband/dsp3/inference_optimized.py",
        "sub_roformer/frontend/subband/dsp3/mps_kernel.py",
        "sub_roformer/frontend/subband/dsp3/subband_fast_triangle.py",
        "sub_roformer/frontend/subband/dsp3/utils.py",
        "sub_roformer/sub_roformer.py",
    }


@pytest.mark.parametrize("model_type", list(MODEL_CONFIGS))
def test_pretrained_configs_have_only_inference_metadata(model_type):
    from utils.settings import load_config, validate_vocal_config
    config = load_config(str(ROOT / MODEL_CONFIGS[model_type]))
    validate_vocal_config(config)
    assert set(config) == {"audio", "model", "training", "inference"}
    assert set(config.training) == {"instruments", "target_instrument", "use_amp"}
    assert "vocals" in config.training.instruments
    assert config.inference.num_overlap > 0


def test_polarformer_is_bs_roformer_with_pope():
    from utils.settings import load_config
    config = load_config(str(ROOT / MODEL_CONFIGS["bs_polarformer"]))
    model = config.model
    assert model.use_pope is True
    assert model.dim == 256 and model.depth == 12
    assert model.stft_hop_length == 512
    assert model.num_stems == 1
    assert sum(model.freqs_per_bands) == model.dim_freqs_in == 1025
    src = (ROOT / "utils/settings.py").read_text()
    assert '"bs_roformer", "bs_polarformer"' in src
    assert "BS PolarFormer requires model.use_pope: true" in src


def test_only_required_model_extras():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = set(project["project"]["optional-dependencies"])
    assert extras == {*MODEL_CONFIGS, *MULTISTEM_CONFIGS.values(), "spectrogram", "metrics", "test"}
    assert project["project"]["optional-dependencies"]["metrics"] == ["torchaudio>=2.6.0"]
    assert "PoPE-pytorch" in project["project"]["optional-dependencies"]["bs_polarformer"]
    assert "PoPE-pytorch" not in project["project"]["optional-dependencies"]["bs_roformer"]


def test_no_online_imagenet_download_in_segm():
    src = (ROOT / "models/segm_models.py").read_text()
    assert 'encoder_weights="imagenet"' not in src
    assert "encoder_weights=None" in src


def test_cli_and_api():
    from utils.settings import parse_args_inference
    with pytest.raises(ValueError, match="Unsupported inference options"):
        parse_args_inference({"train_lora_loralib": True})
    completed = subprocess.run([sys.executable, str(ROOT / "inference.py"), "--help"],
                               capture_output=True, text=True, check=True)
    for model_type in set(MODEL_CONFIGS) | set(MULTISTEM_CONFIGS.values()):
        assert model_type in completed.stdout
    tree = ast.parse((ROOT / "inference.py").read_text())
    func_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {"proc_folder", "separate_folder", "main"} <= func_names


def test_no_training_or_gui():
    for path in ("train.py", "valid.py", "ensemble.py", "train_ddp.py", "gui", "scripts"):
        assert not (ROOT / path).exists()


def test_repository_links_point_to_this_fork():
    repository = "https://github.com/hanruijiang/Music-Source-Separation-Training"
    readme = (ROOT / "README.md").read_text()
    docs = (ROOT / "docs/inference.md").read_text()
    assert f"[hanruijiang/Music-Source-Separation-Training]({repository})" in readme
    assert repository in docs
    # Keep original author attribution and verified upstream weight downloads.
    old = "https://github.com/ZFTurbo/Music-Source-Separation-Training"
    assert f"{old}/releases/download/" in readme
    assert f"Repository = \"{repository}\"" in (ROOT / "pyproject.toml").read_text()

@pytest.mark.parametrize("path,model_type", MULTISTEM_CONFIGS.items())
def test_multistem_config(path, model_type):
    from utils.settings import load_config, validate_model_config, validate_inference_config
    from utils.model_utils import prefer_target_instrument
    config = load_config(str(ROOT / path))
    validate_model_config(config, model_type)
    validate_inference_config(config)
    assert set(config) == {"audio", "model", "training", "inference"}
    assert set(config.training) == {"instruments", "target_instrument", "use_amp"}
    assert len(prefer_target_instrument(config)) == (6 if model_type == "bs_roformer" else 4)
    assert config.training.target_instrument is None
    if model_type == "sub_roformer":
        assert config.model.fusion_type == "silu"
        assert config.model.sample_rate == config.audio.sample_rate == 48000
    config.training.instruments = list(reversed(config.training.instruments))
    with pytest.raises(ValueError, match="ordered stems"):
        validate_model_config(config, model_type)


@pytest.mark.parametrize("path,model_type", MULTISTEM_CONFIGS.items())
def test_multistem_demix_contract(path, model_type):
    import numpy as np
    import torch
    from utils.settings import load_config
    from utils.model_utils import demix, apply_tta, bigshifts_wrapper
    config = load_config(str(ROOT / path))
    config.audio.chunk_size = 64
    config.inference.batch_size = 2
    config.inference.num_overlap = 2
    n = len(config.training.instruments)
    class IdentityStems(torch.nn.Module):
        def forward(self, audio):
            return audio[:, None].repeat(1, n, 1, 1)
    model = IdentityStems().eval()
    mix = np.random.default_rng(0).normal(size=(2, 257)).astype(np.float32)
    device = torch.device("cpu")
    for estimates in (
        demix(config, model, mix, device),
        bigshifts_wrapper(config, model, mix, device, bigshifts=2),
        apply_tta(config, model, mix, demix(config, model, mix, device), device),
    ):
        assert list(estimates) == list(config.training.instruments)
        for wave in estimates.values():
            assert wave.shape == mix.shape
            np.testing.assert_allclose(wave, mix, rtol=1e-5, atol=1e-5)
