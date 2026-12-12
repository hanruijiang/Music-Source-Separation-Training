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
    "bs_roformer": "configs/viperx/model_bs_roformer_ep_317_sdr_12.9755.yaml",
}
MULTISTEM_CONFIGS = {
    "configs/bs_roformer_sw.yaml": "bs_roformer",
    "configs/sub_roformer_base.yaml": "sub_roformer",
    "configs/sub_roformer_perceptual_ft.yaml": "sub_roformer",
    "configs/scnet_roformer_moises.yaml": "scnet_roformer",
}
def test_selected_model_types():
    from utils.settings import VOCAL_MODEL_TYPES, SUPPORTED_MODEL_TYPES
    assert VOCAL_MODEL_TYPES == frozenset(MODEL_CONFIGS)
    assert SUPPORTED_MODEL_TYPES == frozenset(MODEL_CONFIGS) | set(MULTISTEM_CONFIGS.values())


@pytest.mark.parametrize("model_type", list(MODEL_CONFIGS))
def test_pretrained_configs(model_type):
    from utils.settings import load_config, validate_vocal_config
    config = load_config(str(ROOT / MODEL_CONFIGS[model_type]))
    validate_vocal_config(config)
    assert "vocals" in config.training.instruments
    assert config.inference.num_overlap > 0


def test_model_extras():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = set(project["project"]["optional-dependencies"])
    assert set(MODEL_CONFIGS) | set(MULTISTEM_CONFIGS.values()) <= extras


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


@pytest.mark.parametrize("path,model_type", MULTISTEM_CONFIGS.items())
def test_multistem_config(path, model_type):
    from utils.settings import load_config, validate_model_config, validate_inference_config
    from utils.model_utils import prefer_target_instrument
    config = load_config(str(ROOT / path))
    validate_model_config(config, model_type)
    validate_inference_config(config)
    assert len(prefer_target_instrument(config)) == (6 if model_type == "bs_roformer" else 4)
    assert config.training.target_instrument is None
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
