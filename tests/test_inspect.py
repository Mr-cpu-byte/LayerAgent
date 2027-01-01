import json

import pytest

from layeragent.inspect import LocalModelInspector, ModelInspectionError


def write_model(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "model-00001.safetensors").write_bytes(b"weights")
    return tmp_path


def test_inspects_supported_local_model_without_loading_weights(tmp_path):
    root = write_model(tmp_path, {
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "num_hidden_layers": 32, "hidden_size": 4096,
        "num_attention_heads": 32, "num_key_value_heads": 8,
        "intermediate_size": 11008, "vocab_size": 32000,
        "torch_dtype": "bfloat16",
        "quantization_config": {"quant_method": "gptq", "bits": 4},
    })
    result = LocalModelInspector().inspect(root)
    assert result.architecture_supported
    assert result.layer_count == 32
    assert result.quantization_method == "gptq"
    assert result.quantization_bits == 4
    assert result.weight_bytes == len(b"weights")
    assert result.to_dict()["model_type"] == "llama"


def test_unknown_architecture_is_metadata_only(tmp_path):
    root = write_model(tmp_path, {"model_type": "unknown_family", "num_hidden_layers": 4})
    result = LocalModelInspector().inspect(root)
    assert not result.architecture_supported
    assert any("metadata-only" in warning for warning in result.warnings)


@pytest.mark.parametrize("config", [
    {}, {"model_type": "llama"}, {"model_type": "llama", "num_hidden_layers": 0},
    {"model_type": "llama", "num_hidden_layers": 4, "num_attention_heads": 3,
     "hidden_size": 10},
    {"model_type": "llama", "num_hidden_layers": 4, "quantization_config": []},
])
def test_rejects_invalid_metadata(tmp_path, config):
    write_model(tmp_path, config)
    with pytest.raises(ModelInspectionError):
        LocalModelInspector().inspect(tmp_path)


def test_missing_config_is_reported(tmp_path):
    with pytest.raises(ModelInspectionError, match="config.json not found"):
        LocalModelInspector().inspect(tmp_path)


def test_non_directory_is_reported(tmp_path):
    file_path = tmp_path / "not-a-directory"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(ModelInspectionError, match="does not exist"):
        LocalModelInspector().inspect(file_path)


def test_large_config_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(" " * (2 * 1024 * 1024 + 1), encoding="utf-8")
    with pytest.raises(ModelInspectionError, match="safety limit"):
        LocalModelInspector().inspect(tmp_path)
