"""Safe, offline inspection of local Hugging Face-style model metadata.

This module reads small JSON metadata files only. It never imports a model
framework, downloads files, or opens model weight tensors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

SUPPORTED_MODEL_TYPES = {
    "llama", "mistral", "mixtral", "qwen2", "qwen3", "gemma", "gemma2",
    "phi3", "gpt2", "gpt_neox", "falcon",
}
MAX_CONFIG_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ModelInspection:
    directory: str
    model_type: str
    architectures: tuple[str, ...]
    layer_count: int
    hidden_size: int | None
    attention_heads: int | None
    kv_heads: int | None
    intermediate_size: int | None
    vocabulary_size: int | None
    dtype: str | None
    quantization_method: str | None
    quantization_bits: int | None
    weight_files: tuple[str, ...]
    weight_bytes: int
    architecture_supported: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelInspectionError(ValueError):
    """Raised when local model metadata is missing or inconsistent."""


class LocalModelInspector:
    """Inspect a local model directory without loading model weights."""

    def inspect(self, directory: str | Path) -> ModelInspection:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise ModelInspectionError(f"model directory does not exist: {root}")
        config_path = root / "config.json"
        if not config_path.is_file():
            raise ModelInspectionError("config.json not found in model directory")
        if config_path.stat().st_size > MAX_CONFIG_BYTES:
            raise ModelInspectionError("config.json exceeds the 2 MiB safety limit")
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ModelInspectionError(f"cannot read config.json: {exc}") from exc
        if not isinstance(raw, dict):
            raise ModelInspectionError("config.json root must be a JSON object")

        model_type = raw.get("model_type")
        if not isinstance(model_type, str) or not model_type.strip():
            raise ModelInspectionError("config.json must contain a non-empty model_type")
        architectures_raw = raw.get("architectures", [])
        if not isinstance(architectures_raw, list) or not all(
            isinstance(item, str) for item in architectures_raw
        ):
            raise ModelInspectionError("architectures must be a list of strings")
        architectures = tuple(architectures_raw)

        layer_count = self._positive_int(raw, ("num_hidden_layers", "n_layer", "num_layers"))
        hidden_size = self._optional_positive_int(raw, ("hidden_size", "n_embd", "d_model"))
        attention_heads = self._optional_positive_int(
            raw, ("num_attention_heads", "n_head", "num_heads")
        )
        kv_heads = self._optional_positive_int(raw, ("num_key_value_heads",))
        intermediate_size = self._optional_positive_int(
            raw, ("intermediate_size", "n_inner", "ffn_dim")
        )
        vocabulary_size = self._optional_positive_int(raw, ("vocab_size",))
        if attention_heads and hidden_size and hidden_size % attention_heads:
            raise ModelInspectionError("hidden_size must be divisible by attention head count")

        quant = raw.get("quantization_config")
        if quant is not None and not isinstance(quant, dict):
            raise ModelInspectionError("quantization_config must be a JSON object")
        quant_method = quant.get("quant_method") if isinstance(quant, dict) else None
        quant_bits = quant.get("bits") if isinstance(quant, dict) else None
        if quant_method is not None and not isinstance(quant_method, str):
            raise ModelInspectionError("quantization_config.quant_method must be a string")
        if quant_bits is not None and (
            isinstance(quant_bits, bool) or not isinstance(quant_bits, int) or quant_bits < 1
        ):
            raise ModelInspectionError("quantization_config.bits must be a positive integer")

        weight_paths = sorted(
            path for path in root.iterdir()
            if path.is_file() and (
                path.name.endswith(".safetensors") or path.name.endswith(".bin")
            )
        )
        weight_bytes = sum(path.stat().st_size for path in weight_paths)
        warnings: list[str] = []
        supported = model_type.lower() in SUPPORTED_MODEL_TYPES
        if not supported:
            warnings.append(f"architecture '{model_type}' is metadata-only and not in the metadata allowlist")
        if not weight_paths:
            warnings.append("no local .safetensors or .bin weight files found")
        if not quant_method:
            warnings.append("quantization is not declared in config.json; actual weight dtype is unknown")
        warnings.append("weight file sizes include non-layer tensors and are not per-layer measurements")

        return ModelInspection(
            directory=str(root), model_type=model_type, architectures=architectures,
            layer_count=layer_count, hidden_size=hidden_size, attention_heads=attention_heads,
            kv_heads=kv_heads, intermediate_size=intermediate_size,
            vocabulary_size=vocabulary_size,
            dtype=raw.get("torch_dtype") if isinstance(raw.get("torch_dtype"), str) else None,
            quantization_method=quant_method, quantization_bits=quant_bits,
            weight_files=tuple(path.name for path in weight_paths),
            weight_bytes=weight_bytes, architecture_supported=supported,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _positive_int(raw: dict[str, Any], keys: tuple[str, ...]) -> int:
        value = LocalModelInspector._optional_positive_int(raw, keys)
        if value is None:
            raise ModelInspectionError(f"config.json must contain a positive integer: {'/'.join(keys)}")
        return value

    @staticmethod
    def _optional_positive_int(raw: dict[str, Any], keys: tuple[str, ...]) -> int | None:
        for key in keys:
            if key in raw:
                value = raw[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ModelInspectionError(f"{key} must be a positive integer")
                return value
        return None
