"""Validated execution configuration."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    mode: str = "auto"
    ram_limit_gb: float | None = 8
    loaded_layers: int = 2
    prefetch_layers: int = 2
    layers_per_group: int = 1
    auto_optimize: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"sequential", "prefetch", "auto"}:
            raise ValueError("mode must be sequential, prefetch, or auto")
        if self.ram_limit_gb is not None and self.ram_limit_gb <= 0:
            raise ValueError("ram_limit_gb must be positive or None")
        for key in ("loaded_layers", "prefetch_layers", "layers_per_group"):
            if getattr(self, key) < 1:
                raise ValueError(f"{key} must be at least 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExecutionConfig":
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown configuration keys: {', '.join(sorted(unknown))}")
        return cls(**raw)

    @classmethod
    def load(cls, path: str | Path) -> "ExecutionConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("configuration root must be a JSON object")
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
