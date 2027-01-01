"""Model profile metadata and conservative memory estimates."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelProfile:
    name: str
    layer_count: int
    layer_weight_mb: tuple[float, ...]
    kv_cache_mb: float = 0.0
    activation_mb: float = 0.0
    runtime_overhead_mb: float = 512.0
    supports_layer_offload: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("model profile name cannot be empty")
        if self.layer_count < 1 or len(self.layer_weight_mb) != self.layer_count:
            raise ValueError("layer_count must match layer_weight_mb")
        if any(x < 0 for x in (*self.layer_weight_mb, self.kv_cache_mb,
                               self.activation_mb, self.runtime_overhead_mb)):
            raise ValueError("memory estimates cannot be negative")

    @property
    def total_weight_mb(self) -> float:
        return sum(self.layer_weight_mb)

    def estimated_peak_mb(self, resident_layers: int, prefetched_layers: int = 0) -> float:
        resident = min(self.layer_count, max(1, resident_layers))
        prefetched = min(self.layer_count - resident, max(0, prefetched_layers))
        largest = sorted(self.layer_weight_mb, reverse=True)[:resident + prefetched]
        return (sum(largest) + self.kv_cache_mb + self.activation_mb
                + self.runtime_overhead_mb)
