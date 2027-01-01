"""Memory-aware execution planning. This module does not run inference."""
from dataclasses import dataclass
from .config import ExecutionConfig
from .profiles import ModelProfile


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    mode: str
    resident_layers: int
    prefetch_layers: int
    estimated_peak_mb: float
    budget_mb: float | None
    fits_budget: bool
    reason: str


class LayerExecutionManager:
    def __init__(self, config: ExecutionConfig) -> None:
        self.config = config

    def _plan(self, profile: ModelProfile, mode: str, resident: int,
              prefetch: int, reason: str) -> ExecutionPlan:
        peak = profile.estimated_peak_mb(resident, prefetch)
        budget = None if self.config.ram_limit_gb is None else self.config.ram_limit_gb * 1024
        return ExecutionPlan(mode, min(profile.layer_count, resident),
                             min(max(0, profile.layer_count - resident), prefetch),
                             peak, budget, budget is None or peak <= budget, reason)

    def create_plan(self, profile: ModelProfile) -> ExecutionPlan:
        if self.config.mode == "sequential":
            return self._plan(profile, "sequential", 1, 0, "sequential mode explicitly selected")
        resident = min(profile.layer_count, self.config.loaded_layers)
        prefetch = min(profile.layer_count - resident, self.config.prefetch_layers)
        if self.config.mode == "prefetch":
            candidate = self._plan(profile, "prefetch", resident, prefetch,
                                   "configured prefetch plan fits budget")
            if candidate.fits_budget:
                return candidate
            return self._plan(profile, "sequential", 1, 0,
                              "prefetch exceeds budget; sequential fallback")

        for r in range(resident, 0, -1):
            for p in range(prefetch, -1, -1):
                candidate = self._plan(profile, "auto", r, p,
                                       "largest configured safe window selected")
                if candidate.fits_budget:
                    return candidate
        return self._plan(profile, "sequential", 1, 0,
                          "even sequential estimate exceeds budget; runtime must refuse")
