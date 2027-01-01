from layeragent.config import ExecutionConfig
from layeragent.execution import LayerExecutionManager
from layeragent.profiles import ModelProfile


def sample() -> ModelProfile:
    return ModelProfile("sample", 8, (500.0,) * 8, 400, 300, 300)


def test_auto_uses_target_window_when_fits() -> None:
    plan = LayerExecutionManager(ExecutionConfig()).create_plan(sample())
    assert (plan.mode, plan.resident_layers, plan.prefetch_layers) == ("auto", 2, 2)
    assert plan.fits_budget


def test_auto_reduces_window_to_fit() -> None:
    plan = LayerExecutionManager(ExecutionConfig(ram_limit_gb=1.5)).create_plan(sample())
    assert plan.fits_budget
    assert (plan.resident_layers, plan.prefetch_layers) == (1, 0)


def test_sequential_over_budget_is_reported() -> None:
    plan = LayerExecutionManager(ExecutionConfig(ram_limit_gb=0.5)).create_plan(sample())
    assert not plan.fits_budget


def test_prefetch_falls_back_to_sequential() -> None:
    plan = LayerExecutionManager(ExecutionConfig(mode="prefetch", ram_limit_gb=1.5)).create_plan(sample())
    assert plan.mode == "sequential"
    assert plan.fits_budget


def test_sequential_has_no_prefetch() -> None:
    plan = LayerExecutionManager(ExecutionConfig(mode="sequential")).create_plan(sample())
    assert plan.resident_layers == 1
    assert plan.prefetch_layers == 0
