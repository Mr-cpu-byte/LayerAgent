import pytest
from layeragent.config import ExecutionConfig


def test_defaults() -> None:
    assert ExecutionConfig().to_dict() == {
        "mode": "auto", "ram_limit_gb": 8, "loaded_layers": 2,
        "prefetch_layers": 2, "layers_per_group": 1, "auto_optimize": True}


@pytest.mark.parametrize("data", [
    {"mode": "nope"}, {"ram_limit_gb": 0}, {"loaded_layers": 0},
    {"prefetch_layers": 0}, {"layers_per_group": 0}, {"other": 1}])
def test_invalid_config(data: dict) -> None:
    with pytest.raises(ValueError):
        ExecutionConfig.from_dict(data)


def test_save_load(tmp_path) -> None:
    path = tmp_path / "execution.json"
    config = ExecutionConfig()
    config.save(path)
    assert ExecutionConfig.load(path) == config
