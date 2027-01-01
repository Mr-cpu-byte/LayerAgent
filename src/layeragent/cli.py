"""LayerAgent command line."""
import argparse
import json
from pathlib import Path
from .config import ExecutionConfig
from .execution import LayerExecutionManager
from .profiles import ModelProfile


def main() -> None:
    parser = argparse.ArgumentParser(prog="layeragent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("config", help="show default configuration")
    plan_parser = commands.add_parser("plan", help="preview an illustrative execution plan")
    plan_parser.add_argument("--config")
    args = parser.parse_args()
    config_path = getattr(args, "config", None)
    config = ExecutionConfig.load(config_path) if config_path and Path(config_path).exists() else ExecutionConfig()
    if args.command == "config":
        print(json.dumps(config.to_dict(), indent=2))
        return
    profile = ModelProfile("illustrative-only", 12, (900.0,) * 12,
                           kv_cache_mb=700, activation_mb=450, runtime_overhead_mb=600)
    plan = LayerExecutionManager(config).create_plan(profile)
    print(json.dumps({"illustrative_only": True, "profile": profile.name,
        "plan": {"mode": plan.mode, "resident_layers": plan.resident_layers,
        "prefetch_layers": plan.prefetch_layers, "estimated_peak_mb": plan.estimated_peak_mb,
        "budget_mb": plan.budget_mb, "fits_budget": plan.fits_budget,
        "reason": plan.reason}}, indent=2))


if __name__ == "__main__":
    main()
