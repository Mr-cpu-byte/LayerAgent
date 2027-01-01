# LayerAgent
Version 0.1.0 — foundation

Windows-first, local-first **single-agent** runtime. Agent lifecycle phases are internal stages of one agent, not separate agents. Model-layer execution is a separate subsystem.

## v0.1
Includes validated configuration, model-profile metadata, conservative peak-memory estimation, an execution-plan selector for Sequential Offloading / Prefetch & Streaming / Auto, CLI preview, and unit tests.

Not yet implemented: actual inference, AirLLM, Ollama, MCP, tool execution, persistent sessions, or hardware benchmarks. The planner does not claim that a model can run just because a plan exists.

## Defaults
```json
{
  "mode": "auto",
  "ram_limit_gb": 8,
  "loaded_layers": 2,
  "prefetch_layers": 2,
  "layers_per_group": 1,
  "auto_optimize": true
}
```
The 8 GB budget is for model execution, not total PC RAM. Profile estimates include weights, KV cache, activations and runtime overhead when provided.

## Windows setup
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item config\execution.example.json config\execution.json
pytest
layeragent plan
```

Future tool execution is intended to be allowlisted, approval-gated and local-only. v0.1 does not execute shell commands or connect to remote services.
