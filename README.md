# LayerAgent
Version 0.2.0 — offline model metadata inspection

Windows-first, local-first **single-agent** runtime. Agent lifecycle phases are internal stages of one agent, not separate agents. Model-layer execution is a separate subsystem.

## v0.2: local model inspection

The new `layeragent inspect PATH` command reads a local Hugging Face-style `config.json` and lists local `.safetensors` / `.bin` files and their total file size. It does not download anything, import a model framework, or load model weights into RAM.

A small explicit metadata allowlist currently includes Llama, Mistral, Mixtral, Qwen2/Qwen3, Gemma/Gemma2, Phi-3, GPT-2, GPT-NeoX and Falcon model types. This is **not** a claim that inference or layer offloading is implemented for those architectures. Unknown model types can still be inspected as metadata, but are marked unsupported.

Quantization is reported only when declared in `config.json`; file names and file sizes cannot prove the actual quantization. Total weight-file bytes include embeddings, output heads and other tensors, so they are not presented as per-layer measurements. The inspector does not yet create a runnable execution profile.

Example:
```powershell
layeragent inspect "D:\\Models\\my-local-model"
```

## v0.1 foundation

Includes validated execution configuration, model-profile data structures, conservative memory estimation, and a plan selector for Sequential Offloading / Prefetch & Streaming / Auto. The planner is a preview only; it does not execute inference.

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

The 8 GB budget is for model execution, not total PC RAM. Estimates include weights, KV cache, activations and runtime overhead when supplied by a profile.

## Windows setup

```powershell
py -3.11 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item config\\execution.example.json config\\execution.json
pytest
layeragent config
layeragent plan
```

Future tool execution is intended to be allowlisted, approval-gated and local-only. v0.2 does not execute shell commands, connect to remote services, or run model inference.
